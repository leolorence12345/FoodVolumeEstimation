from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
    Sam2ImageProcessorFast,
    Sam2Model,
    Sam2Processor,
)


@dataclass
class GroundedSamConfig:
    detector_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam_model_id: str = "facebook/sam-vit-base"
    box_threshold: float = 0.25
    text_threshold: float = 0.25
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class DetectionResult:
    label: str
    score: float
    box_xyxy: Tuple[float, float, float, float]
    mask: np.ndarray


_DETECTOR_CACHE: Dict[Tuple[str, str], Tuple[AutoProcessor, AutoModelForZeroShotObjectDetection]] = {}
_SAM_CACHE: Dict[Tuple[str, str], Tuple[object, object]] = {}


def _load_detector(config: GroundedSamConfig) -> Tuple[AutoProcessor, AutoModelForZeroShotObjectDetection]:
    key = (config.detector_model_id, config.device)
    if key not in _DETECTOR_CACHE:
        processor = AutoProcessor.from_pretrained(config.detector_model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(config.detector_model_id).to(config.device)
        model.eval()
        _DETECTOR_CACHE[key] = (processor, model)
    return _DETECTOR_CACHE[key]


def _is_sam2_model(model_id: str) -> bool:
    return "sam2" in model_id.lower()


def _load_sam(config: GroundedSamConfig) -> Tuple[object, object]:
    key = (config.sam_model_id, config.device)
    if key not in _SAM_CACHE:
        if _is_sam2_model(config.sam_model_id):
            image_processor = Sam2ImageProcessorFast.from_pretrained(config.sam_model_id)
            target_size = image_processor.size.get("height", image_processor.size.get("longest_edge"))
            processor = Sam2Processor(image_processor=image_processor, target_size=target_size)
            model = Sam2Model.from_pretrained(config.sam_model_id).to(config.device)
        else:
            processor = SamProcessor.from_pretrained(config.sam_model_id)
            model = SamModel.from_pretrained(config.sam_model_id).to(config.device)
        model.eval()
        _SAM_CACHE[key] = (processor, model)
    return _SAM_CACHE[key]


def _to_pil(image_bgr: np.ndarray) -> Image.Image:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def _detect_boxes(
    image: Image.Image,
    label_prompt: str,
    config: GroundedSamConfig,
    box_threshold: float | None = None,
    text_threshold: float | None = None,
) -> List[Tuple[float, str, Tuple[float, float, float, float]]]:
    processor, model = _load_detector(config)
    inputs = processor(images=image, text=label_prompt, return_tensors="pt").to(config.device)
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=config.box_threshold if box_threshold is None else box_threshold,
        text_threshold=config.text_threshold if text_threshold is None else text_threshold,
        target_sizes=[image.size[::-1]],
    )[0]

    boxes = results["boxes"].detach().cpu().numpy()
    scores = results["scores"].detach().cpu().numpy()
    labels = results["labels"]
    return [
        (
            float(score),
            str(label),
            (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
        )
        for score, label, box in zip(scores, labels, boxes)
    ]


def _predict_mask(
    image: Image.Image,
    box_xyxy: Tuple[float, float, float, float],
    config: GroundedSamConfig,
) -> np.ndarray:
    processor, model = _load_sam(config)
    inputs = processor(
        image,
        input_boxes=[[[list(box_xyxy)]]],
        return_tensors="pt",
    ).to(config.device)
    with torch.no_grad():
        outputs = model(**inputs)

    if _is_sam2_model(config.sam_model_id):
        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
        )
        iou_scores = outputs.iou_scores.detach().cpu().numpy()[0, 0]
        best_index = int(np.argmax(iou_scores))
        mask = masks[0][0, best_index].numpy() > 0
    else:
        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )
        iou_scores = outputs.iou_scores.detach().cpu().numpy()[0, 0]
        best_index = int(np.argmax(iou_scores))
        mask = masks[0][0, best_index].numpy() > 0
    return mask.astype(np.uint8) * 255


def _box_area(box_xyxy: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box_xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_center(box_xyxy: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box_xyxy
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _box_intersection(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    x11, y11, x12, y12 = box1
    x21, y21, x22, y22 = box2
    ix1 = max(x11, x21)
    iy1 = max(y11, y21)
    ix2 = min(x12, x22)
    iy2 = min(y12, y22)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    if np.count_nonzero(mask) == 0:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _close_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _rect_mask_from_box(
    image_shape: Tuple[int, int],
    box_xyxy: Tuple[float, float, float, float],
    inset: float = 0.0,
) -> np.ndarray:
    h, w = image_shape
    x1, y1, x2, y2 = box_xyxy
    dx = inset * max(0.0, x2 - x1)
    dy = inset * max(0.0, y2 - y1)
    x1 = int(np.clip(np.floor(x1 + dx), 0, w - 1))
    y1 = int(np.clip(np.floor(y1 + dy), 0, h - 1))
    x2 = int(np.clip(np.ceil(x2 - dx), 0, w - 1))
    y2 = int(np.clip(np.ceil(y2 - dy), 0, h - 1))
    mask = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2 + 1, x1:x2 + 1] = 255
    return mask


def _ellipse_mask_from_box(
    image_shape: Tuple[int, int],
    box_xyxy: Tuple[float, float, float, float],
    shrink: float = 0.08,
) -> np.ndarray:
    h, w = image_shape
    x1, y1, x2, y2 = box_xyxy
    cx, cy = _box_center(box_xyxy)
    rx = max(1.0, 0.5 * (x2 - x1) * (1.0 - shrink))
    ry = max(1.0, 0.5 * (y2 - y1) * (1.0 - shrink))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(round(cx)), int(round(cy))),
        (int(round(rx)), int(round(ry))),
        0.0,
        0.0,
        360.0,
        255,
        -1,
    )
    return mask


def _detect_and_segment_prompt(
    image_bgr: np.ndarray,
    label_prompt: str,
    config: GroundedSamConfig,
    box_threshold: float | None = None,
    text_threshold: float | None = None,
) -> List[DetectionResult]:
    image = _to_pil(image_bgr)
    detections = _detect_boxes(image, label_prompt, config, box_threshold=box_threshold, text_threshold=text_threshold)
    results: List[DetectionResult] = []
    for score, label, box_xyxy in detections:
        mask = _predict_mask(image, box_xyxy, config)
        results.append(DetectionResult(label=label, score=score, box_xyxy=box_xyxy, mask=mask))
    return results


def _choose_plate_detection(
    detections: Sequence[DetectionResult],
    image_shape: Tuple[int, int],
) -> DetectionResult | None:
    if not detections:
        return None
    h, w = image_shape
    best = None
    best_value = -1e18
    for detection in detections:
        cx, cy = _box_center(detection.box_xyxy)
        area_fraction = _box_area(detection.box_xyxy) / float(w * h)
        center_penalty = ((cx / w) - 0.48) ** 2 + ((cy / h) - 0.48) ** 2
        area_penalty = abs(area_fraction - 0.24)
        huge_penalty = 1.5 if area_fraction > 0.7 else 0.0
        value = detection.score - 1.5 * center_penalty - 0.8 * area_penalty - huge_penalty
        if value > best_value:
            best_value = value
            best = detection
    return best


def _choose_card_detection(
    detections: Sequence[DetectionResult],
    image_shape: Tuple[int, int],
) -> DetectionResult | None:
    if not detections:
        return None
    h, w = image_shape
    target_aspect = 85.6 / 54.0
    best = None
    best_value = -1e18
    for detection in detections:
        x1, y1, x2, y2 = detection.box_xyxy
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        aspect = width / height
        area_fraction = _box_area(detection.box_xyxy) / float(w * h)
        cx, cy = _box_center(detection.box_xyxy)
        lower_bonus = 0.6 if cy / h > 0.65 else 0.0
        area_penalty = abs(area_fraction - 0.035)
        aspect_penalty = abs(aspect - target_aspect)
        giant_penalty = 1.5 if area_fraction > 0.15 else 0.0
        value = detection.score + lower_bonus - 1.2 * area_penalty - 0.5 * aspect_penalty - giant_penalty
        if value > best_value:
            best_value = value
            best = detection
    return best


def _merge_food_detections(
    detections: Sequence[DetectionResult],
    image_shape: Tuple[int, int],
    dish_detection: DetectionResult | None,
) -> DetectionResult | None:
    if not detections:
        return None
    h, w = image_shape
    selected: List[DetectionResult] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        area_fraction = _box_area(detection.box_xyxy) / float(w * h)
        if area_fraction > 0.75:
            continue
        if dish_detection is not None:
            overlap = _box_intersection(detection.box_xyxy, dish_detection.box_xyxy)
            if overlap <= 0.0:
                continue
        selected.append(detection)
        if len(selected) >= 4:
            break

    if not selected:
        selected = [max(detections, key=lambda item: item.score)]

    merged = np.zeros_like(selected[0].mask)
    for detection in selected:
        merged = np.maximum(merged, detection.mask)
    merged = _close_mask(merged, 17)
    return DetectionResult(
        label="banana",
        score=max(item.score for item in selected),
        box_xyxy=selected[0].box_xyxy,
        mask=merged,
    )


def _collect_detections_for_prompts(
    image_bgr: np.ndarray,
    prompts: Sequence[str],
    config: GroundedSamConfig,
    box_threshold: float | None = None,
    text_threshold: float | None = None,
) -> List[DetectionResult]:
    detections: List[DetectionResult] = []
    for prompt in prompts:
        detections.extend(
            _detect_and_segment_prompt(
                image_bgr,
                prompt,
                config,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
            )
        )
    return detections


def generate_masks_for_image(
    image_bgr: np.ndarray,
    config: GroundedSamConfig | None = None,
) -> Dict[str, np.ndarray]:
    config = config or GroundedSamConfig()
    image_shape = image_bgr.shape[:2]

    dish_candidates = _collect_detections_for_prompts(
        image_bgr,
        ["plate", "dish", "metal plate"],
        config,
        box_threshold=0.18,
        text_threshold=0.18,
    )
    dish_detection = _choose_plate_detection(dish_candidates, image_shape)

    card_candidates = _collect_detections_for_prompts(
        image_bgr,
        ["credit card", "card", "id card", "white card"],
        config,
        box_threshold=0.12,
        text_threshold=0.12,
    )
    card_detection = _choose_card_detection(card_candidates, image_shape)

    food_candidates = _collect_detections_for_prompts(
        image_bgr,
        ["banana bunch", "bananas", "banana"],
        config,
        box_threshold=0.12,
        text_threshold=0.12,
    )
    food_detection = _merge_food_detections(food_candidates, image_shape, dish_detection)

    masks = {
        "food": food_detection.mask if food_detection is not None else np.zeros(image_shape, dtype=np.uint8),
        "dish": (
            _ellipse_mask_from_box(image_shape, dish_detection.box_xyxy)
            if dish_detection is not None
            else np.zeros(image_shape, dtype=np.uint8)
        ),
        "card": (
            _rect_mask_from_box(image_shape, card_detection.box_xyxy, inset=0.03)
            if card_detection is not None
            else np.zeros(image_shape, dtype=np.uint8)
        ),
    }

    masks["food"] = _close_mask(masks["food"], 17)
    masks["dish"] = _largest_connected_component(_close_mask(masks["dish"], 19))
    masks["card"] = _largest_connected_component(_close_mask(masks["card"], 7))

    if np.count_nonzero(masks["dish"]) > 0:
        masks["food"] = cv2.bitwise_and(masks["food"], masks["dish"])

    return masks


def save_masks_for_image(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    config: GroundedSamConfig | None = None,
) -> Dict[str, Path]:
    image_path = Path(image_path)
    output_dir = Path(output_dir) if output_dir is not None else image_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    from PIL import ImageOps
    pil_img = Image.open(str(image_path))
    pil_img = ImageOps.exif_transpose(pil_img)
    image_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if image_bgr is None:
        raise RuntimeError(f"Could not load image: {image_path}")

    masks = generate_masks_for_image(image_bgr, config=config)

    stem = image_path.stem
    saved_paths: Dict[str, Path] = {}
    for name, mask in masks.items():
        out_path = output_dir / f"{stem}_{name}_mask.png"
        cv2.imwrite(str(out_path), mask)
        saved_paths[name] = out_path
    return saved_paths
