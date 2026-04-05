"""
Generate dish (powerbank ROI) and card masks for powerbank images
using Grounded DINO + SAM2, saving them alongside the input image
so pair_check_cpp can pick them up automatically.

Uses the same local SAM2 checkpoint as the official demo.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
GSAM2_DIR = ROOT / "third_party" / "Grounded-SAM-2"
if str(GSAM2_DIR) not in sys.path:
    sys.path.insert(0, str(GSAM2_DIR))

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


SAM2_CHECKPOINT = GSAM2_DIR / "checkpoints" / "sam2.1_hiera_tiny.pt"
SAM2_CONFIG    = "configs/sam2.1/sam2.1_hiera_t.yaml"
GDINO_MODEL    = "IDEA-Research/grounding-dino-tiny"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"


def load_models():
    sam2_model = build_sam2(SAM2_CONFIG, str(SAM2_CHECKPOINT), device=DEVICE)
    predictor  = SAM2ImagePredictor(sam2_model)
    processor  = AutoProcessor.from_pretrained(GDINO_MODEL)
    detector   = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_MODEL).to(DEVICE)
    detector.eval()
    return predictor, processor, detector


def detect_and_segment(
    image_rgb: np.ndarray,
    pil_image: Image.Image,
    predictor: SAM2ImagePredictor,
    processor,
    detector,
    text_prompt: str,
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
) -> list[dict]:
    inputs = processor(images=pil_image, text=text_prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = detector(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    boxes  = results["boxes"].cpu().numpy()
    scores = results["scores"].cpu().numpy()
    labels = results.get("text_labels", results.get("labels", [""]*len(scores)))

    if len(boxes) == 0:
        return []

    predictor.set_image(image_rgb)
    masks, iou_scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=boxes,
        multimask_output=False,
    )
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    detections = []
    for i in range(len(boxes)):
        detections.append({
            "label": str(labels[i]),
            "score": float(scores[i]),
            "box":   boxes[i].tolist(),
            "mask":  (masks[i] > 0).astype(np.uint8) * 255,
        })
        print(f"  [{labels[i]}] score={scores[i]:.3f}  box={[int(v) for v in boxes[i]]}")
    return detections


def pick_best(detections: list[dict], keywords: list[str]) -> dict | None:
    hits = [d for d in detections if any(k in d["label"].lower() for k in keywords)]
    if not hits:
        return None
    return max(hits, key=lambda d: d["score"])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--box-threshold", type=float, default=0.20)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    args = parser.parse_args()

    pil_img = ImageOps.exif_transpose(Image.open(str(args.image)))
    image_rgb = np.array(pil_img.convert("RGB"))
    h, w = image_rgb.shape[:2]

    print(f"Image: {args.image.name}  ({w}x{h})")
    print("Loading models...")
    predictor, processor, detector = load_models()

    print("Running Grounded DINO + SAM2 ...")
    detections = detect_and_segment(
        image_rgb, pil_img, predictor, processor, detector,
        text_prompt="powerbank. credit card.",
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
    )

    pb   = pick_best(detections, ["powerbank", "battery", "charger"])
    card = pick_best(detections, ["card"])

    # Fallback: if both map to same bbox, try a lower threshold pass for card only
    if card is not None and pb is not None:
        pb_box   = [int(v) for v in pb["box"]]
        card_box = [int(v) for v in card["box"]]
        overlap  = (abs(pb_box[0] - card_box[0]) < 30 and abs(pb_box[1] - card_box[1]) < 30)
        if overlap:
            print("  card bbox overlaps powerbank — re-running card-only detection at lower threshold")
            card_detections = detect_and_segment(
                image_rgb, pil_img, predictor, processor, detector,
                text_prompt="credit card. white card. id card.",
                box_threshold=0.10,
                text_threshold=0.10,
            )
            # pick largest non-overlapping card candidate
            for d in sorted(card_detections, key=lambda x: x["score"], reverse=True):
                db = [int(v) for v in d["box"]]
                if abs(db[0] - pb_box[0]) > 50 or abs(db[1] - pb_box[1]) > 50:
                    card = d
                    print(f"  chose non-overlapping card: {d['label']} score={d['score']:.3f}")
                    break
            else:
                print("  no separate card found; card mask will be empty")
                card = None

    stem    = args.image.stem
    out_dir = args.image.parent

    pb_mask   = pb["mask"]   if pb   is not None else np.full((h, w), 255, dtype=np.uint8)
    card_mask = card["mask"] if card is not None else np.zeros((h, w), dtype=np.uint8)

    # Stereo ROI = union of powerbank + card + bounding-box padding so the
    # reconstructed point cloud covers both the object and the reference card.
    roi = cv2.bitwise_or(pb_mask, card_mask)
    # Expand to the convex hull of the union so stereo has a contiguous region
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    all_pts = np.vstack(contours)
    hull = cv2.convexHull(all_pts)
    dish_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(dish_mask, [hull], -1, 255, cv2.FILLED)

    dish_path = out_dir / f"{stem}_dish_mask.png"
    card_path = out_dir / f"{stem}_card_mask.png"
    cv2.imwrite(str(dish_path), dish_mask)
    cv2.imwrite(str(card_path), card_mask)
    print(f"Saved {dish_path.name}  ({np.count_nonzero(dish_mask)} px)")
    print(f"Saved {card_path.name}  ({np.count_nonzero(card_mask)} px)")


if __name__ == "__main__":
    main()
