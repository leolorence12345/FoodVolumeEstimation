from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from google import genai
except ImportError as exc:
    raise SystemExit(
        "Install the Gemini SDK first: pip install google-genai pillow numpy"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate segmentation masks with Gemini.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("/Users/leo/FoodProject/FoodVolumeEstimation/tests/WhatsApp Image 2026-03-31 at 16.03.52.jpeg"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/leo/FoodProject/FoodVolumeEstimation/tests/gemini_masks"),
    )
    parser.add_argument("--model", default="gemini-2.0-flash")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY"))
    return parser.parse_args()


def parse_json(json_output: str):
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "```json":
            json_output = "\n".join(lines[i + 1 :])
            json_output = json_output.split("```")[0]
            break
    return json.loads(json_output)


def label_to_bucket(label: str) -> str | None:
    label = label.lower().strip()
    if "banana" in label:
        return "food"
    if "plate" in label or "dish" in label:
        return "dish"
    if "card" in label:
        return "card"
    return None


def decode_mask(item: dict, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    box = item["box_2d"]
    y0 = int(box[0] / 1000 * height)
    x0 = int(box[1] / 1000 * width)
    y1 = int(box[2] / 1000 * height)
    x1 = int(box[3] / 1000 * width)

    if y0 >= y1 or x0 >= x1:
        return np.zeros((height, width), dtype=np.uint8)

    png_str = item["mask"]
    if png_str.startswith("data:image/png;base64,"):
        png_str = png_str.removeprefix("data:image/png;base64,")

    mask_data = base64.b64decode(png_str)
    mask = Image.open(io.BytesIO(mask_data)).convert("L")
    mask = mask.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    mask_array = np.array(mask)
    binary = (mask_array > 127).astype(np.uint8) * 255

    full = np.zeros((height, width), dtype=np.uint8)
    full[y0:y1, x0:x1] = binary
    return full


def save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask, mode="L").save(path)


def extract_segmentation_masks(image_path: Path, output_dir: Path, model: str, api_key: str):
    if not api_key:
        raise SystemExit("Provide --api-key or set GEMINI_API_KEY")

    from google.genai import types

    client = genai.Client(api_key=api_key)

    # Smaller image = much shorter base64 masks = fits in token budget
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    width, height = image.size

    targets = [
        ("food",  "banana or bananas"),
        ("dish",  "plate or dish"),
        ("card",  "credit card or reference card"),
    ]

    masks = {
        "food": np.zeros((height, width), dtype=np.uint8),
        "dish": np.zeros((height, width), dtype=np.uint8),
        "card": np.zeros((height, width), dtype=np.uint8),
    }

    for bucket, description in targets:
        prompt = (
            f'Give the segmentation mask for: {description}.\n'
            'Output a JSON list where each entry has:\n'
            '- "label"\n'
            '- "box_2d": [y0, x0, y1, x1] normalized 0-1000\n'
            '- "mask": base64 encoded PNG mask\n'
            'Return only JSON.'
        )
        response = client.models.generate_content(
            model=model,
            contents=[prompt, image],
            config=types.GenerateContentConfig(max_output_tokens=65536),
        )
        if not response.text or not response.text.strip():
            print(f"WARNING: empty response for {bucket}")
            continue
        try:
            items = parse_json(response.text)
        except Exception as e:
            print(f"WARNING: JSON parse failed for {bucket}: {e}")
            print("Raw response:", repr(response.text[:300]))
            continue
        for item in items:
            masks[bucket] = np.maximum(masks[bucket], decode_mask(item, image.size))

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    food_path = output_dir / f"{stem}_food_mask.png"
    dish_path = output_dir / f"{stem}_dish_mask.png"
    card_path = output_dir / f"{stem}_card_mask.png"

    save_mask(masks["food"], food_path)
    save_mask(masks["dish"], dish_path)
    save_mask(masks["card"], card_path)

    print(food_path)
    print(dish_path)
    print(card_path)


def main() -> None:
    args = parse_args()
    extract_segmentation_masks(
        image_path=args.image,
        output_dir=args.output_dir,
        model=args.model,
        api_key=args.api_key,
    )


if __name__ == "__main__":
    main()
