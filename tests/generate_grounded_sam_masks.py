from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segmentation import GroundedSamConfig, save_masks_for_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate food, dish, and card masks with Grounding DINO + SAM.")
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to save generated masks")
    parser.add_argument("--detector-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam-model", default="facebook/sam-vit-base")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    args = parser.parse_args()

    config = GroundedSamConfig(
        detector_model_id=args.detector_model,
        sam_model_id=args.sam_model,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
    )
    saved = save_masks_for_image(args.image, output_dir=args.output_dir, config=config)
    for name, path in saved.items():
        print(f"{name}_mask={path}")


if __name__ == "__main__":
    main()
