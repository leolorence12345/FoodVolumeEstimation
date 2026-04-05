#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


WINDOW = "annotate"
HELP = """\
Keys:
  1  edit food mask
  2  edit dish mask
  3  edit card mask
  n  start a new polygon
  u  undo last polygon in current mask
  s  save masks
  q  quit

Mouse:
  left click  add polygon vertex
"""


class Annotator:
    def __init__(self, image_path: Path) -> None:
        self.image_path = image_path
        self.image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if self.image is None:
            raise SystemExit(f"Could not load image: {image_path}")

        self.stem = image_path.with_suffix("")
        self.mask_names = ["food", "dish", "card"]
        self.active_index = 0
        self.polygons = {name: self._load_polygons(name) for name in self.mask_names}
        self.current_polygon: list[tuple[int, int]] = []

    def _mask_path(self, name: str) -> Path:
        return self.stem.parent / f"{self.stem.name}_{name}_mask.png"

    def _load_polygons(self, name: str) -> list[np.ndarray]:
        path = self._mask_path(name)
        if not path.exists():
            return []
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [contour[:, 0, :].copy() for contour in contours if len(contour) >= 3]

    def _render_mask(self, name: str) -> np.ndarray:
        mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
        polygons = self.polygons[name]
        if polygons:
            cv2.fillPoly(mask, polygons, 255)
        return mask

    def _save_masks(self) -> None:
        for name in self.mask_names:
            path = self._mask_path(name)
            cv2.imwrite(str(path), self._render_mask(name))
            print(f"saved {path}")

    def _active_name(self) -> str:
        return self.mask_names[self.active_index]

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_polygon.append((x, y))

    def _overlay(self) -> np.ndarray:
        view = self.image.copy()
        colors = {
            "food": (0, 255, 255),
            "dish": (255, 0, 0),
            "card": (0, 255, 0),
        }
        for name in self.mask_names:
            mask = self._render_mask(name)
            color = np.array(colors[name], dtype=np.uint8)
            tint = np.zeros_like(view)
            tint[:] = color
            view = np.where(mask[..., None] > 0, (0.65 * view + 0.35 * tint).astype(np.uint8), view)
            for polygon in self.polygons[name]:
                cv2.polylines(view, [polygon], True, tuple(int(c) for c in color), 2, cv2.LINE_AA)

        if len(self.current_polygon) >= 1:
            pts = np.array(self.current_polygon, dtype=np.int32)
            cv2.polylines(view, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
            for point in self.current_polygon:
                cv2.circle(view, point, 4, (255, 255, 255), -1, cv2.LINE_AA)

        label = f"editing: {self._active_name()} mask"
        cv2.putText(view, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(view, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1, cv2.LINE_AA)
        return view

    def run(self) -> None:
        print(HELP)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            cv2.imshow(WINDOW, self._overlay())
            key = cv2.waitKey(20) & 0xFF
            if key == 0xFF:
                continue
            if key == ord("q"):
                break
            if key == ord("1"):
                self.active_index = 0
            elif key == ord("2"):
                self.active_index = 1
            elif key == ord("3"):
                self.active_index = 2
            elif key == ord("n"):
                if len(self.current_polygon) >= 3:
                    poly = np.array(self.current_polygon, dtype=np.int32)
                    self.polygons[self._active_name()].append(poly)
                self.current_polygon = []
            elif key == ord("u"):
                if self.current_polygon:
                    self.current_polygon.pop()
                elif self.polygons[self._active_name()]:
                    self.polygons[self._active_name()].pop()
            elif key == ord("s"):
                if len(self.current_polygon) >= 3:
                    poly = np.array(self.current_polygon, dtype=np.int32)
                    self.polygons[self._active_name()].append(poly)
                    self.current_polygon = []
                self._save_masks()
        cv2.destroyAllWindows()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} <image>")
    Annotator(Path(sys.argv[1])).run()


if __name__ == "__main__":
    main()
