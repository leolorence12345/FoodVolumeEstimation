from __future__ import annotations

from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = ROOT / "data" / "images" / "IMG_1676.jpeg"
OUT_DIR = ROOT / "tests" / "outputs_cpp"


def load_csv(path: Path, cols: int) -> np.ndarray:
    data = np.loadtxt(path, delimiter=",")
    data = np.atleast_2d(data)
    if data.shape[1] != cols:
        raise RuntimeError(f"Unexpected shape for {path}: {data.shape}")
    return data


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal) + 1e-12
    offset = -normal.dot(centroid)
    return normal, offset, centroid


def signed_distance(points: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    return points @ normal + offset


def build_plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(ref, normal)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(normal, ref)
    e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(normal, e1)
    e2 /= np.linalg.norm(e2) + 1e-12
    return e1, e2


def project_to_plane(points: np.ndarray, origin: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    centered = points - origin
    return np.column_stack([centered @ e1, centered @ e2])


def detect_powerbank_mask(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray < 75).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = np.zeros_like(mask)
    best_area = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 2000:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = max(w, h) / max(1, min(w, h))
        if area > best_area and 1.2 < aspect < 3.5:
            best_area = area
            best = np.zeros_like(mask)
            cv2.drawContours(best, [contour], -1, 255, cv2.FILLED)
    return best


def detect_card_mask(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 130), (180, 60, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = np.zeros_like(mask)
    best_score = -1.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1500:
            continue
        rect = cv2.minAreaRect(contour)
        w, h = rect[1]
        if min(w, h) < 1:
            continue
        aspect = max(w, h) / min(w, h)
        score = area / (1.0 + abs(aspect - (85.6 / 54.0)))
        if score > best_score:
            best_score = score
            best = np.zeros_like(mask)
            cv2.drawContours(best, [contour], -1, 255, cv2.FILLED)
    return best


def sample_points_for_mask(points: np.ndarray, pixels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    cols = np.clip(np.round(pixels[:, 0]).astype(int), 0, mask.shape[1] - 1)
    rows = np.clip(np.round(pixels[:, 1]).astype(int), 0, mask.shape[0] - 1)
    keep = mask[rows, cols] > 0
    return points[keep]


def save_mask(path: Path, mask: np.ndarray) -> None:
    cv2.imwrite(str(path), mask)


def render_scatter(points_table: np.ndarray, points_object: np.ndarray, heights: np.ndarray, out_path: Path) -> None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    if len(points_table) > 15000:
        idx = np.random.default_rng(0).choice(len(points_table), 15000, replace=False)
        points_table = points_table[idx]
    if len(points_object) > 8000:
        idx = np.random.default_rng(1).choice(len(points_object), 8000, replace=False)
        points_object = points_object[idx]
        heights = heights[idx]

    ax.scatter(points_table[:, 0], points_table[:, 1], points_table[:, 2], s=0.6, c="#b0b0b0", alpha=0.25)
    scatter = ax.scatter(
        points_object[:, 0],
        points_object[:, 1],
        points_object[:, 2],
        s=2.0,
        c=heights,
        cmap="viridis",
        alpha=0.9,
    )
    fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.05, label="Height above table (mm)")
    ax.set_title("Powerbank 3D Reconstruction")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.view_init(elev=26, azim=-58)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def load_mask_or_detect(mask_path: Path, fallback_fn, image: np.ndarray) -> np.ndarray:
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            _, mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
            print(f"  loaded {mask_path.name}  ({np.count_nonzero(mask)} px)")
            return mask
    print(f"  {mask_path.name} not found, running fallback detection")
    return fallback_fn(image)


def main() -> None:
    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not load image: {IMAGE_PATH}")

    dense_points = load_csv(OUT_DIR / "dense_points_mm.csv", 3)
    dense_pixels = load_csv(OUT_DIR / "dense_pixels.csv", 2)

    # Remove points with Inf/NaN or extreme outlier values (bad triangulations).
    finite_mask = np.all(np.isfinite(dense_points), axis=1)
    p_med = np.median(dense_points[finite_mask], axis=0)
    p_std = np.std(dense_points[finite_mask], axis=0) + 1e-9
    inlier_mask = finite_mask & np.all(np.abs(dense_points - p_med) < 10 * p_std, axis=1)
    dense_points = dense_points[inlier_mask]
    dense_pixels = dense_pixels[inlier_mask]
    print(f"  dense_points after outlier filter: {len(dense_points)} / {inlier_mask.size}")

    powerbank_mask = load_mask_or_detect(
        IMAGE_PATH.parent / f"{IMAGE_PATH.stem}_powerbank_mask.png",
        detect_powerbank_mask, image)
    card_mask = load_mask_or_detect(
        IMAGE_PATH.parent / f"{IMAGE_PATH.stem}_card_mask.png",
        detect_card_mask, image)
    save_mask(OUT_DIR / "powerbank_mask.png", powerbank_mask)
    save_mask(OUT_DIR / "powerbank_card_mask.png", card_mask)

    object_points = sample_points_for_mask(dense_points, dense_pixels, powerbank_mask)

    card_points = sample_points_for_mask(dense_points, dense_pixels, card_mask)
    table_mask = np.where((powerbank_mask == 0) & (card_mask == 0), 255, 0).astype(np.uint8)
    table_points = sample_points_for_mask(dense_points, dense_pixels, table_mask)
    plane_points = card_points if len(card_points) >= 100 else table_points
    if len(plane_points) < 100:
        raise RuntimeError("Not enough plane points to fit a table/card plane")

    normal, offset, plane_origin = fit_plane(plane_points)
    object_heights = signed_distance(object_points, normal, offset)
    if np.median(object_heights) < 0:
        normal = -normal
        offset = -offset
        object_heights = -object_heights

    object_heights = np.maximum(object_heights, 0.0)
    top_points = object_points[object_heights > np.percentile(object_heights, 65)]
    top_heights = object_heights[object_heights > np.percentile(object_heights, 65)]
    if len(top_points) < 100:
        top_points = object_points
        top_heights = object_heights

    e1, e2 = build_plane_basis(normal)
    coords2d = project_to_plane(top_points, plane_origin, e1, e2)
    coords2d_centered = coords2d - coords2d.mean(axis=0)
    _, _, vh = np.linalg.svd(coords2d_centered, full_matrices=False)
    axes = vh[:2]
    obb_coords = coords2d_centered @ axes.T

    length_mm = np.percentile(obb_coords[:, 0], 97) - np.percentile(obb_coords[:, 0], 3)
    width_mm = np.percentile(obb_coords[:, 1], 97) - np.percentile(obb_coords[:, 1], 3)
    height_mm = np.percentile(object_heights, 95)
    volume_mm3 = max(0.0, length_mm) * max(0.0, width_mm) * max(0.0, height_mm)

    render_scatter(table_points, object_points, object_heights, OUT_DIR / "powerbank_3d_scatter.png")

    print(f"object_points={len(object_points)}")
    print(f"plane_points={len(plane_points)}")
    print(f"card_points={len(card_points)}")
    print(f"table_points={len(table_points)}")
    print(f"length_mm={length_mm:.2f}")
    print(f"width_mm={width_mm:.2f}")
    print(f"height_mm={height_mm:.2f}")
    print(f"volume_mm3={volume_mm3:.2f}")
    print(f"volume_ml={volume_mm3 / 1000.0:.5f}")
    print(f"scatter_plot={OUT_DIR / 'powerbank_3d_scatter.png'}")


if __name__ == "__main__":
    main()
