from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.feature_matching import detect_and_match_surf, get_matched_points
from src.calibration.pose_estimation import (
    create_sparse_point_cloud,
    decompose_fundamental_to_pose,
    ransac_fundamental_matrix,
)
from src.reconstruction.point_cloud import build_depth_map, disparity_to_point_cloud
from src.reconstruction.rectification import get_disparity_range, rectify_images
from src.reconstruction.stereo_matching import compute_disparity_map_sgbm


TEST_DIR = Path(__file__).resolve().parent
IMG1_PATH = TEST_DIR / "WhatsApp Image 2026-03-31 at 16.03.52.jpeg"
IMG2_PATH = TEST_DIR / "WhatsApp Image 2026-03-31 at 16.03.52 (2).jpeg"
OUT_DIR = TEST_DIR / "outputs"


def estimate_intrinsics(width: int, height: int) -> np.ndarray:
    """
    Approximate intrinsics for a smartphone image when calibration is unknown.
    """
    focal = 1.2 * max(width, height)
    return np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def detect_plate_mask(gray: np.ndarray) -> np.ndarray:
    """
    Rough dish ROI from a circular Hough detection.
    Falls back to a central ellipse if a circle is not found.
    """
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(gray.shape) // 3,
        param1=100,
        param2=28,
        minRadius=min(gray.shape) // 6,
        maxRadius=min(gray.shape) // 2,
    )

    mask = np.zeros_like(gray, dtype=np.uint8)
    if circles is not None and len(circles[0]) > 0:
        x, y, r = np.round(circles[0][0]).astype(int)
        cv2.circle(mask, (x, y), r, 255, -1)
    else:
        center = (gray.shape[1] // 2, gray.shape[0] // 2)
        axes = (gray.shape[1] // 4, gray.shape[0] // 4)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    return mask.astype(bool)


def save_image(path: Path, image: np.ndarray, cmap: str = None) -> None:
    if cmap is None:
        cv2.imwrite(str(path), image)
        return

    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if np.max(image) > np.min(image):
            image = (255.0 * (image - np.min(image)) / (np.max(image) - np.min(image))).astype(np.uint8)
        else:
            image = np.zeros_like(image, dtype=np.uint8)

    if cmap == "gray":
        colored = image
    elif cmap == "magma":
        colored = cv2.applyColorMap(image, cv2.COLORMAP_MAGMA)
    elif cmap == "viridis":
        colored = cv2.applyColorMap(image, cv2.COLORMAP_VIRIDIS)
    else:
        colored = image

    cv2.imwrite(str(path), colored)


def choose_preview_disparity_range(pts1_rect: np.ndarray, pts2_rect: np.ndarray) -> tuple:
    disparities = pts1_rect[:, 0] - pts2_rect[:, 0]
    positive = disparities[disparities > 0]
    if len(positive) < 32:
        min_disp, max_disp = get_disparity_range(pts1_rect, pts2_rect)
        return max(0, min_disp), max(64, min(max_disp, 256))

    lo = int(np.floor(np.percentile(positive, 10)))
    hi = int(np.ceil(np.percentile(positive, 90)))
    lo = max(0, lo - 16)
    hi = min(256, hi + 16)
    if hi <= lo:
        hi = lo + 64
    return lo, hi


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    img1 = cv2.imread(str(IMG1_PATH))
    img2 = cv2.imread(str(IMG2_PATH))
    if img1 is None or img2 is None:
        raise RuntimeError("Could not load test images")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    height, width = gray1.shape
    K = estimate_intrinsics(width, height)

    dish_mask = detect_plate_mask(gray1)

    kp1, kp2, matches = detect_and_match_surf(gray1, gray2)
    if len(matches) < 8:
        raise RuntimeError("Not enough matches for reconstruction")

    pts1, pts2 = get_matched_points(kp1, kp2, matches)
    F, inlier_mask, threshold = ransac_fundamental_matrix(pts1, pts2, K)
    pts1_in = pts1[inlier_mask]
    pts2_in = pts2[inlier_mask]
    R, t = decompose_fundamental_to_pose(F, pts1_in, pts2_in, K)
    sparse_points = create_sparse_point_cloud(pts1_in, pts2_in, R, t, K)

    img_matches = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        [m for i, m in enumerate(matches) if inlier_mask[i]],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    save_image(OUT_DIR / "inlier_matches.png", img_matches)

    img1_rect, img2_rect, rectification, pts1_rect, pts2_rect = rectify_images(
        gray1, gray2, pts1_in, pts2_in, F
    )
    preview_scale = 0.5
    small_size = (int(gray1.shape[1] * preview_scale), int(gray1.shape[0] * preview_scale))
    img1_rect_small = cv2.resize(img1_rect, small_size, interpolation=cv2.INTER_LINEAR)
    img2_rect_small = cv2.resize(img2_rect, small_size, interpolation=cv2.INTER_LINEAR)
    dish_mask_small = cv2.resize(
        dish_mask.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    pts1_rect_small = pts1_rect * preview_scale
    pts2_rect_small = pts2_rect * preview_scale
    min_disp, max_disp = choose_preview_disparity_range(pts1_rect_small, pts2_rect_small)

    disparity_small = compute_disparity_map_sgbm(
        img1_rect=img1_rect_small,
        img2_rect=img2_rect_small,
        min_disp=min_disp,
        max_disp=max_disp,
        dish_mask=dish_mask_small,
    )
    disparity = cv2.resize(disparity_small, (gray1.shape[1], gray1.shape[0]), interpolation=cv2.INTER_LINEAR)
    disparity /= preview_scale
    dense_points, dense_pixels = disparity_to_point_cloud(
        disparity=disparity,
        H1=None,
        H2=None,
        F=F,
        K=K,
        R=R,
        t=t,
        rectification=rectification,
    )
    depth_map = build_depth_map(dense_points, dense_pixels, gray1.shape)

    disparity_vis = np.nan_to_num(disparity, nan=0.0)
    depth_vis = np.nan_to_num(depth_map, nan=0.0)
    save_image(OUT_DIR / "dish_mask.png", dish_mask.astype(np.uint8) * 255, cmap="gray")
    save_image(OUT_DIR / "img1_rectified.png", img1_rect, cmap="gray")
    save_image(OUT_DIR / "img2_rectified.png", img2_rect, cmap="gray")
    save_image(OUT_DIR / "disparity.png", disparity_vis, cmap="magma")
    save_image(OUT_DIR / "depth_map.png", depth_vis, cmap="viridis")

    print(f"matches_total={len(matches)}")
    print(f"inliers={int(np.count_nonzero(inlier_mask))}")
    print(f"inlier_ratio={np.count_nonzero(inlier_mask) / len(matches):.3f}")
    print(f"adaptive_threshold={threshold:.6f}")
    print(f"sparse_points={len(sparse_points)}")
    print(f"preview_disparity_range=({min_disp}, {max_disp})")
    print(f"dense_points={len(dense_points)}")
    if len(dense_points) > 0:
        print(f"dense_depth_min={np.nanmin(dense_points[:, 2]):.3f}")
        print(f"dense_depth_max={np.nanmax(dense_points[:, 2]):.3f}")
    print(f"outputs_dir={OUT_DIR}")


if __name__ == "__main__":
    main()
