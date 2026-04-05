"""
Stage 2a: Image Rectification

Paper: Section III.B.1
- Both images are described in a consistent radial coordinate system.
- The center of each rectified view is the epipole, i.e. the projection of the
  other camera center.
- Angles are matched around the epipole, which makes correspondences lie on the
  same row in the rectified images.
- If more than half the matched pairs have inverted horizontal order, the
  second rectified image is mirrored horizontally.

This is not a planar homography rectification. The paper cites the radial
rectification method of Pollefeys et al.; here we implement the same radial
representation explicitly through dense coordinate maps.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RadialRectification:
    map1_x: np.ndarray
    map1_y: np.ndarray
    map2_x: np.ndarray
    map2_y: np.ndarray
    theta_min: float
    theta_max: float
    max_radius: float
    mirrored_second_view: bool


def _compute_epipole(F: np.ndarray, image_index: int) -> np.ndarray:
    """
    Compute the epipole for image 1 or image 2 from the fundamental matrix.
    """
    if image_index == 1:
        _, _, vh = np.linalg.svd(F)
        e = vh[-1]
    elif image_index == 2:
        _, _, vh = np.linalg.svd(F.T)
        e = vh[-1]
    else:
        raise ValueError("image_index must be 1 or 2")

    if abs(e[2]) < 1e-12:
        return e[:2] / (np.linalg.norm(e[:2]) + 1e-12)
    return e[:2] / e[2]


def _angles_and_radii(pts: np.ndarray, epipole: np.ndarray) -> tuple:
    delta = pts - epipole.reshape(1, 2)
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    radii = np.linalg.norm(delta, axis=1)
    return angles, radii


def _wrap_relative_to_anchor(angles: np.ndarray, anchor: float) -> np.ndarray:
    return (angles - anchor + np.pi) % (2.0 * np.pi) - np.pi


def _max_corner_radius(shape: tuple, epipole: np.ndarray) -> float:
    h, w = shape[:2]
    corners = np.array(
        [[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]],
        dtype=np.float64,
    )
    return float(np.max(np.linalg.norm(corners - epipole.reshape(1, 2), axis=1)))


def _dense_radial_maps(shape: tuple,
                       epipole: np.ndarray,
                       theta_values: np.ndarray,
                       radius_values: np.ndarray) -> tuple:
    theta_grid, radius_grid = np.meshgrid(theta_values, radius_values, indexing="ij")
    map_x = epipole[0] + radius_grid * np.cos(theta_grid)
    map_y = epipole[1] + radius_grid * np.sin(theta_grid)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _points_to_rectified(pts: np.ndarray,
                         epipole: np.ndarray,
                         theta_min: float,
                         theta_max: float,
                         max_radius: float,
                         n_rows: int,
                         n_cols: int) -> np.ndarray:
    angles, radii = _angles_and_radii(pts, epipole)
    anchor = 0.5 * (theta_min + theta_max)
    rel = _wrap_relative_to_anchor(angles, anchor)
    rel_min = theta_min - anchor
    rel_max = theta_max - anchor

    rows = (rel - rel_min) / max(rel_max - rel_min, 1e-12) * (n_rows - 1)
    cols = radii / max(max_radius, 1e-12) * (n_cols - 1)
    return np.column_stack([cols, rows]).astype(np.float64)


def rectify_images(img1: np.ndarray,
                   img2: np.ndarray,
                   pts1: np.ndarray,
                   pts2: np.ndarray,
                   F: np.ndarray) -> tuple:
    """
    Rectify two images using the paper's radial/polar representation.

    Returns:
        img1_rect, img2_rect, rectification, pts1_rect, pts2_rect
    """
    h, w = img1.shape[:2]

    epi1 = _compute_epipole(F, image_index=1)
    epi2 = _compute_epipole(F, image_index=2)

    angles1, _ = _angles_and_radii(pts1, epi1)
    angles2, _ = _angles_and_radii(pts2, epi2)
    anchor = np.median(np.concatenate([angles1, angles2]))

    rel1 = _wrap_relative_to_anchor(angles1, anchor)
    rel2 = _wrap_relative_to_anchor(angles2, anchor)

    theta_margin = np.deg2rad(5.0)
    theta_min = float(min(np.min(rel1), np.min(rel2)) + anchor - theta_margin)
    theta_max = float(max(np.max(rel1), np.max(rel2)) + anchor + theta_margin)

    max_radius = max(_max_corner_radius(img1.shape, epi1), _max_corner_radius(img2.shape, epi2))

    n_rows = max(h, w)
    n_cols = max(int(np.ceil(max_radius)), 1)
    theta_values = np.linspace(theta_min, theta_max, n_rows, dtype=np.float64)
    radius_values = np.linspace(0.0, max_radius, n_cols, dtype=np.float64)

    map1_x, map1_y = _dense_radial_maps(img1.shape, epi1, theta_values, radius_values)
    map2_x, map2_y = _dense_radial_maps(img2.shape, epi2, theta_values, radius_values)

    img1_rect = cv2.remap(
        img1,
        map1_x,
        map1_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    img2_rect = cv2.remap(
        img2,
        map2_x,
        map2_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )

    pts1_rect = _points_to_rectified(pts1, epi1, theta_min, theta_max, max_radius, n_rows, n_cols)
    pts2_rect = _points_to_rectified(pts2, epi2, theta_min, theta_max, max_radius, n_rows, n_cols)

    n_inverted = 0
    n_total = 0
    for i in range(len(pts1_rect)):
        for j in range(i + 1, len(pts1_rect)):
            order_img1 = pts1_rect[i, 0] < pts1_rect[j, 0]
            order_img2 = pts2_rect[i, 0] < pts2_rect[j, 0]
            if order_img1 != order_img2:
                n_inverted += 1
            n_total += 1

    mirrored = False
    if n_total > 0 and n_inverted > n_total / 2:
        img2_rect = np.fliplr(img2_rect)
        map2_x = np.fliplr(map2_x)
        map2_y = np.fliplr(map2_y)
        pts2_rect[:, 0] = (n_cols - 1) - pts2_rect[:, 0]
        mirrored = True

    rectification = RadialRectification(
        map1_x=map1_x,
        map1_y=map1_y,
        map2_x=map2_x,
        map2_y=map2_y,
        theta_min=theta_min,
        theta_max=theta_max,
        max_radius=max_radius,
        mirrored_second_view=mirrored,
    )
    return img1_rect, img2_rect, rectification, pts1_rect, pts2_rect


def get_disparity_range(pts1_rect: np.ndarray,
                        pts2_rect: np.ndarray,
                        margin_fraction: float = 0.1) -> tuple:
    """
    Extract the robust disparity search range from sparse rectified matches.
    """
    disparities = pts1_rect[:, 0] - pts2_rect[:, 0]
    disparities = disparities[np.isfinite(disparities)]
    if len(disparities) == 0:
        return 0, 64

    lo = np.percentile(disparities, 5.0)
    hi = np.percentile(disparities, 95.0)
    span = hi - lo
    margin = max(span * margin_fraction, 5.0)

    min_disp = int(np.floor(lo - margin))
    max_disp = int(np.ceil(hi + margin))
    if max_disp <= min_disp:
        return 0, 64
    return min_disp, max_disp
