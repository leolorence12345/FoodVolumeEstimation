"""
Stage 1c: Scale Extraction from Reference Card

Paper: Section III.A.3
- The reference card (credit card size: 85.6mm × 54mm) is placed next to the dish.
- A homography is estimated between salient point matches on the card and
  the actual card template using RANSAC (inlier distance threshold = 3% of card length).
- Each matched salient point forms a "track": 2 image points + 1 sparse cloud point.
- The ratio of 3D distance (sparse cloud) to real-world distance (reference card) gives scale.
- The MODE of these ratios is chosen as the final scale (robust to outliers).
"""

import cv2
import numpy as np
from scipy import stats


# Credit card standard dimensions (ISO/IEC 7810 ID-1)
CARD_WIDTH_MM = 85.6
CARD_HEIGHT_MM = 54.0


def generate_reference_card_template(width_px: int = 856,
                                      height_px: int = 540) -> np.ndarray:
    """
    Generate a reference card template image with a checkerboard pattern.
    In practice, the actual printed reference card image would be used.

    Returns:
        template: (height_px, width_px) grayscale template image
    """
    template = np.zeros((height_px, width_px), dtype=np.uint8)
    cell_size = min(width_px, height_px) // 10
    for r in range(0, height_px, cell_size):
        for c in range(0, width_px, cell_size):
            if ((r // cell_size) + (c // cell_size)) % 2 == 0:
                template[r:r + cell_size, c:c + cell_size] = 255
    return template


def estimate_card_homography(pts_img: np.ndarray,
                              pts_template: np.ndarray,
                              card_length_px: float) -> tuple:
    """
    Estimate homography between image points on the card and card template.

    Paper: RANSAC with inlier threshold = 3% of card length.

    Args:
        pts_img: (N,2) points detected in the camera image on the card region
        pts_template: (N,2) corresponding template points (in card coordinates)
        card_length_px: length of the card in pixels (for threshold calculation)

    Returns:
        H: (3,3) homography matrix (image → template)
        inlier_mask: (N,) boolean inlier mask
    """
    inlier_threshold = 0.03 * card_length_px  # 3% of card length (paper)

    H, mask = cv2.findHomography(
        pts_img, pts_template,
        cv2.RANSAC,
        ransacReprojThreshold=inlier_threshold
    )
    inlier_mask = mask.ravel().astype(bool) if mask is not None else np.ones(len(pts_img), dtype=bool)
    return H, inlier_mask


def extract_scale_from_sparse_cloud(pts1_inliers: np.ndarray,
                                     pts2_inliers: np.ndarray,
                                     points_3d: np.ndarray,
                                     card_mask_img1: np.ndarray,
                                     H_card: np.ndarray,
                                     K: np.ndarray,
                                     mm_per_pixel_template: float = CARD_WIDTH_MM / 856) -> float:
    """
    Extract metric scale from the reference card.

    Paper algorithm:
    1. For each match (pt1, pt2) that lies on the reference card:
       - Map pt1 to card template coordinates via H_card
       - Map pt2 to card template coordinates via H_card
       - Compute real-world distance in mm between the two template points
       - Find the corresponding 3D point in the sparse cloud
       - Compute 3D distance between pairs of sparse cloud points
       - Ratio = 3D_distance / real_world_distance
    2. Take the MODE of all ratios as the scale factor (mm per unit)

    Args:
        pts1_inliers: (N,2) inlier image 1 points
        pts2_inliers: (N,2) corresponding image 2 points
        points_3d: (N,3) triangulated sparse 3D points
        card_mask_img1: binary mask indicating which points are on the card (in img1)
        H_card: homography from img1 to card template
        K: camera intrinsic matrix
        mm_per_pixel_template: scale of the template (mm per pixel)

    Returns:
        scale: mm per unit of the sparse 3D reconstruction
    """
    # Identify points on the card
    on_card = card_mask_img1.astype(bool)
    card_pts1 = pts1_inliers[on_card]
    card_pts2 = pts2_inliers[on_card]
    card_3d = points_3d[on_card]

    if len(card_pts1) < 2:
        raise RuntimeError("Insufficient reference card points for scale estimation")

    # Map image points to template coordinates via homography
    def apply_homography(H, pts):
        pts_h = np.hstack([pts, np.ones((len(pts), 1))])
        mapped = (H @ pts_h.T).T
        return mapped[:, :2] / mapped[:, 2:3]

    card_template_pts = apply_homography(H_card, card_pts1)

    # For each pair of card points, compute scale ratio
    ratios = []
    n = len(card_pts1)
    for i in range(n):
        for j in range(i + 1, n):
            # Real-world distance (in mm)
            d_template = np.linalg.norm(
                card_template_pts[i] - card_template_pts[j]) * mm_per_pixel_template

            # 3D distance (in reconstruction units)
            d_3d = np.linalg.norm(card_3d[i] - card_3d[j])

            if d_3d > 1e-6 and d_template > 1.0:
                ratios.append(d_template / d_3d)

    if not ratios:
        raise RuntimeError("Could not compute any scale ratios from reference card")

    ratios = np.array(ratios)

    # Paper: use MODE of ratio distribution (robust to outliers)
    # Use kernel density estimation to find mode
    kde_result = stats.gaussian_kde(ratios)
    x_range = np.linspace(ratios.min(), ratios.max(), 1000)
    mode_scale = x_range[np.argmax(kde_result(x_range))]

    return mode_scale


def apply_scale_to_point_cloud(points_3d: np.ndarray, scale: float) -> np.ndarray:
    """
    Apply metric scale to the sparse or dense point cloud.

    Args:
        points_3d: (N,3) points in reconstruction units
        scale: mm per reconstruction unit

    Returns:
        points_mm: (N,3) points in millimeters
    """
    return points_3d * scale
