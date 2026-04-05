"""
Stage 2c: Point Cloud Generation

Paper: Section III.B.3
- Transfer stereo matches back to original image coordinates using inverse
  rectification transform (inverse of H1, H2).
- Unproject each match using the relative pose to generate 3D points.
- Integrate depths into a depth map for image 1.
"""

import cv2
import numpy as np
from typing import Optional


def disparity_to_point_cloud(disparity: np.ndarray,
                               H1: Optional[np.ndarray],
                               H2: Optional[np.ndarray],
                               F: np.ndarray,
                               K: np.ndarray,
                               R: Optional[np.ndarray] = None,
                               t: Optional[np.ndarray] = None,
                               rectification=None,
                               scale_mm_per_unit: float = 1.0) -> tuple:
    """
    Convert disparity map to 3D point cloud via inverse rectification.

    Paper: "3D positions of dense matches are extracted by transferring stereo
    matches back to original image coordinates using inverse of rectification.
    Each match is then unprojected directly using relative pose."

    Args:
        disparity: (H,W) disparity map (NaN for invalid pixels)
        H1, H2: optional planar rectification homographies
        F: (3,3) fundamental matrix
        K: (3,3) camera intrinsic matrix
        R, t: optional relative pose. If omitted, pose is recovered from F.
        rectification: optional radial rectification maps
        scale_mm_per_unit: metric scale (mm per reconstruction unit)

    Returns:
        points_3d: (N,3) valid 3D points in mm
        pixel_coords: (N,2) corresponding pixel coordinates in original img1
    """
    h, w = disparity.shape

    # Get valid pixels
    valid = ~np.isnan(disparity) & (disparity > 0)
    rows, cols = np.where(valid)

    if len(rows) == 0:
        return np.empty((0, 3)), np.empty((0, 2))

    # Rectified coordinates
    pts1_rect = np.column_stack([cols, rows]).astype(np.float64)
    disp_vals = disparity[rows, cols]

    pts2_rect = pts1_rect.copy()
    pts2_rect[:, 0] -= disp_vals  # corresponding column in img2

    def sample_map(map_x: np.ndarray, map_y: np.ndarray, pts: np.ndarray) -> np.ndarray:
        x_idx = np.clip(np.round(pts[:, 0]).astype(int), 0, map_x.shape[1] - 1)
        y_idx = np.clip(np.round(pts[:, 1]).astype(int), 0, map_x.shape[0] - 1)
        return np.column_stack([map_x[y_idx, x_idx], map_y[y_idx, x_idx]]).astype(np.float64)

    # Back-project to original image coordinates
    if rectification is not None:
        pts1_orig = sample_map(rectification.map1_x, rectification.map1_y, pts1_rect)
        pts2_orig = sample_map(rectification.map2_x, rectification.map2_y, pts2_rect)
    else:
        H1_inv = np.linalg.inv(H1)
        H2_inv = np.linalg.inv(H2)

        def inv_warp(H_inv, pts):
            pts_h = np.hstack([pts, np.ones((len(pts), 1))])
            orig = (H_inv @ pts_h.T).T
            return orig[:, :2] / orig[:, 2:3]

        pts1_orig = inv_warp(H1_inv, pts1_rect)
        pts2_orig = inv_warp(H2_inv, pts2_rect)

    valid_coords = np.all(np.isfinite(pts1_orig), axis=1) & np.all(np.isfinite(pts2_orig), axis=1)
    pts1_orig = pts1_orig[valid_coords]
    pts2_orig = pts2_orig[valid_coords]

    if len(pts1_orig) == 0:
        return np.empty((0, 3)), np.empty((0, 2))

    if R is None or t is None:
        # Fall back to pose recovery when the calibrated pose is not passed in.
        E = K.T @ F @ K
        sample_size = min(500, len(pts1_orig))
        sample_idx = np.random.choice(len(pts1_orig), sample_size, replace=False)
        _, R, t, _ = cv2.recoverPose(
            E,
            pts1_orig[sample_idx],
            pts2_orig[sample_idx],
            K,
        )

    t = np.asarray(t, dtype=np.float64).reshape(3, 1)

    # Triangulate all valid points
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t])

    pts4d = cv2.triangulatePoints(P1, P2,
                                   pts1_orig.T.astype(np.float32),
                                   pts2_orig.T.astype(np.float32))
    pts3d = (pts4d[:3] / pts4d[3]).T  # (N, 3)

    # Filter points with positive depth (in front of camera 1)
    depth_mask = pts3d[:, 2] > 0
    pts3d = pts3d[depth_mask]
    pts1_orig = pts1_orig[depth_mask]

    # Apply metric scale
    pts3d_mm = pts3d * scale_mm_per_unit

    return pts3d_mm, pts1_orig


def build_depth_map(pts3d: np.ndarray,
                    pixel_coords: np.ndarray,
                    img_shape: tuple) -> np.ndarray:
    """
    Build a depth map for image 1 from 3D point cloud.

    Args:
        pts3d: (N,3) 3D points in mm
        pixel_coords: (N,2) corresponding image 1 pixel coordinates
        img_shape: (H,W) shape of image 1

    Returns:
        depth_map: (H,W) depth map in mm (NaN for invalid pixels)
    """
    h, w = img_shape
    depth_map = np.full((h, w), np.nan, dtype=np.float32)

    cols = np.clip(pixel_coords[:, 0].astype(int), 0, w - 1)
    rows = np.clip(pixel_coords[:, 1].astype(int), 0, h - 1)
    depths = pts3d[:, 2]  # Z coordinate = depth

    # For pixels with multiple depth estimates, keep the minimum (closest)
    for i in range(len(rows)):
        r, c = rows[i], cols[i]
        if np.isnan(depth_map[r, c]) or depths[i] < depth_map[r, c]:
            depth_map[r, c] = depths[i]

    return depth_map
