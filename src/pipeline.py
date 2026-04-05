"""
Paper-faithful two-view food volume pipeline.

This module wires together the repository's stages using the choices reported
 as final in Section V.D of the paper.
"""

from dataclasses import dataclass

import numpy as np

from .calibration.feature_matching import detect_and_match_surf, get_matched_points
from .calibration.pose_estimation import (
    create_sparse_point_cloud,
    decompose_fundamental_to_pose,
    ransac_fundamental_matrix,
)
from .reconstruction.point_cloud import build_depth_map, disparity_to_point_cloud
from .reconstruction.rectification import rectify_images
from .reconstruction.stereo_matching import compute_disparity_map_paper
from .volume.volume_estimation import estimate_dish_surface, estimate_segment_volumes


@dataclass
class PaperPipelineResult:
    fundamental_matrix: np.ndarray
    inlier_mask: np.ndarray
    threshold: float
    rotation: np.ndarray
    translation: np.ndarray
    sparse_points_3d: np.ndarray
    disparity_map: np.ndarray
    dense_points_3d: np.ndarray
    dense_pixels: np.ndarray
    depth_map: np.ndarray
    dish_normal: np.ndarray
    dish_offset: float
    segment_volumes_mm3: dict


def run_paper_pipeline(img1_gray: np.ndarray,
                       img2_gray: np.ndarray,
                       K: np.ndarray,
                       dish_mask: np.ndarray,
                       segmentation_map: np.ndarray,
                       rim_mask: np.ndarray,
                       card_points_3d: np.ndarray,
                       scale_mm_per_unit: float = 1.0,
                       dish_height_mm: float = 5.0) -> PaperPipelineResult:
    """
    Run the paper pipeline with the final design choices from the paper.

    Inputs expected from outside the paper scope:
    - food/dish segmentation masks
    - 3D points on the reference card/table plane
    - metric scale for the reconstruction
    """
    kp1, kp2, matches = detect_and_match_surf(img1_gray, img2_gray)
    pts1, pts2 = get_matched_points(kp1, kp2, matches)

    F, inlier_mask, threshold = ransac_fundamental_matrix(pts1, pts2, K)
    pts1_in = pts1[inlier_mask]
    pts2_in = pts2[inlier_mask]

    R, t = decompose_fundamental_to_pose(F, pts1_in, pts2_in, K)
    sparse_points_3d = create_sparse_point_cloud(pts1_in, pts2_in, R, t, K)
    sparse_points_3d *= scale_mm_per_unit

    img1_rect, img2_rect, rectification, pts1_rect, pts2_rect = rectify_images(
        img1_gray, img2_gray, pts1_in, pts2_in, F
    )
    disparity_map = compute_disparity_map_paper(
        img1_rect=img1_rect,
        img2_rect=img2_rect,
        pts1_rect=pts1_rect,
        pts2_rect=pts2_rect,
        dish_mask=dish_mask,
    )

    dense_points_3d, dense_pixels = disparity_to_point_cloud(
        disparity=disparity_map,
        H1=None,
        H2=None,
        F=F,
        K=K,
        R=R,
        t=t,
        rectification=rectification,
        scale_mm_per_unit=scale_mm_per_unit,
    )
    depth_map = build_depth_map(dense_points_3d, dense_pixels, img1_gray.shape)

    rim_rows = np.clip(np.round(dense_pixels[:, 1]).astype(int), 0, rim_mask.shape[0] - 1)
    rim_cols = np.clip(np.round(dense_pixels[:, 0]).astype(int), 0, rim_mask.shape[1] - 1)
    rim_points_3d = dense_points_3d[rim_mask[rim_rows, rim_cols]]
    if len(rim_points_3d) < 3:
        raise RuntimeError("Need at least 3 dense rim points to estimate the dish plane")
    dish_normal, dish_offset = estimate_dish_surface(
        rim_points_3d=rim_points_3d,
        card_points_3d=card_points_3d,
        dish_height_mm=dish_height_mm,
    )
    segment_volumes_mm3 = estimate_segment_volumes(
        depth_map=depth_map,
        segmentation_map=segmentation_map,
        K=K,
        dish_normal=dish_normal,
        dish_offset=dish_offset,
    )

    return PaperPipelineResult(
        fundamental_matrix=F,
        inlier_mask=inlier_mask,
        threshold=threshold,
        rotation=R,
        translation=t,
        sparse_points_3d=sparse_points_3d,
        disparity_map=disparity_map,
        dense_points_3d=dense_points_3d,
        dense_pixels=dense_pixels,
        depth_map=depth_map,
        dish_normal=dish_normal,
        dish_offset=dish_offset,
        segment_volumes_mm3=segment_volumes_mm3,
    )
