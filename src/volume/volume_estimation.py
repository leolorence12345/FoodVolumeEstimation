"""
Stage 3: Volume Estimation

Paper: Section III.C
- Extract food surfaces from the reconstructed depth map using the segmentation.
- Estimate a dish surface by combining a fitted rim plane with table/card height.
- Integrate the food height above the dish plane triangle by triangle.

This module implements the paper's final stage with practical, local helpers so
it can be connected to the existing calibration and reconstruction code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay
from scipy import stats


PAPER_MESH_TOTAL_POINTS = 2 ** 12


@dataclass
class SurfaceMesh:
    """Triangulated food surface for a single segment."""

    label: int
    vertices_3d: np.ndarray
    vertices_2d: np.ndarray
    triangles: np.ndarray


def backproject_depth_map(depth_map: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Backproject a depth map into a dense 3D grid in camera-1 coordinates.

    Args:
        depth_map: (H, W) depth map in metric units
        K: (3, 3) camera intrinsics

    Returns:
        points_3d: (H, W, 3) backprojected points, NaN where depth is invalid
    """
    h, w = depth_map.shape
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_map.astype(np.float64)

    points = np.full((h, w, 3), np.nan, dtype=np.float64)
    valid = np.isfinite(z) & (z > 0)
    if not np.any(valid):
        return points

    points[..., 0][valid] = (cols[valid] - cx) * z[valid] / fx
    points[..., 1][valid] = (rows[valid] - cy) * z[valid] / fy
    points[..., 2][valid] = z[valid]
    return points


def fit_plane_svd(points_3d: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Fit a plane in Hessian form n.x + d = 0 using SVD.
    """
    if len(points_3d) < 3:
        raise ValueError("Need at least 3 points to fit a plane")

    centroid = np.mean(points_3d, axis=0)
    _, _, vh = np.linalg.svd(points_3d - centroid)
    normal = vh[-1]
    normal /= np.linalg.norm(normal) + 1e-12
    offset = -float(np.dot(normal, centroid))
    return normal, offset


def fit_plane_ransac(points_3d: np.ndarray,
                     distance_threshold: float = 3.0,
                     max_iterations: int = 500) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Robustly fit a plane with RANSAC.

    Returns:
        normal: unit plane normal
        offset: plane offset d in n.x + d = 0
        inlier_mask: boolean mask over input points
    """
    if len(points_3d) < 3:
        raise ValueError("Need at least 3 points to fit a plane")

    rng = np.random.default_rng()
    best_inliers = np.zeros(len(points_3d), dtype=bool)

    for _ in range(max_iterations):
        sample_idx = rng.choice(len(points_3d), 3, replace=False)
        sample = points_3d[sample_idx]

        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue

        normal /= norm
        offset = -float(np.dot(normal, sample[0]))
        distances = np.abs(points_3d @ normal + offset)
        inliers = distances < distance_threshold

        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < 3:
        best_inliers[:] = True

    normal, offset = fit_plane_svd(points_3d[best_inliers])
    return normal, offset, best_inliers


def estimate_dish_surface(rim_points_3d: np.ndarray,
                          card_points_3d: np.ndarray,
                          dish_height_mm: float) -> tuple[np.ndarray, float]:
    """
    Estimate the dish bottom plane from the dish rim and reference-card table plane.

    Paper Section III.C.2:
    1. Fit a plane to unprojected dish rim points.
    2. Fit the table plane from the reference card points.
    3. Shift the rim plane to a fixed height above the table.

    Args:
        rim_points_3d: (N, 3) 3D rim samples
        card_points_3d: (M, 3) 3D points on the reference card / table plane
        dish_height_mm: assumed dish-bottom height above the table

    Returns:
        normal, offset: plane parameters for the estimated dish bottom
    """
    rim_normal, _, _ = fit_plane_ransac(rim_points_3d)
    table_normal, table_offset, _ = fit_plane_ransac(card_points_3d)

    signed_rim_heights = rim_points_3d @ table_normal + table_offset
    if np.median(signed_rim_heights) < 0:
        table_normal = -table_normal
        table_offset = -table_offset
        signed_rim_heights = -signed_rim_heights

    if np.dot(rim_normal, table_normal) < 0:
        rim_normal = -rim_normal

    kde = stats.gaussian_kde(signed_rim_heights)
    search = np.linspace(float(np.min(signed_rim_heights)), float(np.max(signed_rim_heights)), 512)
    modal_rim_height = float(search[np.argmax(kde(search))])

    rim_center = np.mean(rim_points_3d, axis=0)
    dish_center = rim_center - (modal_rim_height - dish_height_mm) * table_normal
    dish_offset = -float(np.dot(rim_normal, dish_center))
    return rim_normal, dish_offset


def sample_food_surface(depth_map: np.ndarray,
                        segmentation_map: np.ndarray,
                        K: np.ndarray,
                        label: int,
                        max_points: int = PAPER_MESH_TOTAL_POINTS,
                        grid_step: int | None = None) -> SurfaceMesh | None:
    """
    Extract one segmented food surface and triangulate it in image space.

    The paper samples a regular grid and triangulates in 2D before lifting the
    triangles to 3D. We follow that recipe using the current depth map.
    """
    if depth_map.shape != segmentation_map.shape:
        raise ValueError("depth_map and segmentation_map must have the same shape")

    mask = (segmentation_map == label) & np.isfinite(depth_map) & (depth_map > 0)
    coords = np.column_stack(np.where(mask))
    if len(coords) < 3:
        return None

    if grid_step is None:
        step = max(1, int(np.sqrt(len(coords) / max_points)))
    else:
        step = max(1, int(grid_step))

    sampled_mask = np.zeros_like(mask, dtype=bool)
    sampled_mask[::step, ::step] = True
    sampled = np.column_stack(np.where(mask & sampled_mask))
    if len(sampled) < 3:
        sampled = coords[::step]
    if len(sampled) < 3:
        return None

    rows = sampled[:, 0]
    cols = sampled[:, 1]
    vertices_2d = np.column_stack([cols, rows]).astype(np.float64)

    points_3d_grid = backproject_depth_map(depth_map, K)
    vertices_3d = points_3d_grid[rows, cols]
    valid = np.all(np.isfinite(vertices_3d), axis=1)
    vertices_2d = vertices_2d[valid]
    vertices_3d = vertices_3d[valid]
    if len(vertices_3d) < 3:
        return None

    tri = Delaunay(vertices_2d)
    simplices = tri.simplices

    centroids = np.mean(vertices_2d[simplices], axis=1)
    centroid_cols = np.clip(np.round(centroids[:, 0]).astype(int), 0, segmentation_map.shape[1] - 1)
    centroid_rows = np.clip(np.round(centroids[:, 1]).astype(int), 0, segmentation_map.shape[0] - 1)
    keep = segmentation_map[centroid_rows, centroid_cols] == label
    triangles = simplices[keep]

    if len(triangles) == 0:
        return None

    return SurfaceMesh(
        label=label,
        vertices_3d=vertices_3d,
        vertices_2d=vertices_2d,
        triangles=triangles,
    )


def extract_food_surfaces(depth_map: np.ndarray,
                          segmentation_map: np.ndarray,
                          K: np.ndarray,
                          background_label: int = 0,
                          max_points_per_segment: int = PAPER_MESH_TOTAL_POINTS) -> list[SurfaceMesh]:
    """
    Extract triangulated food surfaces for each non-background segment.
    """
    surfaces = []
    food_mask = (segmentation_map != background_label) & np.isfinite(depth_map) & (depth_map > 0)
    n_food_points = int(np.count_nonzero(food_mask))
    if n_food_points == 0:
        return surfaces

    global_grid_step = max(1, int(np.sqrt(n_food_points / max_points_per_segment)))
    labels = np.unique(segmentation_map)
    for label in labels:
        if int(label) == background_label:
            continue
        surface = sample_food_surface(
            depth_map=depth_map,
            segmentation_map=segmentation_map,
            K=K,
            label=int(label),
            max_points=max_points_per_segment,
            grid_step=global_grid_step,
        )
        if surface is not None:
            surfaces.append(surface)
    return surfaces


def integrate_mesh_volume(surface: SurfaceMesh,
                          dish_normal: np.ndarray,
                          dish_offset: float) -> float:
    """
    Integrate volume above the dish plane for a single food surface.

    For each triangle:
      volume += projected_area_on_dish_plane * mean(height_at_vertices)
    """
    n = np.asarray(dish_normal, dtype=np.float64)
    n /= np.linalg.norm(n) + 1e-12

    volume = 0.0
    for tri in surface.triangles:
        a, b, c = surface.vertices_3d[tri]
        heights = np.array([
            np.dot(n, a) + dish_offset,
            np.dot(n, b) + dish_offset,
            np.dot(n, c) + dish_offset,
        ])
        mean_height = float(np.mean(np.maximum(heights, 0.0)))
        if mean_height <= 0:
            continue

        cross = np.cross(b - a, c - a)
        projected_area = 0.5 * abs(np.dot(cross, n))
        volume += projected_area * mean_height

    return float(volume)


def estimate_segment_volumes(depth_map: np.ndarray,
                             segmentation_map: np.ndarray,
                             K: np.ndarray,
                             dish_normal: np.ndarray,
                             dish_offset: float,
                             background_label: int = 0,
                             max_points_per_segment: int = PAPER_MESH_TOTAL_POINTS) -> dict[int, float]:
    """
    Estimate the volume of each segmented food item in cubic millimeters.
    """
    surfaces = extract_food_surfaces(
        depth_map=depth_map,
        segmentation_map=segmentation_map,
        K=K,
        background_label=background_label,
        max_points_per_segment=max_points_per_segment,
    )

    return {
        surface.label: integrate_mesh_volume(surface, dish_normal, dish_offset)
        for surface in surfaces
    }
