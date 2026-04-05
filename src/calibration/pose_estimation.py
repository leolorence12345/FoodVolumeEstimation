"""
Stage 1b: Relative Pose Estimation

Paper: Section III.A.2
- 5-point relative pose model generation
- RANSAC with local optimization (LO)
- Adaptive inlier threshold via false-discovery-rate bound (FDRB)
- Levenberg-Marquardt refinement on symmetric epipolar distance
"""

import cv2
import numpy as np
from scipy.optimize import least_squares


def symmetric_epipolar_distance(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """
    Compute the symmetric epipolar distance for all correspondences.
    """
    if (
        F is None
        or F.shape != (3, 3)
        or not np.all(np.isfinite(F))
        or np.max(np.abs(F)) > 1e6
    ):
        return np.full(len(pts1), np.inf, dtype=np.float64)

    scale = np.max(np.abs(F))
    if scale < 1e-12:
        return np.full(len(pts1), np.inf, dtype=np.float64)
    F = F / scale

    n_points = len(pts1)
    p1h = np.hstack([pts1, np.ones((n_points, 1), dtype=np.float64)])
    p2h = np.hstack([pts2, np.ones((n_points, 1), dtype=np.float64)])

    fp1 = (F @ p1h.T).T
    ftp2 = (F.T @ p2h.T).T
    numerators = np.square(np.sum(p2h * fp1, axis=1))
    denominators = (
        fp1[:, 0] ** 2
        + fp1[:, 1] ** 2
        + ftp2[:, 0] ** 2
        + ftp2[:, 1] ** 2
    )
    denominators = np.maximum(denominators, 1e-12)
    return numerators / denominators


def mlesac_fitness(dists: np.ndarray, threshold: float) -> float:
    """
    Paper eq. (1): sum max(threshold - distance, 0).
    """
    return float(np.sum(np.maximum(threshold - dists, 0.0)))


def _normalize_points_with_intrinsics(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    norm = (np.linalg.inv(K) @ pts_h.T).T
    return norm[:, :2] / norm[:, 2:3]


def _essential_to_fundamental(E: np.ndarray, K: np.ndarray) -> np.ndarray:
    if E is None or E.shape != (3, 3) or not np.all(np.isfinite(E)):
        return np.full((3, 3), np.nan, dtype=np.float64)

    F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
    if not np.all(np.isfinite(F)) or np.max(np.abs(F)) > 1e6:
        return np.full((3, 3), np.nan, dtype=np.float64)
    norm = np.linalg.norm(F)
    if not np.isfinite(norm) or norm < 1e-12:
        return np.full((3, 3), np.nan, dtype=np.float64)
    return F / norm


def _pose_to_essential(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    tx = np.array(
        [[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]],
        dtype=np.float64,
    )
    return tx @ R


def _generate_essential_candidates(sample_pts1: np.ndarray,
                                   sample_pts2: np.ndarray,
                                   K: np.ndarray) -> list:
    """
    Generate one or more 5-point essential-matrix candidates.
    """
    norm1 = _normalize_points_with_intrinsics(sample_pts1, K)
    norm2 = _normalize_points_with_intrinsics(sample_pts2, K)

    E_all, _ = cv2.findEssentialMat(
        norm1,
        norm2,
        cameraMatrix=np.eye(3),
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1e-3,
    )
    if E_all is None:
        return []

    if E_all.shape == (3, 3):
        return [E_all] if np.all(np.isfinite(E_all)) else []

    if E_all.shape[1] != 3 or E_all.shape[0] % 3 != 0:
        return []

    candidates = []
    for i in range(0, E_all.shape[0], 3):
        candidate = E_all[i:i + 3]
        if np.all(np.isfinite(candidate)):
            candidates.append(candidate)
    return candidates


def estimate_adaptive_threshold(pts1: np.ndarray,
                                pts2: np.ndarray,
                                F: np.ndarray,
                                max_noise_pollution: float = 0.03,
                                n_random: int = 2000) -> float:
    """
    Adaptive threshold via the paper's FDRB principle.
    """
    n_points = len(pts1)
    dists_data = symmetric_epipolar_distance(F, pts1, pts2)
    dists_data = dists_data[np.isfinite(dists_data)]
    if len(dists_data) == 0:
        raise ValueError("No finite epipolar distances available for threshold estimation")

    rng = np.random.default_rng()
    idx1 = rng.integers(0, n_points, size=n_random)
    idx2 = rng.integers(0, n_points, size=n_random)
    dists_noise = symmetric_epipolar_distance(F, pts1[idx1], pts2[idx2])
    dists_noise = dists_noise[np.isfinite(dists_noise)]
    if len(dists_noise) == 0:
        raise ValueError("No finite noise distances available for threshold estimation")

    best_threshold = float(np.quantile(dists_data, 0.9))
    best_delta = 0.0

    for delta in np.linspace(0.01, 0.99, 199):
        threshold = float(np.quantile(dists_data, delta))
        cdf_noise = float(np.mean(dists_noise <= threshold))
        fdrb = cdf_noise / delta
        if fdrb < max_noise_pollution and delta > best_delta:
            best_delta = delta
            best_threshold = threshold

    return best_threshold


def _evaluate_pose_candidate(E: np.ndarray,
                             pts1: np.ndarray,
                             pts2: np.ndarray,
                             K: np.ndarray,
                             threshold: float) -> tuple:
    F = _essential_to_fundamental(E, K)
    dists = symmetric_epipolar_distance(F, pts1, pts2)
    mask = dists < threshold
    return F, dists, mask, mlesac_fitness(dists, threshold)


def local_optimization(pts1: np.ndarray,
                       pts2: np.ndarray,
                       K: np.ndarray,
                       inlier_mask: np.ndarray,
                       best_F: np.ndarray,
                       threshold: float,
                       n_samples: int = 10,
                       max_rounds: int = 25) -> tuple:
    """
    LO-RANSAC as described in the paper:
    sample 10 inliers, score with inlier fitness, restart on improvement.
    """
    current_F = best_F.copy()
    current_dists = symmetric_epipolar_distance(current_F, pts1, pts2)
    current_mask = current_dists < threshold
    current_fitness = mlesac_fitness(current_dists, threshold)

    rng = np.random.default_rng()
    rounds_without_improvement = 0

    while rounds_without_improvement < max_rounds:
        inlier_indices = np.flatnonzero(current_mask)
        if len(inlier_indices) < 5:
            break

        sample_size = min(n_samples, len(inlier_indices))
        sampled_indices = rng.choice(inlier_indices, sample_size, replace=False)
        candidates = _generate_essential_candidates(pts1[sampled_indices], pts2[sampled_indices], K)

        improved = False
        for E in candidates:
            F_cand = _essential_to_fundamental(E, K)
            if not np.all(np.isfinite(F_cand)):
                continue
            threshold_cand = estimate_adaptive_threshold(pts1, pts2, F_cand)
            dists = symmetric_epipolar_distance(F_cand, pts1, pts2)
            fitness = mlesac_fitness(dists, threshold_cand)
            if fitness > current_fitness:
                current_F = F_cand
                current_dists = dists
                current_mask = dists < threshold_cand
                current_fitness = fitness
                threshold = threshold_cand
                improved = True

        if improved:
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1

    return current_F, current_mask, current_fitness, threshold


def _residuals_from_pose(params: np.ndarray,
                         pts1: np.ndarray,
                         pts2: np.ndarray,
                         K: np.ndarray) -> np.ndarray:
    rvec = params[:3]
    tvec = params[3:]
    t_norm = np.linalg.norm(tvec)
    if t_norm < 1e-12:
        tvec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        tvec = tvec / t_norm

    R, _ = cv2.Rodrigues(rvec)
    E = _pose_to_essential(R, tvec)
    F = _essential_to_fundamental(E, K)
    return np.sqrt(np.maximum(symmetric_epipolar_distance(F, pts1, pts2), 0.0))


def lm_refine_fundamental(F_init: np.ndarray,
                          pts1: np.ndarray,
                          pts2: np.ndarray,
                          K: np.ndarray) -> np.ndarray:
    """
    Refine the relative pose with LM and convert it back to F.
    """
    E_init = K.T @ F_init @ K
    _, R_init, t_init, _ = cv2.recoverPose(E_init, pts1, pts2, K)
    rvec_init, _ = cv2.Rodrigues(R_init)
    x0 = np.hstack([rvec_init.ravel(), t_init.ravel()])

    result = least_squares(
        _residuals_from_pose,
        x0,
        method="lm",
        args=(pts1, pts2, K),
    )

    rvec = result.x[:3]
    tvec = result.x[3:]
    tvec /= np.linalg.norm(tvec) + 1e-12
    R_refined, _ = cv2.Rodrigues(rvec)
    E_refined = _pose_to_essential(R_refined, tvec)
    return _essential_to_fundamental(E_refined, K)


def ransac_fundamental_matrix(pts1: np.ndarray,
                              pts2: np.ndarray,
                              K: np.ndarray,
                              max_noise_pollution: float = 0.03,
                              max_iterations: int = 2000,
                              initial_threshold: float = 3.0,
                              confidence: float = 0.99) -> tuple:
    """
    Paper-style pose extraction with 5-point model generation.

    Returns:
        F, inlier_mask, threshold
    """
    n_points = len(pts1)
    if n_points < 5:
        raise ValueError("Need at least 5 matches for 5-point pose estimation")

    rng = np.random.default_rng()
    best_F = None
    best_mask = np.zeros(n_points, dtype=bool)
    best_fitness = -np.inf
    best_threshold = float(initial_threshold)
    max_trials = int(max_iterations)
    trial = 0

    while trial < max_trials:
        sample_idx = rng.choice(n_points, 5, replace=False)
        candidates = _generate_essential_candidates(pts1[sample_idx], pts2[sample_idx], K)

        for E in candidates:
            F_cand = _essential_to_fundamental(E, K)
            if not np.all(np.isfinite(F_cand)):
                continue
            dists = symmetric_epipolar_distance(F_cand, pts1, pts2)
            inlier_mask = dists < best_threshold
            if np.count_nonzero(inlier_mask) < 5:
                continue

            try:
                threshold = estimate_adaptive_threshold(
                    pts1, pts2, F_cand, max_noise_pollution=max_noise_pollution
                )
            except Exception:
                threshold = best_threshold

            fitness = mlesac_fitness(dists, threshold)
            if fitness <= best_fitness:
                continue

            best_F = F_cand
            best_mask = dists < threshold
            best_fitness = fitness
            best_threshold = threshold

            best_F, best_mask, best_fitness, best_threshold = local_optimization(
                pts1=pts1,
                pts2=pts2,
                K=K,
                inlier_mask=best_mask,
                best_F=best_F,
                threshold=best_threshold,
            )

            inlier_ratio = np.count_nonzero(best_mask) / float(n_points)
            if 0.0 < inlier_ratio < 1.0:
                good_sample_prob = inlier_ratio ** 5
                denom = np.log(max(1e-12, 1.0 - good_sample_prob))
                if denom != 0:
                    max_trials = min(
                        max_trials,
                        int(np.ceil(np.log(1.0 - confidence) / denom)),
                    )
                    max_trials = max(max_trials, trial + 1)

        trial += 1

    if best_F is None:
        raise RuntimeError("Failed to estimate a valid relative pose")

    inlier_pts1 = pts1[best_mask]
    inlier_pts2 = pts2[best_mask]
    if len(inlier_pts1) >= 5:
        best_F = lm_refine_fundamental(best_F, inlier_pts1, inlier_pts2, K)
        dists = symmetric_epipolar_distance(best_F, pts1, pts2)
        best_threshold = estimate_adaptive_threshold(
            pts1, pts2, best_F, max_noise_pollution=max_noise_pollution
        )
        best_mask = dists < best_threshold

    return best_F, best_mask, best_threshold


def decompose_fundamental_to_pose(F: np.ndarray,
                                  pts1: np.ndarray,
                                  pts2: np.ndarray,
                                  K: np.ndarray) -> tuple:
    """
    Recover the final relative pose from the refined fundamental matrix.
    """
    E = K.T @ F @ K
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K)
    return R, t.flatten()


def create_sparse_point_cloud(pts1: np.ndarray,
                              pts2: np.ndarray,
                              R: np.ndarray,
                              t: np.ndarray,
                              K: np.ndarray) -> np.ndarray:
    """
    Triangulate inlier correspondences into a sparse point cloud.
    """
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, np.asarray(t, dtype=np.float64).reshape(3, 1)])

    points_4d = cv2.triangulatePoints(
        P1,
        P2,
        pts1.T.astype(np.float64),
        pts2.T.astype(np.float64),
    )
    return (points_4d[:3] / points_4d[3]).T
