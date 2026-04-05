"""
Stage 1a: Salient Point Detection and Matching

Paper: Section III.A.1
- Detector: SURF (best tradeoff between speed and accuracy vs SIFT, ORB)
- Matching: symmetric k-NN (1 top match), distinctiveness ratio = 1.1
  i.e. best match distance must be < 1/1.1 * second-best match distance
- Uses hierarchical k-d tree (FLANN) for efficiency
"""

import cv2
import numpy as np


def detect_and_match_surf(img1: np.ndarray, img2: np.ndarray,
                           hessian_threshold: float = 400,
                           distinctiveness_ratio: float = 1.1) -> tuple:
    """
    Detect SURF keypoints and compute symmetric matches with distinctiveness filter.

    Args:
        img1: First grayscale image
        img2: Second grayscale image
        hessian_threshold: SURF Hessian threshold (higher = fewer but stronger keypoints)
        distinctiveness_ratio: Ratio threshold for Lowe's ratio test (paper uses 1.1)
                               Match kept if dist(best) < (1/ratio) * dist(2nd_best)
                               i.e. best/2nd < 1/1.1 ≈ 0.909

    Returns:
        kp1, kp2: Keypoints for both images
        matches: List of cv2.DMatch (symmetric matches passing distinctiveness filter)
    """
    # Try SURF (requires opencv-contrib); fall back to SIFT
    try:
        detector = cv2.xfeatures2d.SURF_create(hessian_threshold)
    except AttributeError:
        print("[WARNING] SURF not available (opencv-contrib required). Using SIFT instead.")
        detector = cv2.SIFT_create()

    kp1, des1 = detector.detectAndCompute(img1, None)
    kp2, des2 = detector.detectAndCompute(img2, None)

    if des1 is None or des2 is None or len(kp1) < 5 or len(kp2) < 5:
        return kp1, kp2, []

    # FLANN-based matcher (hierarchical k-d tree as in paper)
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # k=2 to apply distinctiveness (ratio) test
    matches_12 = flann.knnMatch(des1, des2, k=2)
    matches_21 = flann.knnMatch(des2, des1, k=2)

    # Distinctiveness filter: best match is distinct from 2nd best
    # Paper: ratio = 1.1 means best_dist < (1/1.1) * second_dist
    lowe_threshold = 1.0 / distinctiveness_ratio  # ≈ 0.909

    def apply_ratio_test(matches):
        good = set()
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < lowe_threshold * n.distance:
                    good.add(m.queryIdx)
        return good

    good_12 = {}
    for pair in matches_12:
        if len(pair) == 2:
            m, n = pair
            if m.distance < lowe_threshold * n.distance:
                good_12[m.queryIdx] = m

    good_21 = {}
    for pair in matches_21:
        if len(pair) == 2:
            m, n = pair
            if m.distance < lowe_threshold * n.distance:
                good_21[m.queryIdx] = m

    # Symmetric intersection: keep only mutual best matches
    symmetric_matches = []
    for idx1, match_fwd in good_12.items():
        idx2 = match_fwd.trainIdx
        if idx2 in good_21:
            match_bwd = good_21[idx2]
            if match_bwd.trainIdx == idx1:
                symmetric_matches.append(match_fwd)

    return kp1, kp2, symmetric_matches


def get_matched_points(kp1, kp2, matches) -> tuple:
    """
    Extract matched point coordinates from keypoints and matches.

    Returns:
        pts1: (N, 2) array of points in image 1
        pts2: (N, 2) array of points in image 2
    """
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts1, pts2
