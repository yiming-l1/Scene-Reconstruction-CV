"""
Homography Estimation & RANSAC Fitting Module.

Provides functions for point normalization, Direct Linear Transform (DLT) 
homography calculation, and robust RANSAC estimation.
"""

import numpy as np
from typing import Tuple, Optional


def normalize_points(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize a set of 2D points (2xN) using a similarity transform.

    Parameters:
    -----------
    pts : np.ndarray
        2xN array of 2D point coordinates.

    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]:
        Normalized points (2xN) and 3x3 transformation matrix T.
    """
    centroid = np.mean(pts, axis=1, keepdims=True)
    pts_centered = pts - centroid
    avg_dist = np.mean(np.sqrt(np.sum(pts_centered**2, axis=0)))
    scale = np.sqrt(2) / avg_dist if avg_dist > 0 else 1.0
    
    T = np.array([
        [scale, 0, -scale * centroid[0, 0]],
        [0, scale, -scale * centroid[1, 0]],
        [0, 0, 1]
    ])
    pts_hom = np.vstack([pts, np.ones((1, pts.shape[1]))])
    pts_norm = T @ pts_hom
    return pts_norm[:2], T


def estimate_homography_dlt(pts_src: np.ndarray, pts_dst: np.ndarray) -> np.ndarray:
    """
    Estimate homography matrix H such that pts_dst ≈ H * pts_src using DLT.

    Parameters:
    -----------
    pts_src : np.ndarray
        2xN array of source point coordinates (N >= 4).
    pts_dst : np.ndarray
        2xN array of target/destination point coordinates (N >= 4).

    Returns:
    --------
    np.ndarray:
        3x3 Homography matrix normalized such that H[2, 2] = 1.
    """
    if pts_src.shape[1] < 4:
        raise ValueError("At least 4 point correspondences are required for homography estimation.")

    # Normalize source and destination points
    pts_src_norm, T_src = normalize_points(pts_src)
    pts_dst_norm, T_dst = normalize_points(pts_dst)

    N = pts_src.shape[1]
    A = []
    for i in range(N):
        x, y = pts_src_norm[:, i]
        x_p, y_p = pts_dst_norm[:, i]
        A.append([-x, -y, -1, 0, 0, 0, x_p * x, x_p * y, x_p])
        A.append([0, 0, 0, -x, -y, -1, y_p * x, y_p * y, y_p])
    A = np.array(A)

    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1, :]
    H_norm = h.reshape(3, 3)

    # Denormalize
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    return H / H[2, 2]


def ransac_fit_homography(
    pts_src: np.ndarray, 
    pts_dst: np.ndarray, 
    threshold: float = 3.0, 
    n_iters: int = 1000, 
    max_inliers: int = 0
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    RANSAC algorithm to robustly fit homography between 2D point correspondences.

    Parameters:
    -----------
    pts_src : np.ndarray
        2xN array of matched keypoints from source image.
    pts_dst : np.ndarray
        2xN array of matched keypoints from destination image.
    threshold : float
        Inlier distance threshold in pixels.
    n_iters : int
        Maximum RANSAC iterations.
    max_inliers : int
        Early stopping threshold if achieved.

    Returns:
    --------
    Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        Best 3x3 Homography matrix and boolean mask of inlier matches.
    """
    assert pts_src.shape == pts_dst.shape and pts_src.shape[0] == 2
    N = pts_src.shape[1]
    if N < 4:
        raise ValueError("At least 4 matches are required for RANSAC homography estimation.")

    best_inlier_count = -1
    best_H = None
    best_inlier_mask = None

    for _ in range(n_iters):
        idx = np.random.choice(N, 4, replace=False)
        try:
            H_cand = estimate_homography_dlt(pts_src[:, idx], pts_dst[:, idx])
        except Exception:
            continue

        pts_src_h = np.vstack([pts_src, np.ones((1, N))])
        pts_proj_h = H_cand @ pts_src_h
        pts_proj = pts_proj_h[:2] / pts_proj_h[2]

        residuals = np.linalg.norm(pts_proj - pts_dst, axis=0)
        inlier_mask = residuals <= threshold
        inlier_count = np.sum(inlier_mask)

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_inlier_mask = inlier_mask
            best_H = H_cand
            if max_inliers > 0 and inlier_count >= max_inliers:
                break

    if best_inlier_count >= 4 and best_inlier_mask is not None:
        best_H = estimate_homography_dlt(
            pts_src[:, best_inlier_mask],
            pts_dst[:, best_inlier_mask]
        )
    return best_H, best_inlier_mask
