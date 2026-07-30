"""
Pipeline & Coordinate Transformation Module.

High-level multi-view feature matching, homography estimation, 
and global coordinate projection for 2D sparse point cloud map creation.
"""

import numpy as np
import cv2
from typing import Dict, Sequence
from .feature_extraction import extract_sift_features, match_descriptors, extract_keypoint_matches
from .homography import ransac_fit_homography


def process_affine_image_pair(
    img1: np.ndarray, 
    img2: np.ndarray, 
    n_iters: int = 1000, 
    threshold: float = 3.0
) -> Dict:
    """
    Processes an image pair: extracts SIFT features, matches descriptors, 
    and robustly computes 3x3 homography via RANSAC.

    Parameters:
    -----------
    img1 : np.ndarray
        Source image array.
    img2 : np.ndarray
        Target image array.
    n_iters : int
        RANSAC iteration count.
    threshold : float
        RANSAC inlier threshold in pixels.

    Returns:
    --------
    Dict containing:
        - 'homography': 3x3 Homography matrix H
        - 'inlier_matches': List of inlier cv2.DMatch objects
        - 'keypoints1', 'keypoints2': Extracted SIFT keypoints
        - 'img1', 'img2': Input images
    """
    kp1, desc1 = extract_sift_features(img1)
    kp2, desc2 = extract_sift_features(img2)

    good_matches, _ = match_descriptors(desc1, desc2, max_ratio=0.8)
    x1, x2 = extract_keypoint_matches(kp1, kp2, good_matches)

    H, inliers = ransac_fit_homography(x1, x2, n_iters=n_iters, threshold=threshold)

    inlier_matches = []
    if inliers is not None:
        inlier_matches = [m for m, inl in zip(good_matches, inliers) if inl]

    return {
        'homography': H,
        'inlier_matches': inlier_matches,
        'keypoints1': kp1,
        'keypoints2': kp2,
        'img1': img1,
        'img2': img2
    }


def keypoints_to_global_pts(keypoints: Sequence[cv2.KeyPoint], H: np.ndarray) -> np.ndarray:
    """
    Maps 2D keypoint coordinates into a global reference frame using a homography matrix H.

    Parameters:
    -----------
    keypoints : Sequence[cv2.KeyPoint]
        Keypoints extracted from a view.
    H : np.ndarray
        3x3 Homography matrix mapping the local frame to the global coordinate frame.

    Returns:
    --------
    np.ndarray:
        Nx2 array of transformed 2D point coordinates in the global reference system.
    """
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    pts_homog = np.vstack([pts.T, np.ones(pts.shape[0])])  # (3, N)
    pts_global = H @ pts_homog
    pts_global /= pts_global[2]
    return pts_global[:2].T  # (N, 2)
