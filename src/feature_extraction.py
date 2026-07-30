"""
Feature Extraction & Matching Module.

Wraps OpenCV SIFT detector, descriptor matching with Lowe's ratio test, 
and coordinate extraction helpers.
"""

import cv2
import numpy as np
from typing import Tuple, Sequence


def extract_sift_features(image: np.ndarray) -> Tuple[Sequence[cv2.KeyPoint], np.ndarray]:
    """
    Extracts SIFT keypoints and descriptors from an image.

    Parameters:
    -----------
    image : np.ndarray
        Input image (grayscale or BGR).

    Returns:
    --------
    Tuple[Sequence[cv2.KeyPoint], np.ndarray]:
        Detected keypoints and 128-dimensional SIFT descriptors array.
    """
    sift = cv2.SIFT.create()
    keypoints, descriptors = sift.detectAndCompute(image, None)
    return keypoints, descriptors


def match_descriptors(
    descriptors_src: np.ndarray, 
    descriptors_tgt: np.ndarray, 
    max_ratio: float = 0.8
) -> Tuple[Sequence[Sequence[cv2.DMatch]], Sequence[Sequence[cv2.DMatch]]]:
    """
    Matches descriptors from source to target image using Brute-Force KNN 
    and Lowe's ratio test.

    Parameters:
    -----------
    descriptors_src : np.ndarray
        Source image descriptors.
    descriptors_tgt : np.ndarray
        Target image descriptors.
    max_ratio : float
        Maximum distance ratio for Lowe's test (default 0.8).

    Returns:
    --------
    Tuple[Sequence[Sequence[cv2.DMatch]], Sequence[Sequence[cv2.DMatch]]]:
        Tuple of (good_matches, all_knn_matches).
    """
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(descriptors_src, descriptors_tgt, k=2)

    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < max_ratio * n.distance:
                good_matches.append([m])

    return good_matches, matches


def extract_keypoint_matches(
    pts_src: Sequence[cv2.KeyPoint], 
    pts_tgt: Sequence[cv2.KeyPoint], 
    matches: Sequence[Sequence[cv2.DMatch]]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts 2D coordinate matrices (2xN) for matched keypoints.

    Parameters:
    -----------
    pts_src : Sequence[cv2.KeyPoint]
        Keypoints from source image.
    pts_tgt : Sequence[cv2.KeyPoint]
        Keypoints from target image.
    matches : Sequence[Sequence[cv2.DMatch]]
        Filtered matches list.

    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]:
        Source point coordinates (2xN) and target point coordinates (2xN).
    """
    pts_src_to_use = [pts_src[m[0].queryIdx].pt for m in matches]
    pts_tgt_to_use = [pts_tgt[m[0].trainIdx].pt for m in matches]

    pts_src_arr = np.array(pts_src_to_use, dtype=np.float32).T
    pts_tgt_arr = np.array(pts_tgt_to_use, dtype=np.float32).T

    return pts_src_arr, pts_tgt_arr
