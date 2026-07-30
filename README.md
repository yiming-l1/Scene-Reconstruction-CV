# Multi-View 2D Scene Reconstruction & Homography Alignment

![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end Computer Vision pipeline for planar scene reconstruction, feature matching, and multi-view alignment using Scale-Invariant Feature Transform (SIFT), Direct Linear Transform (DLT) Homography estimation, and RANSAC robust filtering.

---

## Project Background

In computer vision, **2D scene reconstruction** and image stitching rely on accurately estimating projective transformations (homographies) between multiple overlapping views of planar scenes or camera setups rotating around a fixed optical center. 

This project implements a complete multi-view alignment pipeline that:
1. Extracts scale- and rotation-invariant local image descriptors.
2. Matches feature points across images under challenging geometric and photometric distortions.
3. Computes 3x3 homography matrices using normalized **Direct Linear Transform (DLT)**.
4. Filters out outlier correspondences using **RANSAC (Random Sample Consensus)**.
5. Projects keypoints from multiple images into a unified global coordinate system to construct a 2D sparse point cloud map of the scene.

---

## Data Source

This project utilizes evaluation sequences from the benchmark **Oxford Visual Geometry Group (VGG) Affine Covariant Features Dataset**.

- **Dataset Origin**: Visual Geometry Group, Department of Engineering Science, University of Oxford.
- **Variations Evaluated**: Viewpoint changes (0° to 60° foreshortening), scale shifts (up to 4x zoom), image blur, JPEG compression artifacts (40% down to 2%), and illumination changes.
- **Scene Types**: Planar scenes with sharp boundaries (`boat`, `graffiti`, `wall`) and complex textured scenes (`bark`).
- **Ground Truth**: High-precision projective homographies evaluated using automated small-baseline interest point matching and residual estimation.

---

## Tech Stack & Methods

### Core Technologies & Libraries
- **Language**: Python 3.8+
- **Computer Vision**: OpenCV (`cv2.SIFT`)
- **Numerical Computation**: NumPy
- **Data Visualization**: Matplotlib

### Mathematical Methods & Algorithms
- **Feature Extraction**: Scale-Invariant Feature Transform (SIFT) keypoint detection and 128D descriptor computation.
- **Descriptor Matching**: Brute-Force $L_2$ distance matching combined with Lowe's Ratio Test ($r < 0.8$).
- **Point Normalization**: Isotropic 2D point similarity transformation for numerical stability.
- **Homography Estimation**: Algebraic Direct Linear Transform (DLT) via Singular Value Decomposition (SVD).
- **Outlier Rejection**: RANSAC iterative fitting for robust homography estimation under high noise.
- **Global Coordinate Mapping**: Matrix chaining ($H_{i\to\text{global}} = H_{0\to\text{ref}} \cdot H_{i\to 0}$) and projective coordinate normalization.

---

## Key Findings

1. **DLT Point Normalization**: Normalizing point sets to zero mean and $\sqrt{2}$ average distance dramatically reduced condition numbers in SVD, preventing numerical instability during matrix inversion.
2. **RANSAC Robustness**: Under extreme viewpoint angles ($\approx 60^\circ$) and severe JPEG compression, standard descriptor matching produced over 40% false positives. RANSAC successfully isolated inliers, yielding accurate 3x3 homography matrices ($< 3.0\text{ px}$ reprojection error).
3. **Multi-View Point Cloud Synthesis**: Keypoints projected into the reference coordinate frame formed coherent 2D sparse point cloud reconstructions of the planar targets, preserving geometric continuity across 6-image sequences.

---

## Repository Structure

```
SceneReconstruction/
├── data/                               # Dataset and image sequences
│   ├── 0boat.png                       # Reference view
│   ├── boat.png                        # Viewpoint change sequence
│   ├── bark.png                        # Scale/texture sequence
│   ├── garf.png                        # Graffiti planar scene
│   ├── wall.png                        # Wall planar scene
│   ├── example.png                     # Visual demonstration asset
│   └── README.md                       # Oxford VGG dataset specification
├── notebooks/                          # Interactive analysis & experiments
│   ├── 01_scene_reconstruction_pipeline.ipynb   # Main end-to-end pipeline
│   └── 02_dataset_experiments.ipynb             # Multi-scene experiments
├── src/                                # Modular Python source code
│   ├── __init__.py                     # Package initialization
│   ├── feature_extraction.py           # SIFT detection & descriptor matching
│   ├── homography.py                   # DLT normalization & RANSAC fitting
│   └── pipeline.py                     # Pairwise processing & global mapping
├── models/                             # Output model assets directory
│   └── .gitkeep
├── reports/                            # Documentation & execution reports
│   ├── scene_reconstruction_report.html # Interactive HTML execution report
│   └── pipeline_spec.md                # System architectural spec
├── .gitignore                          # Git ignore rules
├── requirements.txt                    # Project dependencies
├── LICENSE                             # MIT License
└── README.md                           # Project documentation
```

---

## How to Run

### 1. Environment Setup

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/your-username/SceneReconstruction.git
cd SceneReconstruction
pip install -r requirements.txt
```

### 2. Running Python Modules

To process an image pair using the `src/` modules:

```python
import cv2
from src.pipeline import process_affine_image_pair, keypoints_to_global_pts

# Load image pair
img1 = cv2.imread('data/0boat.png', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('data/boat.png', cv2.IMREAD_GRAYSCALE)

# Run feature matching and RANSAC homography estimation
result = process_affine_image_pair(img1, img2, n_iters=1000, threshold=3.0)

print("Estimated Homography Matrix H:")
print(result['homography'])
print(f"Number of inlier matches: {len(result['inlier_matches'])}")

# Transform keypoints into global coordinate system
global_pts = keypoints_to_global_pts(result['keypoints1'], result['homography'])
```

### 3. Running Jupyter Notebooks

Launch Jupyter Notebook to view interactive step-by-step visualizations and point cloud plots:

```bash
jupyter notebook notebooks/01_scene_reconstruction_pipeline.ipynb
```

---

## Future Work

- **Bundle Adjustment**: Implement global non-linear optimization (Levenberg-Marquardt) to refine multi-view homographies simultaneously and minimize cumulative drift.
- **Dense Reconstruction**: Extend from sparse feature point maps to dense stereo matching and optical flow for full depth map estimation.
- **3D Structure-from-Motion (SfM)**: Upgrade from 2D planar homographies to 3D camera pose estimation and fundamental matrix ($F$) / essential matrix ($E$) computation using the 8-point algorithm.
