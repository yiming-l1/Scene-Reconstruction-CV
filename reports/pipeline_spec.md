# Multi-View 2D Scene Reconstruction Pipeline Architecture

## Pipeline Stages

```mermaid
graph TD
    A[Input Image Sequence] --> B[1. Feature Extraction & Matching]
    B --> B1[1.1 Extract SIFT Features]
    B --> B2[1.2 KNN Matching with Ratio Test]
    B --> B3[1.3 RANSAC Homography Estimation]
    
    B3 --> C[2. Global Coordinate Frame Initialization]
    C --> C1[2.1 Select Max-Inlier Reference Pair]
    C --> C2[2.2 Define Reference Pair Global Frame]
    C --> C3[2.3 Compute Relative Transformation H_ref]
    
    C3 --> D[3. Iterative View Integration]
    D --> D1[3.1 Chain Homographies H_i -> global]
    
    D1 --> E[4. Sparse Point Cloud Generation]
    E --> E1[4.1 Map Keypoints to Global System]
    E --> E2[4.2 Render 2D Point Cloud Map]
```

## Detailed Specification

### Step 1: Feature Extraction & Matching
1. **SIFT Feature Extraction**: Extract scale-invariant feature transform keypoints and 128D descriptors for all images in the sequence.
2. **Descriptor Matching**: Match descriptors between image pairs using Brute-Force L2 distance with Lowe's ratio test ($r < 0.8$).
3. **RANSAC Homography Fitting**: Estimate projective homography matrix $H \in \mathbb{R}^{3\times 3}$ using DLT (Direct Linear Transform) combined with RANSAC outlier rejection.

### Step 2: Global Coordinate System Initialization
1. **Reference Pair Selection**: Identify the image pair containing the highest count of valid RANSAC inlier correspondences.
2. **Global Frame Assignment**: Set Image 0 as the origin of the global coordinate system ($H_0 = I_{3\times 3}$).
3. **Relative Mapping**: Compute homography transformation mapping the second image into the global reference frame.

### Step 3: Iterative Alignment & Homography Chaining
1. **Multi-View Integration**: Compute homographies relating subsequent images to the global coordinate frame by composing pairwise homography matrices ($H_{i\to\text{global}} = H_{0\to\text{ref}} \cdot H_{i\to 0}$).

### Step 4: Sparse 2D Map Construction & Visualization
1. **Global Projection**: Transform all detected keypoints across views into the global coordinate system via $x_{\text{global}} \sim H_{i\to\text{global}} \cdot x_i$.
2. **Point Cloud Rendering**: Plot and visualize the unified 2D point cloud scene representation.
