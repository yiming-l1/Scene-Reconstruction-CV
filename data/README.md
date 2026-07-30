# Oxford VGG Affine Covariant Features Dataset

## Overview

The dataset included in this project contains standard evaluation sequences from the **Visual Geometry Group (VGG), University of Oxford**, widely used for benchmarking feature detectors, descriptors, and homography estimation algorithms.

## Imaging Condition Variations

The dataset evaluates five distinct variations in imaging conditions across different scene types:

1. **Viewpoint Changes**: Camera varies from fronto-parallel to foreshortened positions at approximately 60 degrees.
2. **Scale Changes**: Camera zoom is varied by a factor of up to 4x.
3. **Image Blur**: Camera focus is varied across the sequence.
4. **JPEG Compression**: Quality parameter varies from 40% down to 2%.
5. **Illumination Variations**: Introduced by varying camera aperture settings.

## Scene Types

The evaluation separates scene structures into two primary categories:
- **Planar Structured Scenes**: Contain homogeneous regions with distinct, sharp edge boundaries (e.g., `graffiti` / `garf`, `boat`, `wall`).
- **Textured Scenes**: Contain repeated textures of complex forms (e.g., `bark`).

## Homography Ground Truth Computation

Because all scenes are planar or shot with a fixed camera optical center, image pairs are related by **projective homographies** ($H \in \mathbb{R}^{3\times 3}$).

Ground truth homographies are estimated via a two-step process:
1. **Initial Alignment**: Manual selection of point correspondences calculates an initial approximate homography matrix.
2. **Residual Estimation**: Warped images are refined using a robust small-baseline homography algorithm with hundreds of automatically matched interest points.
3. **Final Matrix**: Composition of approximate and residual matrices yields high-precision ground truth transformations.
