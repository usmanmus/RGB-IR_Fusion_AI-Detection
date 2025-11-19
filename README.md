# RGB–IR Fusion for AI-Based Pig Detection

**Author:** Musa Usman  
**Affiliation:** Department of Artificial Intelligence in Agricultural Engineering, University of Hohenheim  
**Thesis:** *RGB and IR Image Fusion for Training AI-Based Object Detection Models in Pig Monitoring* (2025)

---

## Summary

This repository contains the end-to-end workflow developed in my master’s thesis for combining RGB and infrared (IR) images to train object detection models for pig monitoring.

The project investigates two fusion strategies:

1. **Pixel-Level Fusion (PL)**  
   RGB is converted to HSV, the V-channel is fused with IR, and Laplacian pyramids reconstruct the fused output.

2. **Feature-Level Fusion (FL)**  
   Using the DenseFuse encoder–fusion–decoder network to merge modality-specific features before reconstruction.

Prior to fusion, RGB images are aligned into the IR frame using **RAFT**, after comparing RIFT, Lucas–Kanade, and Farnebäck optical flow.  
All modalities (RGB, IR, PL, FL) are evaluated with **YOLOv11-L** and **RT-DETR-L** under **5-fold cross-validation with 10 repetitions**, ensuring a consistent and statistically robust comparison.


The methodology overview used in the thesis is shown below.


## Methodology Overview

![Methodology Overview](docs/figures/overview.png)


### Annotation Processing (LabelMe → YOLO)

All annotations in this project were created using the **LabelMe** annotation tool.

- Pigs were annotated with **polygon masks** around each animal.
- These polygons were converted into **axis-aligned bounding boxes**.
- The bounding boxes were then exported into **YOLO `.txt` format** using  
  `Annotation_Processing/annot_process_all.py`.

[LabelMe official repository](https://github.com/wkentaro/labelme)


## Citation

**If you use this work, please cite:**

Usman, M. (2025). RGB and IR Image Fusion for Training AI-Based Object Detection Models in Pig Monitoring. Master’s Thesis, University of Hohenheim.