# 3D Object Detection with LiDAR-Camera Fusion (KITTI-360)

A multi-modal 3D object detector that fuses LiDAR point clouds and RGB camera images to detect **cars, pedestrians and cyclists** in urban driving scenes from the [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) dataset.

Project 3 of the *3D Perception* course, University of Parma (December 2025).

![Training history](results/training_history.png)

## Architecture

Middle-fusion design, implemented from scratch in PyTorch:

| Module | What it does | Output |
|---|---|---|
| **LiDAR backbone** (simplified, PointPillars-inspired) | Point-wise MLP (4 → 64 → 128 → 256) with BatchNorm + ReLU, global max pooling, expansion to a 64×64 BEV pseudo-image, 3 conv layers | `(B, 512, 16, 16)` |
| **Image backbone** | ResNet50 pretrained on ImageNet (all layers trainable) + 1×1 conv to reduce channels | `(B, 512, 8, 16)` |
| **Fusion module** | Both feature maps pooled to a 32×32 grid, concatenated, re-weighted by a learned attention map, then fused by two 3×3 conv layers | `(B, 512, 32, 32)` |
| **Detection head** | Shared conv layers + three branches: classification (3 classes), box regression (x, y, z, l, w, h, yaw), direction (2 bins) | dense predictions on a 32×32 BEV grid |

The model has about 38.6 M parameters.

**Loss:** `L = L_cls (BCE) + L_reg (Smooth L1, only on cells with an object) + 0.2 · L_dir (cross entropy)`.
**Inference:** predictions on the 32×32 grid are kept above a confidence threshold (0.3) and plotted in bird's eye view against the ground truth.

## Data

The notebook uses a subset of KITTI-360 (1000 synchronised frames):

- `data_3d_raw/` Velodyne HDL-64E scans (`.bin`, x, y, z, intensity)
- `data_2d_raw/` camera images (`.png`, 1408 × 376)
- `data_3d_bboxes/train/` 3D bounding box annotations (`.xml`)

Preprocessing: point clouds subsampled or zero-padded to 50 000 points, images resized to 256 × 512 and scaled to [0, 1], 80/20 train/validation split (seed 42).

KITTI-360 is **not** included in this repository. Download it from the [official website](https://www.cvlibs.net/datasets/kitti-360/) (registration required) and respect its license (CC BY-NC-SA 3.0).

## How to run

1. Upload the KITTI-360 subset to Google Drive.
2. Open `notebooks/kitti360_lidar_camera_fusion.ipynb` in Google Colab with a GPU runtime.
3. Set `BASE_PATH` (section 2) to the folder that contains `data_3d_raw/`, `data_2d_raw/` and `data_3d_bboxes/train/`.
4. Run all cells: training saves the best checkpoint to `best_model_with_GT.pth`, then the notebook runs inference on 10 frames (editable in STEP 15), plots ground truth vs predictions in bird's eye view and on the RGB image, and prints per-class statistics.

## Results

Run reported in the project presentation (Google Colab Pro, 800 train / 200 validation frames, batch size 4, 13 epochs, AdamW lr 1e-3, cosine schedule):

| | Loss |
|---|---|
| Final train loss | 225.96 |
| Best / final validation loss | 338.57 |

Both losses decrease steadily but plateau at a high value. Car detections are the most reliable; pedestrians and cyclists are rare in the training frames and are detected with low confidence. No mAP evaluation was carried out.

The notebook defaults (batch size 2, up to 25 epochs with early stopping) differ slightly from that run.

## Known limitations and next steps

This is a course project and the pipeline is deliberately simple. Known issues, useful as a roadmap:

- **LiDAR branch is not a real PointPillars.** Points are max-pooled into one global vector, which is then copied to every BEV cell, so the LiDAR features carry no spatial information. A proper pillar/voxel scatter would fix this.
- **No geometric alignment between sensors.** The calibration files are not used: camera and LiDAR features are only resized to the same grid and concatenated. Projecting LiDAR points into the image (or image features into BEV) would give real spatial fusion.
- **Ground truth in world coordinates.** KITTI-360 boxes are given in the world frame and are not transformed into the LiDAR frame, so most objects fall outside the ±50 m grid and are clamped to the border cells. Regression targets are absolute coordinates, which explains the loss scale (hundreds to thousands).
- **Frame association.** Every object whose `[start_frame, end_frame]` interval contains the frame is assigned to it, including static objects that are not visible, and the file index is used as frame id.
- **Direction target** is always 0, so the direction branch does not learn orientation.
- **Evaluation** is qualitative (plots and object counts): a 3D/BEV mAP metric is still missing.
- **No NMS** at inference: every grid cell above the threshold becomes a detection.

## Repository structure

```
├── notebooks/
│   └── kitti360_lidar_camera_fusion.ipynb   # training + inference on 10 frames (Google Colab)
├── docs/
│   └── project_report.pdf                   # short project report
├── results/
│   └── training_history.png                 # train / validation loss curves
├── requirements.txt
└── LICENSE
```

## Acknowledgements

Dataset: Y. Liao, J. Xie, A. Geiger, *KITTI-360: A Novel Dataset and Benchmarks for Urban Scene Understanding in 2D and 3D*, IEEE TPAMI, 2022.

Architecture inspired by A. H. Lang et al., *PointPillars: Fast Encoders for Object Detection from Point Clouds*, CVPR 2019.

## Author

**Lorenzo Faoro** · [GitHub](https://github.com/lorenzofaoro)

## License

Code released under the [MIT License](LICENSE). The KITTI-360 dataset is not covered by this license.
