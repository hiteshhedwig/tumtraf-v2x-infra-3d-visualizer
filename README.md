# TUMTraf-V2X Visualizer


## Demo preview

<p align="center">
  <img src="assets/3d_pointcloud.png" alt="LiDAR - BEV map" width="49%">
  <img src="assets/basler_image.png" alt="Basler Image - Infra" width="49%">
</p>


This repository contains the TUMTraf-V2X focused visualization pipeline from the CalibLab project.

It is meant for object-centric and educational visualization of TUMTraf-V2X LiDAR-camera geometry.

## Main modes

- Phase 1B: object-centric 3D point cloud scene
- Phase 2: LiDAR object to camera projection story
- Phase 3: camera pixel ray story with multi-camera rays
- Phase 4: image box to 3D object selector
- Phase 5: calibration perturbation lab

## Data

Raw/processed TUMTraf-V2X data is not included in this repository.

Expected local data sources are usually symlinked into:

```text
data/raw/tumtraf_v2x
data/processed/tumtraf_v2x_coopdet3d_processed
external_coopdet3d
```

Create these symlinks locally according to your own data location.

## Typical run order

```bash
python tools/create_phase1_manifest.py
python tools/build_phase1b_object_centric_scene.py --manifest configs/phase1_frame_manifest.json
python tools/build_phase2_object_to_camera_story.py
python tools/build_phase3_camera_pixel_ray_story.py
python tools/build_phase4_image_box_to_3d_selector.py
python tools/build_phase5_calibration_perturbation_lab.py
```

Serve any generated static output folder with:

```bash
python -m http.server 8023 --directory outputs/phase3_camera_pixel_ray_story/<frame_folder>
```

## Publishing note

Generated `data/`, `outputs/`, and `reports/` folders are ignored by default because they may contain large data or machine-specific paths.
