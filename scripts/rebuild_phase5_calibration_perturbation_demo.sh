#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p reports/phase1

echo "===== 1. Create frame manifest ====="
python tools/create_phase1_manifest.py \
  2>&1 | tee reports/phase1/create_phase1_manifest_latest.log

echo
echo "===== 2. Build object-centric 3D scene ====="
python tools/build_phase1b_object_centric_scene.py \
  --manifest configs/phase1_frame_manifest.json \
  --max-background-points 7000 \
  --max-object-points 700 \
  --min-object-points 8 \
  --frustum-depth 6.0 \
  2>&1 | tee reports/phase1/build_phase1b_object_centric_scene_latest.log

echo
echo "===== 3. Build Phase 3 multi-ray scene ====="
python tools/build_phase3_camera_pixel_ray_story.py \
  --input-scene outputs/phase1b_object_centric_scene/frame_1688626046_047552884/scene_data.json \
  --max-projection-points 600 \
  2>&1 | tee reports/phase1/build_phase3_camera_pixel_ray_story_latest.log

echo
echo "===== 4. Build Phase 4 image-click selector ====="
python tools/build_phase4_image_box_to_3d_selector.py \
  --input-scene outputs/phase3_camera_pixel_ray_story/frame_1688626046_047552884/scene_data.json \
  2>&1 | tee reports/phase1/build_phase4_image_box_to_3d_selector_latest.log

echo
echo "===== 5. Build Phase 5 calibration perturbation lab ====="
python tools/build_phase5_calibration_perturbation_lab.py \
  --input-dir outputs/phase4_image_box_to_3d_selector/frame_1688626046_047552884 \
  2>&1 | tee reports/phase1/build_phase5_calibration_perturbation_lab_latest.log

echo
echo "===== DONE ====="
echo "Serve with:"
echo "python -m http.server 8025 --directory outputs/phase5_calibration_perturbation_lab/frame_1688626046_047552884"
echo "Open:"
echo "http://localhost:8025/index.html"
