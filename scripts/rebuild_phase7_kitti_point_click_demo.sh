#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p reports/phase1

KITTI_DATE_ROOT="/home/cpu-57/heetez/lift_depth/liftdepth-risk/data/kitti/raw/2011_09_26"
KITTI_DRIVE_ROOT="$KITTI_DATE_ROOT/2011_09_26_drive_0011_sync"
FRAME_IDX=0
FRAME_ID="0000000000"

echo "===== 1. Export KITTI raw frame to canonical bundle ====="
python tools/preprocess_kitti_raw_to_frame_bundle.py \
  --date-root "$KITTI_DATE_ROOT" \
  --drive-root "$KITTI_DRIVE_ROOT" \
  --frame-idx "$FRAME_IDX" \
  --cameras image_02 image_03 \
  --out-dir data/canonical/kitti_raw/2011_09_26_drive_0011_sync/frame_${FRAME_ID} \
  2>&1 | tee reports/phase1/preprocess_kitti_raw_frame_${FRAME_ID}_latest.log

echo
echo "===== 2. Validate canonical bundle ====="
python tools/validate_frame_bundle.py \
  data/canonical/kitti_raw/2011_09_26_drive_0011_sync/frame_${FRAME_ID}/frame_bundle.json \
  2>&1 | tee reports/phase1/validate_kitti_raw_frame_${FRAME_ID}_latest.log

echo
echo "===== 3. Build generic scene from KITTI bundle ====="
python tools/build_scene_from_frame_bundle.py \
  --bundle data/canonical/kitti_raw/2011_09_26_drive_0011_sync/frame_${FRAME_ID}/frame_bundle.json \
  --out-dir outputs/generic_scene_from_bundle/kitti_raw_2011_09_26_drive_0011_sync_frame_${FRAME_ID} \
  --max-background-points 50000 \
  --max-object-points 700 \
  --frustum-depth 20.0 \
  2>&1 | tee reports/phase1/build_kitti_scene_from_bundle_latest.log

echo
echo "===== 4. Build Phase 7 point-click viewer ====="
python tools/build_phase7_point_click_projection_story.py \
  --input-scene outputs/generic_scene_from_bundle/kitti_raw_2011_09_26_drive_0011_sync_frame_${FRAME_ID}/scene_data.json \
  2>&1 | tee reports/phase1/build_phase7_point_click_kitti_latest.log

echo
echo "===== DONE ====="
echo "Serve with:"
echo "python -m http.server 8027 --directory outputs/phase7_point_click_projection_story/frame_${FRAME_ID}"
echo "Open:"
echo "http://localhost:8027/index.html"
