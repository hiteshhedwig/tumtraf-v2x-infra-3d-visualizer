#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p reports/phase1

echo "===== 1. Export clean Phase 1B scene to canonical bundle ====="
python tools/export_scene_to_frame_bundle.py \
  --scene outputs/phase1b_object_centric_scene/frame_1688626046_047552884/scene_data.json \
  --out-dir data/canonical/tumtraf_v2x/frame_1688626046_047552884 \
  2>&1 | tee reports/phase1/export_phase1b_to_frame_bundle_latest.log

echo
echo "===== 2. Validate canonical frame bundle ====="
python tools/validate_frame_bundle.py \
  data/canonical/tumtraf_v2x/frame_1688626046_047552884/frame_bundle.json \
  2>&1 | tee reports/phase1/validate_frame_bundle_latest.log

echo
echo "===== 3. Build generic scene from canonical bundle ====="
python tools/build_scene_from_frame_bundle.py \
  --bundle data/canonical/tumtraf_v2x/frame_1688626046_047552884/frame_bundle.json \
  --out-dir outputs/generic_scene_from_bundle/frame_1688626046_047552884 \
  --max-background-points 7000 \
  --max-object-points 700 \
  --frustum-depth 6.0 \
  2>&1 | tee reports/phase1/build_scene_from_clean_bundle_latest.log

echo
echo "===== 4. Build Phase 3 viewer from generic scene ====="
python tools/build_phase3_camera_pixel_ray_story.py \
  --input-scene outputs/generic_scene_from_bundle/frame_1688626046_047552884/scene_data.json \
  --max-projection-points 600 \
  2>&1 | tee reports/phase1/build_phase3_from_clean_generic_bundle_latest.log

echo
echo "===== DONE ====="
echo "Serve with:"
echo "python -m http.server 8023 --directory outputs/phase3_camera_pixel_ray_story/frame_1688626046_047552884"
echo "Open:"
echo "http://localhost:8023/index.html"
