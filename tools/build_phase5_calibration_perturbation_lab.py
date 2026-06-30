#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "outputs/phase4_image_box_to_3d_selector/frame_1688626046_047552884"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/phase5_calibration_perturbation_lab/frame_1688626046_047552884"


CSS_INSERT = r'''
    .slider-row {
      display: grid;
      grid-template-columns: 72px 1fr 62px;
      gap: 8px;
      align-items: center;
      margin: 6px 0;
      font-size: 12px;
      color: #cfd6e3;
    }
    .slider-row input {
      width: 100%;
    }
    .slider-value {
      color: #ffd166;
      font-family: monospace;
      text-align: right;
    }
    .legend-line {
      display: inline-block;
      width: 28px;
      height: 0;
      border-top: 3px solid #ff00ff;
      margin-right: 6px;
      vertical-align: middle;
    }
'''

CONTROLS_INSERT = r'''
    <h2>Calibration Perturbation</h2>
    <div class="small">
      These sliders simulate small extrinsic calibration errors. The solid boxes are the nominal projection.
      The dashed magenta boxes are the perturbed projection.
    </div>

    <div class="slider-row">
      <label>Δx m</label>
      <input id="pert-dx" type="range" min="-2" max="2" step="0.02" value="0" />
      <span id="pert-dx-val" class="slider-value">0.00</span>
    </div>
    <div class="slider-row">
      <label>Δy m</label>
      <input id="pert-dy" type="range" min="-2" max="2" step="0.02" value="0" />
      <span id="pert-dy-val" class="slider-value">0.00</span>
    </div>
    <div class="slider-row">
      <label>Δz m</label>
      <input id="pert-dz" type="range" min="-2" max="2" step="0.02" value="0" />
      <span id="pert-dz-val" class="slider-value">0.00</span>
    </div>
    <div class="slider-row">
      <label>yaw °</label>
      <input id="pert-yaw" type="range" min="-8" max="8" step="0.05" value="0" />
      <span id="pert-yaw-val" class="slider-value">0.00</span>
    </div>
    <div class="slider-row">
      <label>pitch °</label>
      <input id="pert-pitch" type="range" min="-8" max="8" step="0.05" value="0" />
      <span id="pert-pitch-val" class="slider-value">0.00</span>
    </div>
    <div class="slider-row">
      <label>roll °</label>
      <input id="pert-roll" type="range" min="-8" max="8" step="0.05" value="0" />
      <span id="pert-roll-val" class="slider-value">0.00</span>
    </div>

    <button id="reset-perturb">Reset perturbation</button>

    <div class="small" style="margin-top:8px;">
      <span class="legend-line"></span> dashed magenta = perturbed calibration projection
    </div>
'''

STATE_INSERT = r'''
    const calibrationPerturb = {
      dx: 0,
      dy: 0,
      dz: 0,
      yawDeg: 0,
      pitchDeg: 0,
      rollDeg: 0
    };
'''

PERTURB_FUNCTIONS = r'''
    function degToRad(deg) {
      return deg * Math.PI / 180.0;
    }

    function hasCalibrationPerturbation() {
      return (
        Math.abs(calibrationPerturb.dx) > 1e-9 ||
        Math.abs(calibrationPerturb.dy) > 1e-9 ||
        Math.abs(calibrationPerturb.dz) > 1e-9 ||
        Math.abs(calibrationPerturb.yawDeg) > 1e-9 ||
        Math.abs(calibrationPerturb.pitchDeg) > 1e-9 ||
        Math.abs(calibrationPerturb.rollDeg) > 1e-9
      );
    }

    function mat3MulVec(M, v) {
      return [
        M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
        M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
        M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
      ];
    }

    function mat3Mul(A, B) {
      const C = [[0,0,0],[0,0,0],[0,0,0]];
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          C[r][c] = A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c];
        }
      }
      return C;
    }

    function rotX(a) {
      const c = Math.cos(a), s = Math.sin(a);
      return [[1,0,0],[0,c,-s],[0,s,c]];
    }

    function rotY(a) {
      const c = Math.cos(a), s = Math.sin(a);
      return [[c,0,s],[0,1,0],[-s,0,c]];
    }

    function rotZ(a) {
      const c = Math.cos(a), s = Math.sin(a);
      return [[c,-s,0],[s,c,0],[0,0,1]];
    }

    function perturbLidarPoint(p) {
      const yaw = degToRad(calibrationPerturb.yawDeg);
      const pitch = degToRad(calibrationPerturb.pitchDeg);
      const roll = degToRad(calibrationPerturb.rollDeg);

      const R = mat3Mul(rotZ(yaw), mat3Mul(rotY(pitch), rotX(roll)));
      const q = mat3MulVec(R, p);

      return [
        q[0] + calibrationPerturb.dx,
        q[1] + calibrationPerturb.dy,
        q[2] + calibrationPerturb.dz,
      ];
    }

    function projectPointWithLidar2Image(p, lidar2image) {
      const h = [p[0], p[1], p[2], 1.0];

      const x =
        lidar2image[0][0] * h[0] +
        lidar2image[0][1] * h[1] +
        lidar2image[0][2] * h[2] +
        lidar2image[0][3] * h[3];

      const y =
        lidar2image[1][0] * h[0] +
        lidar2image[1][1] * h[1] +
        lidar2image[1][2] * h[2] +
        lidar2image[1][3] * h[3];

      const z =
        lidar2image[2][0] * h[0] +
        lidar2image[2][1] * h[1] +
        lidar2image[2][2] * h[2] +
        lidar2image[2][3] * h[3];

      if (!Number.isFinite(z) || z <= 1e-6) return null;

      return {
        u: x / z,
        v: y / z,
        depth: z
      };
    }

    function projectPerturbedBoxBbox(obj, cam) {
      if (!obj.box_corners_lidar || !cam.lidar2image) return null;

      const pixels = [];

      obj.box_corners_lidar.forEach(p => {
        const perturbed = perturbLidarPoint(p);
        const px = projectPointWithLidar2Image(perturbed, cam.lidar2image);

        if (!px) return;

        if (
          Number.isFinite(px.u) &&
          Number.isFinite(px.v) &&
          px.u >= 0 &&
          px.u < cam.image_width &&
          px.v >= 0 &&
          px.v < cam.image_height
        ) {
          pixels.push([px.u, px.v]);
        }
      });

      if (pixels.length === 0) return null;

      const xs = pixels.map(p => p[0]);
      const ys = pixels.map(p => p[1]);

      return {
        bbox: [
          Math.min(...xs),
          Math.min(...ys),
          Math.max(...xs),
          Math.max(...ys)
        ],
        visibleCorners: pixels.length
      };
    }

    function updatePerturbationFromSliders() {
      calibrationPerturb.dx = Number(document.getElementById("pert-dx").value);
      calibrationPerturb.dy = Number(document.getElementById("pert-dy").value);
      calibrationPerturb.dz = Number(document.getElementById("pert-dz").value);
      calibrationPerturb.yawDeg = Number(document.getElementById("pert-yaw").value);
      calibrationPerturb.pitchDeg = Number(document.getElementById("pert-pitch").value);
      calibrationPerturb.rollDeg = Number(document.getElementById("pert-roll").value);

      document.getElementById("pert-dx-val").textContent = calibrationPerturb.dx.toFixed(2);
      document.getElementById("pert-dy-val").textContent = calibrationPerturb.dy.toFixed(2);
      document.getElementById("pert-dz-val").textContent = calibrationPerturb.dz.toFixed(2);
      document.getElementById("pert-yaw-val").textContent = calibrationPerturb.yawDeg.toFixed(2);
      document.getElementById("pert-pitch-val").textContent = calibrationPerturb.pitchDeg.toFixed(2);
      document.getElementById("pert-roll-val").textContent = calibrationPerturb.rollDeg.toFixed(2);

      drawImageOverlay();
    }

    function resetPerturbation() {
      ["pert-dx", "pert-dy", "pert-dz", "pert-yaw", "pert-pitch", "pert-roll"].forEach(id => {
        document.getElementById(id).value = 0;
      });
      updatePerturbationFromSliders();
    }

'''

PERTURBED_DRAW_INSERT = r'''
          if (hasCalibrationPerturbation()) {
            const pert = projectPerturbedBoxBbox(obj, cam);
            if (pert && pert.bbox) {
              const [px1, py1, px2, py2] = pert.bbox;

              ctx.save();
              ctx.setLineDash([8, 5]);
              ctx.strokeStyle = isSelected ? "rgba(255,0,255,1.0)" : "rgba(255,0,255,0.70)";
              ctx.lineWidth = isSelected ? 3.2 : 1.8;
              ctx.strokeRect(px1 * sx, py1 * sy, (px2 - px1) * sx, (py2 - py1) * sy);

              if (isSelected) {
                ctx.fillStyle = "rgba(255,0,255,1.0)";
                ctx.font = "bold 13px Arial";
                ctx.fillText("perturbed", px1 * sx + 4, py2 * sy + 14);
              }
              ctx.restore();
            }
          }
'''

PERTURBED_3D_FUNCTIONS = r"""
    function lidarToWeb(p) {
      return [p[0], p[2], -p[1]];
    }

    function drawPerturbed3DOverlay() {
      activePerturbed3DGroup.clear();

      if (!hasCalibrationPerturbation()) return;
      if (!selectedObjectId || !selectedCameraName) return;

      const group = objectGroups.get(selectedObjectId);
      if (!group) return;

      const obj = group.object;
      const cam = camerasByName.get(selectedCameraName);
      if (!cam) return;

      if (!obj.box_corners_lidar || obj.box_corners_lidar.length < 8) return;

      // Magenta ghost box: selected object under the synthetic wrong calibration.
      const perturbedCornersWeb = obj.box_corners_lidar.map(p => {
        const q = perturbLidarPoint(p);
        return lidarToWeb(q);
      });

      const edgePairs = [
        [0,1], [1,3], [3,2], [2,0],
        [4,5], [5,7], [7,6], [6,4],
        [0,4], [1,5], [2,6], [3,7],
      ];

      edgePairs.forEach(([i, j]) => {
        addLineToGroup(activePerturbed3DGroup, perturbedCornersWeb[i], perturbedCornersWeb[j], "#ff00ff", 0.95);
      });

      const perturbedCenterLidar = perturbLidarPoint(obj.center_lidar);
      const perturbedCenterWeb = lidarToWeb(perturbedCenterLidar);

      const sphereGeom = new THREE.SphereGeometry(0.48, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({
        color: hexToThreeColor("#ff00ff"),
        transparent: true,
        opacity: 0.95
      });
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(perturbedCenterWeb[0], perturbedCenterWeb[1], perturbedCenterWeb[2]);
      activePerturbed3DGroup.add(sphere);

      // Magenta ray from selected camera to perturbed center.
      addLineToGroup(activePerturbed3DGroup, cam.center_web, perturbedCenterWeb, "#ff00ff", 1.0);

      const dx = perturbedCenterWeb[0] - cam.center_web[0];
      const dy = perturbedCenterWeb[1] - cam.center_web[1];
      const dz = perturbedCenterWeb[2] - cam.center_web[2];
      const n = Math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9;

      const far = [
        cam.center_web[0] + 60.0 * dx / n,
        cam.center_web[1] + 60.0 * dy / n,
        cam.center_web[2] + 60.0 * dz / n,
      ];

      addLineToGroup(activePerturbed3DGroup, cam.center_web, far, "#ff00ff", 0.22);
    }

"""

EVENTS_INSERT = r'''
    ["pert-dx", "pert-dy", "pert-dz", "pert-yaw", "pert-pitch", "pert-roll"].forEach(id => {
      document.getElementById(id).addEventListener("input", updatePerturbationFromSliders);
    });

    document.getElementById("reset-perturb").addEventListener("click", resetPerturbation);

    updatePerturbationFromSliders();

'''


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"Could not find block for: {label}")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    src = args.input_dir
    dst = args.output_dir

    if not (src / "index.html").exists():
        raise FileNotFoundError(f"Missing Phase 4 index.html: {src / 'index.html'}")

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    html_path = dst / "index.html"
    html = html_path.read_text()

    html = html.replace(
        "TUMTraf-V2X Calibration Lab - Image Box to 3D Selector",
        "TUMTraf-V2X Calibration Lab - Calibration Perturbation Lab",
    )
    html = html.replace(
        "Phase 4: click projected object box in image",
        "Phase 5: calibration perturbation sliders",
    )
    html = html.replace(
        "<b>Phase 4:</b> image box → 3D object/rays",
        "<b>Phase 5:</b> calibration perturbation sliders",
    )

    html = replace_once(
        html,
        "    #hint {",
        CSS_INSERT + "\n    #hint {",
        "CSS insert",
    )

    html = replace_once(
        html,
        '    <button id="toggle-frustums">Toggle frustums</button>',
        '    <button id="toggle-frustums">Toggle frustums</button>\n' + CONTROLS_INSERT,
        "controls insert",
    )

    html = replace_once(
        html,
        "    let show3DBoxes = false;\n    let lastImageClick = null;",
        "    let show3DBoxes = false;\n    let lastImageClick = null;\n" + STATE_INSERT,
        "state insert",
    )

    html = replace_once(
        html,
        "    const activeRayGroup = new THREE.Group();\n    scene.add(activeRayGroup);",
        "    const activeRayGroup = new THREE.Group();\n    scene.add(activeRayGroup);\n\n    const activePerturbed3DGroup = new THREE.Group();\n    scene.add(activePerturbed3DGroup);",
        "perturbed 3D group insert",
    )

    html = replace_once(
        html,
        "    function drawImageOverlay() {",
        PERTURB_FUNCTIONS + "\n    function drawImageOverlay() {",
        "perturb functions insert",
    )

    html = replace_once(
        html,
        "    function updatePerturbationFromSliders() {",
        PERTURBED_3D_FUNCTIONS + "\n    function updatePerturbationFromSliders() {",
        "perturbed 3D functions insert",
    )

    html = replace_once(
        html,
        '          ctx.fillText(`${obj.object_id} ${obj.class_name}`, x1 * sx + 4, y1 * sy - 4);',
        '          ctx.fillText(`${obj.object_id} ${obj.class_name}`, x1 * sx + 4, y1 * sy - 4);\n' + PERTURBED_DRAW_INSERT,
        "perturbed draw insert",
    )

    html = replace_once(
        html,
        "      drawImageOverlay();\n    }\n\n    function resetPerturbation()",
        "      drawImageOverlay();\n      drawPerturbed3DOverlay();\n    }\n\n    function resetPerturbation()",
        "slider updates perturbed 3D overlay",
    )

    html = replace_once(
        html,
        "      drawImageOverlay();\n    }\n\n    function selectObject",
        "      drawImageOverlay();\n      drawPerturbed3DOverlay();\n    }\n\n    function selectObject",
        "selection updates perturbed 3D overlay",
    )

    html = html.replace(
        "      <span class=\"legend-line\"></span> dashed magenta = perturbed calibration projection",
        "      <span class=\"legend-line\"></span> dashed magenta image box + magenta 3D ghost/ray = perturbed calibration",
    )

    html = replace_once(
        html,
        "    scene.add(new THREE.AmbientLight(0xffffff, 0.8));",
        EVENTS_INSERT + "\n    scene.add(new THREE.AmbientLight(0xffffff, 0.8));",
        "events insert",
    )

    html_path.write_text(html)

    print("===== Phase 5 calibration perturbation lab built =====")
    print("Input Phase 4 dir:", src)
    print("Output dir:", dst)
    print("HTML:", html_path)
    print("Serve with:")
    print(f"python -m http.server 8025 --directory {dst}")


if __name__ == "__main__":
    main()
