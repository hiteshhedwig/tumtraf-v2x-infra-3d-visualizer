#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs/phase1b_object_centric_scene/frame_1688626046_047552884/scene_data.json"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs/phase3_camera_pixel_ray_story"


def sanitize_name(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)
    return s.strip("_")


def to_4x4(T: Any) -> np.ndarray:
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    raise ValueError(f"Expected 3x4 or 4x4 transform, got {arr.shape}")


def round_nested(x: Any, ndigits: int = 5) -> Any:
    if isinstance(x, np.ndarray):
        return round_nested(x.tolist(), ndigits)
    if isinstance(x, list):
        return [round_nested(v, ndigits) for v in x]
    if isinstance(x, tuple):
        return [round_nested(v, ndigits) for v in x]
    if isinstance(x, dict):
        return {k: round_nested(v, ndigits) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(float(x)):
            return None
        return round(float(x), ndigits)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return x


def project_points(points_lidar: np.ndarray, lidar2image: Any, width: int, height: int):
    P = np.asarray(lidar2image, dtype=np.float64)
    pts = np.asarray(points_lidar, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)

    hom = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1))], axis=1)
    raw = (P @ hom.T).T
    depth = raw[:, 2]

    valid_depth = depth > 1e-6
    u = np.full((pts.shape[0],), np.nan)
    v = np.full((pts.shape[0],), np.nan)

    u[valid_depth] = raw[valid_depth, 0] / depth[valid_depth]
    v[valid_depth] = raw[valid_depth, 1] / depth[valid_depth]

    in_image = valid_depth & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    return u, v, depth, in_image


def build_center_story(obj: Dict[str, Any], cam: Dict[str, Any]) -> Dict[str, Any]:
    p_lidar = np.asarray(obj["center_lidar"], dtype=np.float64)
    p_lidar_h = np.array([p_lidar[0], p_lidar[1], p_lidar[2], 1.0], dtype=np.float64)

    sensor2lidar = to_4x4(cam["sensor2lidar"])
    lidar2camera = np.linalg.inv(sensor2lidar)

    p_camera_h = lidar2camera @ p_lidar_h
    p_camera = p_camera_h[:3]

    K = np.asarray(cam["camera_intrinsics"], dtype=np.float64)
    k_raw = K @ p_camera

    if abs(k_raw[2]) > 1e-9:
        u_k = k_raw[0] / k_raw[2]
        v_k = k_raw[1] / k_raw[2]
    else:
        u_k = np.nan
        v_k = np.nan

    P = np.asarray(cam["lidar2image"], dtype=np.float64)
    p_img = P @ p_lidar_h

    if abs(p_img[2]) > 1e-9:
        u_p = p_img[0] / p_img[2]
        v_p = p_img[1] / p_img[2]
    else:
        u_p = np.nan
        v_p = np.nan

    width = int(cam["image_width"])
    height = int(cam["image_height"])

    in_image = bool(
        np.isfinite(u_p)
        and np.isfinite(v_p)
        and p_img[2] > 1e-6
        and 0 <= u_p < width
        and 0 <= v_p < height
    )

    return {
        "camera": cam["name"],
        "p_lidar_h": round_nested(p_lidar_h),
        "sensor2lidar": round_nested(sensor2lidar),
        "T_lidar_to_camera": round_nested(lidar2camera),
        "p_camera_h": round_nested(p_camera_h),
        "camera_intrinsics_K": round_nested(K),
        "K_times_p_camera": round_nested(k_raw),
        "pixel_from_K": {
            "u": None if not np.isfinite(u_k) else round(float(u_k), 3),
            "v": None if not np.isfinite(v_k) else round(float(v_k), 3),
            "depth": None if not np.isfinite(p_camera[2]) else round(float(p_camera[2]), 3),
        },
        "lidar2image": round_nested(P),
        "lidar2image_times_p_lidar": round_nested(p_img),
        "pixel_from_lidar2image": {
            "u": None if not np.isfinite(u_p) else round(float(u_p), 3),
            "v": None if not np.isfinite(v_p) else round(float(v_p), 3),
            "depth": None if not np.isfinite(p_img[2]) else round(float(p_img[2]), 3),
        },
        "in_image": in_image,
    }



def build_reverse_ray_story(obj: Dict[str, Any], cam: Dict[str, Any], center_story: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build the reverse educational story:
      camera pixel -> camera ray -> LiDAR ray -> choose depth -> recover 3D point.

    We use the selected object's center pixel as the clicked pixel.
    """
    K = np.asarray(cam["camera_intrinsics"], dtype=np.float64)
    invK = np.linalg.inv(K)

    sensor2lidar = to_4x4(cam["sensor2lidar"])
    R_sensor_to_lidar = sensor2lidar[:3, :3]
    camera_center_lidar = sensor2lidar[:3, 3]

    # Important:
    # For reverse ray math, use pixel_from_K, not pixel_from_lidar2image.
    #
    # Reason:
    #   Reverse ray uses K^-1 and sensor2lidar.
    #   Therefore the pixel must come from the same K + sensor2lidar chain:
    #       p_lidar -> inverse(sensor2lidar) -> p_camera -> K -> pixel
    #
    # lidar2image is still used for final image overlay, but it may include
    # dataset/model-specific projection details. Mixing lidar2image pixel with
    # K^-1 can make the 3D ray point in the wrong direction.
    px = center_story["pixel_from_K"]
    direct_px = center_story["pixel_from_lidar2image"]

    u = px["u"]
    v = px["v"]

    if u is None or v is None:
        return {
            "valid": False,
            "reason": "Selected object's center pixel is not finite.",
        }

    pixel_h = np.array([float(u), float(v), 1.0], dtype=np.float64)

    # This is the camera-frame ray direction where z=1.
    ray_camera = invK @ pixel_h

    # Normalize only for visualization. For reconstruction with depth, use z=1 ray.
    ray_camera_unit = ray_camera / (np.linalg.norm(ray_camera) + 1e-12)
    ray_lidar_unit = R_sensor_to_lidar @ ray_camera_unit
    ray_lidar_unit = ray_lidar_unit / (np.linalg.norm(ray_lidar_unit) + 1e-12)

    # Depth from the forward projection story. In pinhole camera math, if ray_camera.z = 1,
    # then p_camera = camera_depth_z * ray_camera.
    p_camera_h = np.asarray(center_story["p_camera_h"], dtype=np.float64)
    depth_z = float(p_camera_h[2])

    p_camera_reconstructed = depth_z * ray_camera
    p_camera_reconstructed_h = np.array(
        [p_camera_reconstructed[0], p_camera_reconstructed[1], p_camera_reconstructed[2], 1.0],
        dtype=np.float64,
    )

    p_lidar_reconstructed_h = sensor2lidar @ p_camera_reconstructed_h

    object_center_lidar = np.asarray(obj["center_lidar"], dtype=np.float64)
    error = np.linalg.norm(p_lidar_reconstructed_h[:3] - object_center_lidar)

    # Draw a long ray plus a depth-resolved ray segment.
    ray_near = camera_center_lidar
    ray_far = camera_center_lidar + ray_lidar_unit * 60.0
    ray_depth_point = p_lidar_reconstructed_h[:3]

    return {
        "valid": True,
        "pixel_source_for_reverse_ray": "pixel_from_K",
        "pixel_from_K": round_nested(px),
        "pixel_from_lidar2image": round_nested(direct_px),
        "pixel_delta_lidar2image_minus_K": {
            "du": None if direct_px["u"] is None or px["u"] is None else round(float(direct_px["u"] - px["u"]), 4),
            "dv": None if direct_px["v"] is None or px["v"] is None else round(float(direct_px["v"] - px["v"]), 4),
        },
        "pixel_h": round_nested(pixel_h),
        "K_inverse": round_nested(invK),
        "ray_camera_z1": round_nested(ray_camera),
        "ray_camera_unit": round_nested(ray_camera_unit),
        "sensor2lidar_rotation": round_nested(R_sensor_to_lidar),
        "camera_center_lidar": round_nested(camera_center_lidar),
        "ray_lidar_unit": round_nested(ray_lidar_unit),
        "depth_z_from_lidar_object": round(depth_z, 5),
        "p_camera_reconstructed": round_nested(p_camera_reconstructed),
        "p_lidar_reconstructed_h": round_nested(p_lidar_reconstructed_h),
        "object_center_lidar": round_nested(object_center_lidar),
        "reconstruction_error_m": round(float(error), 6),
        "ray_line_web": [
            lidar_point_to_web_list(ray_near),
            lidar_point_to_web_list(ray_far),
        ],
        "depth_segment_web": [
            lidar_point_to_web_list(ray_near),
            lidar_point_to_web_list(ray_depth_point),
        ],
    }


def lidar_point_to_web_list(p_xyz: Any) -> List[float]:
    p = np.asarray(p_xyz, dtype=np.float64).reshape(1, 3)
    out = np.empty((1, 3), dtype=np.float64)
    out[:, 0] = p[:, 0]
    out[:, 1] = p[:, 2]
    out[:, 2] = -p[:, 1]
    return [round(float(v), 5) for v in out[0].tolist()]

def enrich_scene(scene: Dict[str, Any], out_dir: Path, max_projection_points: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    image_dir = out_dir / "camera_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    cameras_by_name = {}

    for cam in scene["cameras"]:
        src = Path(cam["image_path"])
        local_name = sanitize_name(cam["name"]) + "__" + src.name
        dst = image_dir / local_name

        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

        cam["local_image_src"] = f"camera_images/{local_name}"
        cameras_by_name[cam["name"]] = cam

    for obj in scene["objects"]:
        pts = np.asarray(obj.get("points_lidar", []), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3:
            pts = np.zeros((0, 3), dtype=np.float64)

        if pts.shape[0] > max_projection_points:
            idx = rng.choice(pts.shape[0], size=max_projection_points, replace=False)
            pts_for_projection = pts[idx, :3]
        else:
            pts_for_projection = pts[:, :3]

        for proj in obj["projections"]:
            cam = cameras_by_name[proj["camera"]]
            width = int(cam["image_width"])
            height = int(cam["image_height"])

            if pts_for_projection.shape[0] > 0:
                u, v, depth, in_image = project_points(
                    pts_for_projection,
                    cam["lidar2image"],
                    width,
                    height,
                )
                valid = np.flatnonzero(in_image)
                pixels = [
                    [round(float(u[i]), 2), round(float(v[i]), 2)]
                    for i in valid[:max_projection_points]
                ]

                if len(pixels) > 0:
                    pix_arr = np.asarray(pixels, dtype=np.float64)
                    cluster_bbox_2d = [
                        round(float(pix_arr[:, 0].min()), 2),
                        round(float(pix_arr[:, 1].min()), 2),
                        round(float(pix_arr[:, 0].max()), 2),
                        round(float(pix_arr[:, 1].max()), 2),
                    ]
                else:
                    cluster_bbox_2d = None
            else:
                pixels = []
                cluster_bbox_2d = None

            # Project the 8 corners of the 3D GT box.
            box_corners_lidar = np.asarray(obj.get("box_corners_lidar", []), dtype=np.float64)
            if box_corners_lidar.ndim == 2 and box_corners_lidar.shape[0] > 0:
                bu, bv, bdepth, bin_image = project_points(
                    box_corners_lidar,
                    cam["lidar2image"],
                    width,
                    height,
                )
                corner_pixels_all = []
                corner_pixels_in_image = []
                for i in range(box_corners_lidar.shape[0]):
                    if np.isfinite(bu[i]) and np.isfinite(bv[i]):
                        item = [round(float(bu[i]), 2), round(float(bv[i]), 2), bool(bin_image[i])]
                        corner_pixels_all.append(item)
                        if bin_image[i]:
                            corner_pixels_in_image.append([round(float(bu[i]), 2), round(float(bv[i]), 2)])

                if len(corner_pixels_in_image) > 0:
                    cp = np.asarray(corner_pixels_in_image, dtype=np.float64)
                    box_bbox_2d = [
                        round(float(cp[:, 0].min()), 2),
                        round(float(cp[:, 1].min()), 2),
                        round(float(cp[:, 0].max()), 2),
                        round(float(cp[:, 1].max()), 2),
                    ]
                else:
                    box_bbox_2d = None
            else:
                corner_pixels_all = []
                corner_pixels_in_image = []
                box_bbox_2d = None

            proj["sample_pixels"] = pixels
            proj["sample_pixels_count"] = len(pixels)
            proj["cluster_bbox_2d"] = cluster_bbox_2d
            proj["box_corner_pixels"] = corner_pixels_all
            proj["box_corner_pixels_in_image"] = corner_pixels_in_image
            proj["box_bbox_2d"] = box_bbox_2d
            proj["center_story"] = build_center_story(obj, cam)
            proj["reverse_ray_story"] = build_reverse_ray_story(obj, cam, proj["center_story"])

    return scene


def html_template() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TUMTraf-V2X Calibration Lab - Camera Pixel to 3D Ray Story</title>
  <style>
    html, body {
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: #000;
      color: #e8e8e8;
      font-family: Arial, sans-serif;
    }
    #viewer {
      position: absolute;
      left: 0;
      top: 0;
      width: 58vw;
      height: 100vh;
      background: #000;
    }
    #panel {
      position: absolute;
      right: 0;
      top: 0;
      width: 42vw;
      height: 100vh;
      overflow: auto;
      box-sizing: border-box;
      padding: 14px;
      background: #101216;
      border-left: 1px solid #2c2f36;
      color: #e8e8e8;
    }
    h1 { font-size: 18px; margin: 0 0 8px 0; }
    h2 { font-size: 15px; margin: 18px 0 8px 0; }
    h3 { font-size: 13px; margin: 12px 0 6px 0; color: #ffffff; }
    button {
      background: #1d2633;
      border: 1px solid #3a4758;
      color: #e8e8e8;
      border-radius: 6px;
      padding: 6px 8px;
      margin: 4px 4px 4px 0;
      cursor: pointer;
    }
    button:hover { background: #2b384a; }
    select {
      width: 100%;
      padding: 7px;
      background: #1d2633;
      color: #e8e8e8;
      border: 1px solid #3a4758;
      border-radius: 6px;
      margin: 5px 0 8px 0;
    }
    .small {
      font-size: 12px;
      color: #b9bec8;
      line-height: 1.35;
      word-break: break-word;
    }
    .object-card {
      border: 1px solid #30343c;
      border-radius: 8px;
      padding: 9px;
      margin: 8px 0;
      background: #171a20;
      cursor: pointer;
    }
    .object-card:hover { border-color: #7aa2ff; }
    .badge {
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 11px;
      margin-bottom: 5px;
      color: #000;
      font-weight: bold;
    }
    code {
      color: #cfe6ff;
      white-space: pre-wrap;
    }
    pre {
      background: #0b0d10;
      border: 1px solid #2d333d;
      padding: 8px;
      border-radius: 6px;
      overflow-x: auto;
      color: #cfe6ff;
      font-size: 11px;
      line-height: 1.25;
    }
    #hint {
      position: absolute;
      left: 14px;
      top: 12px;
      z-index: 10;
      background: rgba(0,0,0,0.58);
      border: 1px solid rgba(255,255,255,0.16);
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 13px;
      color: #e8e8e8;
    }
    #image-wrap {
      position: relative;
      width: 100%;
      background: #000;
      border: 1px solid #30343c;
      border-radius: 8px;
      overflow: hidden;
    }
    #camera-img {
      width: 100%;
      display: block;
    }
    #overlay {
      position: absolute;
      left: 0;
      top: 0;
      pointer-events: none;
    }
    .status-good { color: #80ff9f; font-weight: bold; }
    .status-warn { color: #ffd166; font-weight: bold; }
  </style>
</head>
<body>
  <div id="viewer"></div>
  <div id="hint">
    Drag: rotate | Scroll: zoom | Right-drag: pan<br/>
    Click object box/center → see camera projection story.
  </div>

  <div id="panel">
    <h1>TUMTraf-V2X Calibration Lab</h1>
    <div class="small">
      <b>Phase 3:</b> camera pixel → 3D ray story<br/>
      <b>Frame:</b><br/><code id="frame-id"></code>
    </div>

    <h2>Toggles</h2>
    <button id="toggle-bg">Toggle background</button>
    <button id="toggle-frustums">Toggle frustums</button>
    <button id="toggle-boxes">Toggle boxes</button>

    <h2>Selected Object</h2>
    <div class="small" id="selected-info">Click an object.</div>

    <h2>Camera Projection</h2>
    <select id="camera-select"></select>
    <div id="image-wrap">
      <img id="camera-img" alt="camera view" />
      <canvas id="overlay"></canvas>
    </div>
    <div class="small" id="projection-summary" style="margin-top:8px;"></div>

    <h2>Transformation Story</h2>
    <div class="small" id="math-story"></div>

    <h2>Objects</h2>
    <div id="object-list"></div>
  </div>

  <script type="importmap">
    {
      "imports": {
        "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
      }
    }
  </script>

  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const SCENE_DATA = __SCENE_JSON__;

    document.getElementById("frame-id").textContent = SCENE_DATA.target_frame;

    const container = document.getElementById('viewer');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);

    const width = container.clientWidth;
    const height = container.clientHeight;

    const viewCamera = new THREE.PerspectiveCamera(60, width / height, 0.05, 2000);
    const center = new THREE.Vector3(...SCENE_DATA.bounds.center);
    const extent = SCENE_DATA.bounds.extent || 100;

    viewCamera.position.set(center.x + extent * 0.45, center.y + extent * 0.28, center.z + extent * 0.45);
    viewCamera.lookAt(center);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(viewCamera, renderer.domElement);
    controls.target.copy(center);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const clickable = [];
    const objectGroups = new Map();
    let selectedObjectId = null;
    let selectedCameraName = null;
    let activeRayGroup = new THREE.Group();
    scene.add(activeRayGroup);

    const camerasByName = new Map();
    SCENE_DATA.cameras.forEach(cam => camerasByName.set(cam.name, cam));

    const grid = new THREE.GridHelper(180, 36, 0x333333, 0x181818);
    grid.position.y = 0;
    scene.add(grid);

    const origin = new THREE.Vector3(0, 0, 0);
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), origin, 8, 0xff4444, 1.0, 0.5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), origin, 8, 0x44ff44, 1.0, 0.5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), origin, 8, 0x4488ff, 1.0, 0.5));

    function hexToThreeColor(hex) { return new THREE.Color(hex); }

    function hexToRgba(hex, alpha) {
      let h = hex.replace("#", "");
      if (h.length === 3) h = h.split("").map(x => x + x).join("");
      const r = parseInt(h.slice(0, 2), 16);
      const g = parseInt(h.slice(2, 4), 16);
      const b = parseInt(h.slice(4, 6), 16);
      return `rgba(${r},${g},${b},${alpha})`;
    }

    function makePoints(points, colorHex, size, opacity) {
      const positions = new Float32Array(points.length * 3);
      for (let i = 0; i < points.length; i++) {
        positions[3 * i + 0] = points[i][0];
        positions[3 * i + 1] = points[i][1];
        positions[3 * i + 2] = points[i][2];
      }

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));

      const mat = new THREE.PointsMaterial({
        size,
        color: hexToThreeColor(colorHex),
        transparent: true,
        opacity,
        sizeAttenuation: true,
        depthWrite: false
      });

      return new THREE.Points(geom, mat);
    }

    const backgroundPoints = makePoints(
      SCENE_DATA.point_cloud.background_points_web,
      "#7aa2c2",
      0.08,
      0.20
    );
    scene.add(backgroundPoints);

    function addLineSegment(a, b, colorHex, opacity = 1.0) {
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(a[0], a[1], a[2]),
        new THREE.Vector3(b[0], b[1], b[2])
      ]);
      const mat = new THREE.LineBasicMaterial({
        color: hexToThreeColor(colorHex),
        transparent: true,
        opacity
      });
      const line = new THREE.Line(geom, mat);
      scene.add(line);
      return line;
    }

    const frustumGroup = new THREE.Group();
    scene.add(frustumGroup);

    const cameraColors = ["#ffcc00", "#00e5ff", "#ff66cc", "#66ff66"];
    SCENE_DATA.cameras.forEach((cam, idx) => {
      const color = cameraColors[idx % cameraColors.length];
      const sphereGeom = new THREE.SphereGeometry(0.35, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({ color: hexToThreeColor(color) });
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(cam.center_web[0], cam.center_web[1], cam.center_web[2]);
      frustumGroup.add(sphere);

      cam.lines_web.forEach(seg => {
        const geom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(seg[0][0], seg[0][1], seg[0][2]),
          new THREE.Vector3(seg[1][0], seg[1][1], seg[1][2])
        ]);
        const mat = new THREE.LineBasicMaterial({ color: hexToThreeColor(color), transparent: true, opacity: 0.9 });
        frustumGroup.add(new THREE.Line(geom, mat));
      });
    });

    function makeBoxMesh(obj) {
      const vertices = [];
      obj.box_corners_web.forEach(p => vertices.push(p[0], p[1], p[2]));

      const indices = [
        0,1,3, 0,3,2,
        4,6,7, 4,7,5,
        0,4,5, 0,5,1,
        2,3,7, 2,7,6,
        0,2,6, 0,6,4,
        1,5,7, 1,7,3
      ];

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
      geom.setIndex(indices);
      geom.computeVertexNormals();

      const mat = new THREE.MeshBasicMaterial({
        color: hexToThreeColor(obj.color),
        transparent: true,
        opacity: 0.06,
        side: THREE.DoubleSide,
        depthWrite: false
      });

      const mesh = new THREE.Mesh(geom, mat);
      mesh.userData.objectId = obj.object_id;
      clickable.push(mesh);
      scene.add(mesh);
      return mesh;
    }

    SCENE_DATA.objects.forEach(obj => {
      const group = { object: obj, pointCloud: null, lines: [], centerSphere: null, mesh: null };

      const pts = makePoints(obj.points_web, obj.color, 0.18, 0.90);
      scene.add(pts);
      group.pointCloud = pts;

      obj.box_edges_web.forEach(edge => {
        group.lines.push(addLineSegment(edge[0], edge[1], obj.color, 0.95));
      });

      const sphereGeom = new THREE.SphereGeometry(0.42, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({ color: hexToThreeColor(obj.color) });
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(obj.center_web[0], obj.center_web[1], obj.center_web[2]);
      sphere.userData.objectId = obj.object_id;
      clickable.push(sphere);
      scene.add(sphere);
      group.centerSphere = sphere;

      group.mesh = makeBoxMesh(obj);
      objectGroups.set(obj.object_id, group);
    });

    const objectList = document.getElementById("object-list");
    SCENE_DATA.objects.forEach((obj, idx) => {
      const div = document.createElement("div");
      div.className = "object-card";
      div.dataset.objectId = obj.object_id;
      div.innerHTML = `
        <span class="badge" style="background:${obj.color}">${obj.class_name}</span><br/>
        <b>${idx + 1}. ${obj.object_id}</b><br/>
        <div class="small">
          Center: <code>[${obj.center_lidar.map(v => v.toFixed(2)).join(", ")}]</code><br/>
          Size: <code>[${obj.size_lwh.map(v => v.toFixed(2)).join(", ")}]</code><br/>
          Points: ${obj.raw_points_inside} raw / ${obj.shown_points} shown
        </div>
      `;
      div.addEventListener("click", () => selectObject(obj.object_id));
      objectList.appendChild(div);
    });

    const camSelect = document.getElementById("camera-select");
    SCENE_DATA.cameras.forEach(cam => {
      const opt = document.createElement("option");
      opt.value = cam.name;
      opt.textContent = cam.name;
      camSelect.appendChild(opt);
    });

    camSelect.addEventListener("change", () => {
      selectedCameraName = camSelect.value;
      refreshSelectedPanels();
    });

    function chooseBestProjection(obj) {
      const sorted = [...obj.projections].sort((a, b) => {
        const av = (a.center_in_image ? 100000 : 0) + (a.sample_pixels_count || 0);
        const bv = (b.center_in_image ? 100000 : 0) + (b.sample_pixels_count || 0);
        return bv - av;
      });
      return sorted[0];
    }

    function matrixHtml(M) {
      if (!M) return "n/a";
      return M.map(row => "[" + row.map(v => {
        if (v === null || v === undefined) return "null";
        return Number(v).toFixed(4);
      }).join(", ") + "]").join("\n");
    }

    function vectorHtml(v) {
      if (!v) return "n/a";
      return "[" + v.map(x => x === null ? "null" : Number(x).toFixed(4)).join(", ") + "]";
    }

    function getSelectedObject() {
      if (!selectedObjectId) return null;
      const group = objectGroups.get(selectedObjectId);
      return group ? group.object : null;
    }

    function getProjection(obj, camName) {
      return obj.projections.find(p => p.camera === camName);
    }

    function drawOverlay(obj, proj, cam) {
      const validRayCount = drawActiveRaysForObject(obj, proj);

      const img = document.getElementById("camera-img");
      const canvas = document.getElementById("overlay");
      const ctx = canvas.getContext("2d");

      function drawNow() {
        const rect = img.getBoundingClientRect();
        canvas.width = Math.max(1, Math.round(rect.width));
        canvas.height = Math.max(1, Math.round(rect.height));
        canvas.style.width = rect.width + "px";
        canvas.style.height = rect.height + "px";

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const sx = canvas.width / cam.image_width;
        const sy = canvas.height / cam.image_height;

        ctx.fillStyle = hexToRgba(obj.color, 0.70);
        const pixels = proj.sample_pixels || [];
        pixels.forEach(([u, v]) => {
          ctx.beginPath();
          ctx.arc(u * sx, v * sy, 2.0, 0, Math.PI * 2);
          ctx.fill();
        });

        // Draw projected 3D box corner bbox in green.
        if (proj.box_bbox_2d) {
          const [x1, y1, x2, y2] = proj.box_bbox_2d;
          ctx.strokeStyle = "rgba(0, 255, 120, 0.95)";
          ctx.lineWidth = 2.5;
          ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);

          ctx.fillStyle = "rgba(0,255,120,0.95)";
          ctx.font = "13px Arial";
          ctx.fillText("projected 3D box", x1 * sx + 4, y1 * sy - 6);
        }

        // Draw projected 3D box corners.
        if (proj.box_corner_pixels_in_image) {
          ctx.fillStyle = "rgba(0,255,120,0.95)";
          proj.box_corner_pixels_in_image.forEach(([u, v]) => {
            ctx.beginPath();
            ctx.arc(u * sx, v * sy, 3.2, 0, Math.PI * 2);
            ctx.fill();
          });
        }

        const story = proj.center_story;
        const px = story.pixel_from_lidar2image;
        if (px && px.u !== null && px.v !== null) {
          const x = px.u * sx;
          const y = px.v * sy;

          ctx.strokeStyle = "rgba(255, 0, 0, 1.0)";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(x - 10, y);
          ctx.lineTo(x + 10, y);
          ctx.moveTo(x, y - 10);
          ctx.lineTo(x, y + 10);
          ctx.stroke();

          ctx.fillStyle = "rgba(255,255,255,0.95)";
          ctx.font = "13px Arial";
          ctx.fillText("object center", x + 12, y - 8);
        }
      }

      if (!img.complete) {
        img.onload = drawNow;
      } else {
        drawNow();
      }
    }


    function drawActiveRaysForObject(obj, selectedProjection) {
      activeRayGroup.clear();

      function addRayLine(seg, colorHex, opacity) {
        const geom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(seg[0][0], seg[0][1], seg[0][2]),
          new THREE.Vector3(seg[1][0], seg[1][1], seg[1][2])
        ]);
        const mat = new THREE.LineBasicMaterial({
          color: hexToThreeColor(colorHex),
          transparent: true,
          opacity: opacity
        });
        const line = new THREE.Line(geom, mat);
        activeRayGroup.add(line);
        return line;
      }

      let validRayCount = 0;

      obj.projections.forEach((projection) => {
        const rayStory = projection.reverse_ray_story;
        if (!rayStory || !rayStory.valid) return;

        const isSelected = projection.camera === selectedProjection.camera;

        // Only draw useful rays: selected camera always, other cameras only if
        // center or object points are visible in the image.
        const isVisibleSomehow =
          projection.center_story?.in_image ||
          projection.center_in_image ||
          (projection.sample_pixels_count || 0) > 0 ||
          (projection.object_points_in_image || 0) > 0;

        if (!isSelected && !isVisibleSomehow) return;

        validRayCount += 1;

        if (isSelected) {
          // Selected camera: strong red depth-resolved segment + faint long ray.
          addRayLine(rayStory.ray_line_web, "#ffffff", 0.28);
          addRayLine(rayStory.depth_segment_web, "#ff0000", 1.0);
        } else {
          // Other visible cameras: secondary cyan/blue rays.
          addRayLine(rayStory.ray_line_web, "#8ecaff", 0.18);
          addRayLine(rayStory.depth_segment_web, "#00d4ff", 0.55);
        }

        const p = rayStory.depth_segment_web[1];
        const sphereGeom = new THREE.SphereGeometry(isSelected ? 0.55 : 0.35, 16, 16);
        const sphereMat = new THREE.MeshBasicMaterial({
          color: hexToThreeColor(isSelected ? "#ff0000" : "#00d4ff")
        });
        const sphere = new THREE.Mesh(sphereGeom, sphereMat);
        sphere.position.set(p[0], p[1], p[2]);
        activeRayGroup.add(sphere);
      });

      return validRayCount;
    }

    function refreshSelectedPanels() {
      const obj = getSelectedObject();
      if (!obj) return;

      if (!selectedCameraName) {
        const best = chooseBestProjection(obj);
        selectedCameraName = best.camera;
      }

      camSelect.value = selectedCameraName;

      const cam = camerasByName.get(selectedCameraName);
      const proj = getProjection(obj, selectedCameraName);
      const story = proj.center_story;

      const img = document.getElementById("camera-img");
      const renderToken = `${obj.object_id}__${selectedCameraName}`;
      img.dataset.renderToken = renderToken;

      const doDraw = () => {
        if (img.dataset.renderToken !== renderToken) return;
        drawOverlay(obj, proj, cam);
      };

      img.onload = doDraw;
      img.src = cam.local_image_src;

      if (img.complete) {
        requestAnimationFrame(doDraw);
      }

      const visibilityStatus = story.in_image
        ? `<span class="status-good">CENTER PROJECTS INSIDE IMAGE</span>`
        : `<span class="status-warn">CENTER OUTSIDE IMAGE / BEHIND CAMERA</span>`;

      document.getElementById("selected-info").innerHTML = `
        <span class="badge" style="background:${obj.color}">${obj.class_name}</span><br/>
        <b>${obj.object_id}</b><br/><br/>

        <b>3D object in LiDAR frame</b><br/>
        center: <code>${vectorHtml(obj.center_lidar)}</code><br/>
        size L/W/H: <code>${vectorHtml(obj.size_lwh)}</code><br/>
        yaw: <code>${obj.yaw_deg.toFixed(2)}°</code><br/>
        points inside: <b>${obj.raw_points_inside}</b><br/>
      `;

      const rayStory = proj.reverse_ray_story;
      const rayStatus = rayStory && rayStory.valid
        ? `<span class="status-good">REVERSE RAY AVAILABLE</span>`
        : `<span class="status-warn">REVERSE RAY NOT AVAILABLE</span>`;

      document.getElementById("projection-summary").innerHTML = `
        <b>Camera:</b> ${selectedCameraName}<br/>
        status: ${visibilityStatus}<br/>
        reverse story: ${rayStatus}<br/>
        visible camera rays drawn: <b>${validRayCount}</b><br/>
        selected camera ray: <span style="color:#ff5555;font-weight:bold;">red</span><br/>
        other visible camera rays: <span style="color:#55d6ff;font-weight:bold;">cyan</span><br/>
        projected cluster pixels shown: <b>${proj.sample_pixels_count}</b><br/>
        cluster 2D bbox: <code>${proj.cluster_bbox_2d ? proj.cluster_bbox_2d.join(", ") : "n/a"}</code><br/>
        projected 3D box bbox: <code>${proj.box_bbox_2d ? proj.box_bbox_2d.join(", ") : "n/a"}</code><br/>
        center pixel from <code>lidar2image</code>:
        <code>u=${story.pixel_from_lidar2image.u}, v=${story.pixel_from_lidar2image.v}</code><br/>
        depth from <code>lidar2image</code>:
        <code>${story.pixel_from_lidar2image.depth}</code>
      `;

      let reverseHtml = "";
      if (rayStory && rayStory.valid) {
        reverseHtml = `
          <h3>5. Reverse story: camera pixel becomes a 3D ray</h3>
          <div class="small">
            A pixel alone does <b>not</b> give a 3D point. It gives a ray.
            We use the selected object's known LiDAR depth only to show where that ray intersects the object center.
          </div>
          <pre>pixel_h = [u, v, 1]
pixel_h = ${vectorHtml(rayStory.pixel_h)}</pre>

          <h3>6. Undo camera intrinsics</h3>
          <pre>K^-1 =
${matrixHtml(rayStory.K_inverse)}</pre>
          <pre>ray_camera = K^-1 @ pixel_h
ray_camera(z=1) = ${vectorHtml(rayStory.ray_camera_z1)}</pre>

          <h3>7. Rotate camera ray into LiDAR coordinates</h3>
          <pre>R_sensor_to_lidar =
${matrixHtml(rayStory.sensor2lidar_rotation)}</pre>
          <pre>ray_lidar_unit = R_sensor_to_lidar @ normalize(ray_camera)
ray_lidar_unit = ${vectorHtml(rayStory.ray_lidar_unit)}</pre>

          <h3>8. Choose depth to recover a 3D point</h3>
          <div class="small">
            Here the depth comes from the LiDAR object center:
            <code>depth_z = ${rayStory.depth_z_from_lidar_object}</code>.
            Without this depth, the point could be anywhere along the ray.
          </div>
          <pre>p_camera(depth) = depth_z * ray_camera
p_camera(depth) = ${vectorHtml(rayStory.p_camera_reconstructed)}</pre>
          <pre>p_lidar_reconstructed = sensor2lidar @ [p_camera(depth), 1]
p_lidar_reconstructed = ${vectorHtml(rayStory.p_lidar_reconstructed_h)}</pre>
          <pre>original object center lidar = ${vectorHtml(rayStory.object_center_lidar)}
reconstruction error meters = ${rayStory.reconstruction_error_m}</pre>
        `;
      } else {
        reverseHtml = `
          <h3>5. Reverse story unavailable</h3>
          <div class="small">
            The selected center pixel is not valid for this camera.
          </div>
        `;
      }

      document.getElementById("math-story").innerHTML = `
        <h3>Forward story: LiDAR object center becomes a camera pixel</h3>

        <h3>1. Start with object center in LiDAR coordinates</h3>
        <pre>p_lidar = ${vectorHtml(story.p_lidar_h)}</pre>

        <h3>2. Convert LiDAR point into camera coordinates</h3>
        <div class="small">
          The PKL gives <code>sensor2lidar</code>, so we invert it:
          <br/><code>T_lidar_to_camera = inverse(sensor2lidar)</code>
        </div>
        <pre>T_lidar_to_camera =
${matrixHtml(story.T_lidar_to_camera)}</pre>
        <pre>p_camera = T_lidar_to_camera @ p_lidar
p_camera = ${vectorHtml(story.p_camera_h)}</pre>

        <h3>3. Project with camera intrinsics K</h3>
        <pre>K =
${matrixHtml(story.camera_intrinsics_K)}</pre>
        <pre>K @ p_camera_xyz = ${vectorHtml(story.K_times_p_camera)}</pre>
        <pre>u = x / z = ${story.pixel_from_K.u}
v = y / z = ${story.pixel_from_K.v}</pre>

        <h3>4. Dataset-provided direct projection</h3>
        <div class="small">
          CoopDet3D also stores the combined matrix <code>lidar2image</code>.
          This is the authoritative direct LiDAR → image projection used for overlay.
        </div>
        <pre>lidar2image =
${matrixHtml(story.lidar2image)}</pre>
        <pre>lidar2image @ p_lidar = ${vectorHtml(story.lidar2image_times_p_lidar)}</pre>
        <pre>u = x / z = ${story.pixel_from_lidar2image.u}
v = y / z = ${story.pixel_from_lidar2image.v}</pre>

        ${reverseHtml}
      `;
    }

    function selectObject(objectId) {
      selectedObjectId = objectId;

      objectGroups.forEach((group, id) => {
        const selected = id === objectId;

        group.pointCloud.material.opacity = selected ? 1.0 : 0.20;
        group.pointCloud.material.size = selected ? 0.30 : 0.12;

        group.lines.forEach(line => {
          line.material.opacity = selected ? 1.0 : 0.18;
        });

        group.centerSphere.scale.setScalar(selected ? 1.8 : 1.0);
        group.mesh.material.opacity = selected ? 0.18 : 0.03;
      });

      const group = objectGroups.get(objectId);
      if (!group) return;

      const obj = group.object;
      selectedCameraName = chooseBestProjection(obj).camera;

      controls.target.set(obj.center_web[0], obj.center_web[1], obj.center_web[2]);
      refreshSelectedPanels();
    }

    renderer.domElement.addEventListener('click', (event) => {
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, viewCamera);
      const hits = raycaster.intersectObjects(clickable, false);
      if (hits.length > 0) {
        const objectId = hits[0].object.userData.objectId;
        if (objectId) selectObject(objectId);
      }
    });

    document.getElementById("toggle-bg").addEventListener("click", () => {
      backgroundPoints.visible = !backgroundPoints.visible;
    });

    document.getElementById("toggle-frustums").addEventListener("click", () => {
      frustumGroup.visible = !frustumGroup.visible;
    });

    document.getElementById("toggle-boxes").addEventListener("click", () => {
      objectGroups.forEach(group => {
        group.lines.forEach(line => line.visible = !line.visible);
        group.mesh.visible = !group.mesh.visible;
      });
    });

    scene.add(new THREE.AmbientLight(0xffffff, 0.8));

    window.addEventListener('resize', () => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      viewCamera.aspect = w / h;
      viewCamera.updateProjectionMatrix();
      renderer.setSize(w, h);
      refreshSelectedPanels();
    });

    function animate() {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, viewCamera);
    }

    animate();

    if (SCENE_DATA.objects.length > 0) {
      selectObject(SCENE_DATA.objects[0].object_id);
    }
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-scene", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--max-projection-points", type=int, default=600)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    scene = json.loads(args.input_scene.read_text())

    short_frame = scene["target_frame"].split("_s110")[0]
    out_dir = args.out_root / f"frame_{short_frame}"
    out_dir.mkdir(parents=True, exist_ok=True)

    enriched = enrich_scene(
        scene=scene,
        out_dir=out_dir,
        max_projection_points=args.max_projection_points,
        seed=args.seed,
    )

    out_scene = out_dir / "scene_data.json"
    out_html = out_dir / "index.html"

    out_scene.write_text(json.dumps(enriched, indent=2))

    html = html_template().replace("__SCENE_JSON__", json.dumps(enriched))
    out_html.write_text(html)

    print("===== Phase 3 camera-pixel-to-3D-ray story viewer built =====")
    print("Input scene:", args.input_scene)
    print("Output dir:", out_dir)
    print("HTML:", out_html)
    print("Scene JSON:", out_scene)
    print("Cameras:", len(enriched["cameras"]))
    print("Objects:", len(enriched["objects"]))

    print("\nCamera image copies:")
    for cam in enriched["cameras"]:
        print(" -", cam["name"], "->", cam["local_image_src"])

    print("\nSample object projections:")
    for obj in enriched["objects"][:20]:
        best = max(
            obj["projections"],
            key=lambda p: (1 if p["center_story"]["in_image"] else 0, p.get("sample_pixels_count", 0)),
        )
        print(
            f" - {obj['object_id']} {obj['class_name']:12s} "
            f"best_camera={best['camera']} "
            f"center_in={best['center_story']['in_image']} "
            f"cluster_pixels={best.get('sample_pixels_count', 0)} "
            f"pixel={best['center_story']['pixel_from_lidar2image']}"
        )


if __name__ == "__main__":
    main()
