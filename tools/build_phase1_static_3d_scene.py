#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    from PIL import Image
except Exception:
    Image = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "configs/phase1_frame_manifest.json"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs/phase1_static_3d_scene"


def lidar_to_web(points_xyz: np.ndarray) -> np.ndarray:
    """
    Convert LiDAR coordinates to Three.js-friendly coordinates.

    LiDAR convention kept conceptually:
      x: forward
      y: left/right
      z: up

    Three.js convention:
      y is visually up

    Mapping:
      web_x = lidar_x
      web_y = lidar_z
      web_z = -lidar_y
    """
    pts = np.asarray(points_xyz, dtype=np.float32)
    out = np.empty_like(pts[:, :3], dtype=np.float32)
    out[:, 0] = pts[:, 0]
    out[:, 1] = pts[:, 2]
    out[:, 2] = -pts[:, 1]
    return out


def point_lidar_to_web(p: np.ndarray) -> List[float]:
    p = np.asarray(p, dtype=np.float32).reshape(1, 3)
    return lidar_to_web(p)[0].tolist()


def infer_point_dim(raw: np.ndarray) -> int:
    """
    Infer point dimension for processed .bin files.
    Common formats: x,y,z,intensity or x,y,z,intensity,timestamp.
    """
    candidates = [5, 4, 6, 7]
    best_dim = None
    best_score = -1e18

    for dim in candidates:
        if raw.size % dim != 0:
            continue
        pts = raw.reshape(-1, dim)
        if pts.shape[0] < 100:
            continue

        xyz = pts[:, :3]
        finite_ratio = np.isfinite(xyz).all(axis=1).mean()
        if finite_ratio < 0.95:
            continue

        q99 = np.percentile(np.abs(xyz), 99, axis=0)
        xy_extent = np.percentile(xyz[:, :2], 99, axis=0) - np.percentile(xyz[:, :2], 1, axis=0)

        # Plausibility score: real point clouds have reasonable z and meaningful xy extent.
        score = float(finite_ratio)
        score += float(np.clip(xy_extent.mean() / 50.0, 0.0, 2.0))
        score -= float(max(q99[2] - 30.0, 0.0) / 30.0)
        score -= float(max(q99[:2].max() - 300.0, 0.0) / 300.0)

        # Prefer 5 slightly because many mmdet3d processed bins use 5 dims.
        if dim == 5:
            score += 0.05
        if dim == 4:
            score += 0.02

        if score > best_score:
            best_score = score
            best_dim = dim

    if best_dim is None:
        raise RuntimeError("Could not infer point dimension for .bin point cloud.")

    return best_dim


def load_point_cloud_bin(path: Path, max_points: int, seed: int) -> Tuple[np.ndarray, int, int]:
    raw = np.fromfile(path, dtype=np.float32)
    dim = infer_point_dim(raw)
    pts = raw.reshape(-1, dim)

    xyz = pts[:, :3]
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]

    # Remove extreme junk, but keep generous infrastructure range.
    keep = (
        (np.abs(xyz[:, 0]) < 250)
        & (np.abs(xyz[:, 1]) < 250)
        & (xyz[:, 2] > -20)
        & (xyz[:, 2] < 50)
    )
    xyz = xyz[keep]

    original_count = int(xyz.shape[0])

    if xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz.shape[0], size=max_points, replace=False)
        xyz = xyz[idx]

    return xyz.astype(np.float32), dim, original_count


def make_point_colors(xyz: np.ndarray) -> np.ndarray:
    """
    Simple height/distance-based RGB colors for the point cloud.
    """
    z = xyz[:, 2]
    d = np.linalg.norm(xyz[:, :2], axis=1)

    zn = (z - np.percentile(z, 2)) / (np.percentile(z, 98) - np.percentile(z, 2) + 1e-6)
    zn = np.clip(zn, 0, 1)

    dn = d / (np.percentile(d, 98) + 1e-6)
    dn = np.clip(dn, 0, 1)

    colors = np.zeros((xyz.shape[0], 3), dtype=np.float32)
    colors[:, 0] = 0.20 + 0.80 * zn
    colors[:, 1] = 0.75 - 0.35 * dn
    colors[:, 2] = 1.00 - 0.75 * zn
    colors = np.clip(colors, 0, 1)
    return colors


def read_image_size(path: Path) -> Tuple[int, int]:
    if Image is None:
        return 1920, 1200
    with Image.open(path) as img:
        return img.size  # width, height


def make_homogeneous_4x4(sensor2lidar_3x4: Any) -> np.ndarray:
    arr = np.asarray(sensor2lidar_3x4, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape != (3, 4):
        raise ValueError(f"Expected sensor2lidar shape 3x4 or 4x4, got {arr.shape}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :4] = arr
    return T


def transform_points(T: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([pts, ones], axis=1)
    out = (T @ hom.T).T[:, :3]
    return out


def camera_frustum_from_calib(
    cam_name: str,
    cam: Dict[str, Any],
    frustum_depth: float,
) -> Dict[str, Any]:
    K = np.asarray(cam["camera_intrinsics"], dtype=np.float64)
    T_sensor_to_lidar = make_homogeneous_4x4(cam["sensor2lidar"])

    image_path = Path(cam["resolved_image_path"])
    width, height = read_image_size(image_path)

    center_lidar = transform_points(T_sensor_to_lidar, np.array([[0.0, 0.0, 0.0]]))[0]

    corners_px = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(width), 0.0, 1.0],
            [float(width), float(height), 1.0],
            [0.0, float(height), 1.0],
        ],
        dtype=np.float64,
    )

    invK = np.linalg.inv(K)
    rays_cam = (invK @ corners_px.T).T
    # camera convention: ray has z=1 after K^-1. Scale to chosen depth.
    corners_cam = rays_cam * frustum_depth
    corners_lidar = transform_points(T_sensor_to_lidar, corners_cam)

    # Camera local axes in lidar frame.
    axis_len = frustum_depth * 0.20
    axis_cam = np.array(
        [
            [axis_len, 0.0, 0.0],
            [0.0, axis_len, 0.0],
            [0.0, 0.0, axis_len],
        ],
        dtype=np.float64,
    )
    axis_lidar = transform_points(T_sensor_to_lidar, axis_cam)

    lines_lidar = []

    # center to corners
    for c in corners_lidar:
        lines_lidar.append([center_lidar.tolist(), c.tolist()])

    # far-plane rectangle
    for i in range(4):
        a = corners_lidar[i]
        b = corners_lidar[(i + 1) % 4]
        lines_lidar.append([a.tolist(), b.tolist()])

    return {
        "name": cam_name,
        "group": cam["group"],
        "image_path": cam["resolved_image_path"],
        "image_width": width,
        "image_height": height,
        "center_lidar": center_lidar.tolist(),
        "center_web": point_lidar_to_web(center_lidar),
        "corners_lidar": corners_lidar.tolist(),
        "corners_web": lidar_to_web(corners_lidar.astype(np.float32)).tolist(),
        "lines_web": [
            [point_lidar_to_web(np.asarray(a)), point_lidar_to_web(np.asarray(b))]
            for a, b in lines_lidar
        ],
        "axis_web": {
            "x": [point_lidar_to_web(center_lidar), point_lidar_to_web(axis_lidar[0])],
            "y": [point_lidar_to_web(center_lidar), point_lidar_to_web(axis_lidar[1])],
            "z": [point_lidar_to_web(center_lidar), point_lidar_to_web(axis_lidar[2])],
        },
        "camera_intrinsics": cam["camera_intrinsics"],
        "sensor2lidar": cam["sensor2lidar"],
        "lidar2image": cam["lidar2image"],
    }


def build_scene_data(manifest: Dict[str, Any], max_points: int, seed: int, frustum_depth: float) -> Dict[str, Any]:
    lidar_path = Path(manifest["paths"]["registered_lidar_resolved"])
    if not lidar_path.exists():
        raise FileNotFoundError(lidar_path)

    xyz, point_dim, original_count = load_point_cloud_bin(lidar_path, max_points=max_points, seed=seed)
    points_web = lidar_to_web(xyz)
    colors = make_point_colors(xyz)

    cameras = []
    for cam_name, cam in manifest["cameras"].items():
        cameras.append(camera_frustum_from_calib(cam_name, cam, frustum_depth=frustum_depth))

    mins = points_web.min(axis=0)
    maxs = points_web.max(axis=0)
    center = (mins + maxs) / 2.0
    extent = float(np.linalg.norm(maxs - mins))

    return {
        "title": "TUMTraf-V2X BEV Calibration Lab - Phase 1",
        "target_frame": manifest["target_frame"],
        "train_index": manifest["train_index"],
        "point_cloud": {
            "path": str(lidar_path),
            "inferred_point_dim": point_dim,
            "original_count_after_filter": original_count,
            "shown_count": int(points_web.shape[0]),
            "points_web": np.round(points_web, 4).tolist(),
            "points_lidar": np.round(xyz, 4).tolist(),
            "colors": np.round(colors, 4).tolist(),
        },
        "cameras": cameras,
        "bounds": {
            "min": mins.tolist(),
            "max": maxs.tolist(),
            "center": center.tolist(),
            "extent": extent,
        },
        "coordinate_mapping": {
            "lidar_to_web": "web_x=lidar_x, web_y=lidar_z, web_z=-lidar_y",
            "lidar_axes": {
                "x": "forward",
                "y": "left/right",
                "z": "up",
            },
        },
    }


def html_template(scene_data: Dict[str, Any]) -> str:
    scene_json = json.dumps(scene_data)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TUMTraf-V2X BEV Calibration Lab - Phase 1</title>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: #000;
      color: #e8e8e8;
      font-family: Arial, sans-serif;
    }}
    #viewer {{
      position: absolute;
      left: 0;
      top: 0;
      width: 74vw;
      height: 100vh;
      background: #000;
    }}
    #panel {{
      position: absolute;
      right: 0;
      top: 0;
      width: 26vw;
      height: 100vh;
      overflow: auto;
      box-sizing: border-box;
      padding: 16px;
      background: #101216;
      border-left: 1px solid #2c2f36;
      color: #e8e8e8;
    }}
    h1 {{
      font-size: 18px;
      margin: 0 0 8px 0;
    }}
    h2 {{
      font-size: 15px;
      margin: 18px 0 8px 0;
      color: #ffffff;
    }}
    .small {{
      font-size: 12px;
      color: #b9bec8;
      line-height: 1.35;
      word-break: break-word;
    }}
    .camera-card {{
      border: 1px solid #30343c;
      border-radius: 8px;
      padding: 10px;
      margin: 10px 0;
      background: #171a20;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      background: #26313f;
      color: #dcecff;
      font-size: 11px;
      margin-bottom: 5px;
    }}
    code {{
      color: #cfe6ff;
    }}
    #hint {{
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
    }}
  </style>
</head>
<body>
  <div id="viewer"></div>
  <div id="hint">
    Drag: rotate | Scroll: zoom | Right-drag: pan<br/>
    Phase 1: point cloud + camera frustums
  </div>
  <div id="panel">
    <h1>TUMTraf-V2X Calibration Lab</h1>
    <div class="small">
      <b>Phase 1:</b> static interactive 3D scene<br/>
      <b>Frame:</b><br/><code id="frame-id"></code>
    </div>

    <h2>Point Cloud</h2>
    <div class="small" id="pc-summary"></div>

    <h2>Coordinate Mapping</h2>
    <div class="small">
      LiDAR → WebGL:<br/>
      <code>web_x = lidar_x</code><br/>
      <code>web_y = lidar_z</code><br/>
      <code>web_z = -lidar_y</code>
    </div>

    <h2>Cameras</h2>
    <div id="camera-list"></div>

    <h2>Next Phase</h2>
    <div class="small">
      Phase 2 will add click selection. Clicking a LiDAR point will show:
      <br/><br/>
      <code>p_lidar → p_camera → pixel(u,v)</code>
      <br/><br/>
      using <code>sensor2lidar</code>, <code>lidar2image</code>, and
      <code>camera_intrinsics</code>.
    </div>
  </div>

  <script type="importmap">
    {{
      "imports": {{
        "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
      }}
    }}
  </script>

  <script type="module">
    import * as THREE from 'three';
    import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

    const SCENE_DATA = {scene_json};

    document.getElementById("frame-id").textContent = SCENE_DATA.target_frame;
    document.getElementById("pc-summary").innerHTML = `
      Source: <code>${{SCENE_DATA.point_cloud.path}}</code><br/>
      Inferred point dim: <b>${{SCENE_DATA.point_cloud.inferred_point_dim}}</b><br/>
      Points after filter: <b>${{SCENE_DATA.point_cloud.original_count_after_filter}}</b><br/>
      Points shown: <b>${{SCENE_DATA.point_cloud.shown_count}}</b>
    `;

    const camList = document.getElementById("camera-list");
    SCENE_DATA.cameras.forEach((cam, idx) => {{
      const div = document.createElement("div");
      div.className = "camera-card";
      div.innerHTML = `
        <span class="badge">${{cam.group}}</span><br/>
        <b>${{idx + 1}}. ${{cam.name}}</b><br/>
        <div class="small">
          Image: <code>${{cam.image_path}}</code><br/>
          Size: ${{cam.image_width}} × ${{cam.image_height}}<br/>
          Center in LiDAR:<br/>
          <code>[${{cam.center_lidar.map(v => v.toFixed(3)).join(", ")}}]</code>
        </div>
      `;
      camList.appendChild(div);
    }});

    const container = document.getElementById('viewer');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);

    const width = container.clientWidth;
    const height = container.clientHeight;

    const viewCamera = new THREE.PerspectiveCamera(60, width / height, 0.05, 2000);
    const center = new THREE.Vector3(...SCENE_DATA.bounds.center);
    const extent = SCENE_DATA.bounds.extent || 100;

    viewCamera.position.set(center.x + extent * 0.45, center.y + extent * 0.35, center.z + extent * 0.45);
    viewCamera.lookAt(center);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(viewCamera, renderer.domElement);
    controls.target.copy(center);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    // Subtle ground grid.
    const grid = new THREE.GridHelper(180, 36, 0x333333, 0x181818);
    grid.position.y = 0;
    scene.add(grid);

    // Coordinate axes at LiDAR origin.
    const origin = new THREE.Vector3(0, 0, 0);
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), origin, 8, 0xff4444, 1.0, 0.5)); // lidar x
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), origin, 8, 0x44ff44, 1.0, 0.5)); // lidar y mapped to -web z
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), origin, 8, 0x4488ff, 1.0, 0.5)); // lidar z

    // Point cloud.
    const pts = SCENE_DATA.point_cloud.points_web;
    const cols = SCENE_DATA.point_cloud.colors;

    const positions = new Float32Array(pts.length * 3);
    const colors = new Float32Array(cols.length * 3);

    for (let i = 0; i < pts.length; i++) {{
      positions[3 * i + 0] = pts[i][0];
      positions[3 * i + 1] = pts[i][1];
      positions[3 * i + 2] = pts[i][2];

      colors[3 * i + 0] = cols[i][0];
      colors[3 * i + 1] = cols[i][1];
      colors[3 * i + 2] = cols[i][2];
    }}

    const pcGeom = new THREE.BufferGeometry();
    pcGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    pcGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const pcMat = new THREE.PointsMaterial({{
      size: 0.10,
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      sizeAttenuation: true
    }});

    const pointCloud = new THREE.Points(pcGeom, pcMat);
    scene.add(pointCloud);

    const cameraColors = [0xffcc00, 0x00e5ff, 0xff66cc, 0x66ff66, 0xff8844];

    function addLineSegment(a, b, color, linewidth = 1) {{
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(a[0], a[1], a[2]),
        new THREE.Vector3(b[0], b[1], b[2])
      ]);
      const mat = new THREE.LineBasicMaterial({{ color: color, linewidth: linewidth }});
      const line = new THREE.Line(geom, mat);
      scene.add(line);
      return line;
    }}

    // Camera centers, frustums, and camera local axes.
    SCENE_DATA.cameras.forEach((cam, idx) => {{
      const color = cameraColors[idx % cameraColors.length];

      const center = new THREE.Vector3(...cam.center_web);
      const sphereGeom = new THREE.SphereGeometry(0.45, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({{ color }});
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.copy(center);
      scene.add(sphere);

      cam.lines_web.forEach(seg => {{
        addLineSegment(seg[0], seg[1], color);
      }});

      // Camera local axes.
      addLineSegment(cam.axis_web.x[0], cam.axis_web.x[1], 0xff4444);
      addLineSegment(cam.axis_web.y[0], cam.axis_web.y[1], 0x44ff44);
      addLineSegment(cam.axis_web.z[0], cam.axis_web.z[1], 0x4488ff);
    }});

    // Light is not essential for basic materials, but useful for future meshes.
    scene.add(new THREE.AmbientLight(0xffffff, 0.8));

    window.addEventListener('resize', () => {{
      const w = container.clientWidth;
      const h = container.clientHeight;
      viewCamera.aspect = w / h;
      viewCamera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, viewCamera);
    }}

    animate();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--max-points", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--frustum-depth", type=float, default=30.0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())

    short_frame = manifest["target_frame"].split("_s110")[0]
    out_dir = args.out_root / f"frame_{short_frame}"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_data = build_scene_data(
        manifest=manifest,
        max_points=args.max_points,
        seed=args.seed,
        frustum_depth=args.frustum_depth,
    )

    scene_json_path = out_dir / "scene_data.json"
    index_path = out_dir / "index.html"

    scene_json_path.write_text(json.dumps(scene_data, indent=2))
    index_path.write_text(html_template(scene_data))

    print("===== Phase 1 static 3D scene built =====")
    print("Frame:", scene_data["target_frame"])
    print("Output dir:", out_dir)
    print("HTML:", index_path)
    print("Scene JSON:", scene_json_path)
    print("Point cloud path:", scene_data["point_cloud"]["path"])
    print("Inferred point dim:", scene_data["point_cloud"]["inferred_point_dim"])
    print("Points after filter:", scene_data["point_cloud"]["original_count_after_filter"])
    print("Points shown:", scene_data["point_cloud"]["shown_count"])
    print("Cameras:", len(scene_data["cameras"]))
    for cam in scene_data["cameras"]:
        print(" -", cam["name"], "center_lidar=", np.round(cam["center_lidar"], 3).tolist())


if __name__ == "__main__":
    main()
