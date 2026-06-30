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
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs/phase1b_object_centric_scene"


CLASS_COLORS = {
    "CAR": "#4cc9f0",
    "TRUCK": "#f77f00",
    "TRAILER": "#fcbf49",
    "VAN": "#90be6d",
    "BUS": "#43aa8b",
    "PEDESTRIAN": "#ff4d6d",
    "BICYCLE": "#c77dff",
    "MOTORCYCLE": "#ff99c8",
    "UNKNOWN": "#ffffff",
}


def lidar_to_web(points_xyz: np.ndarray) -> np.ndarray:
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

        score = float(finite_ratio)
        score += float(np.clip(xy_extent.mean() / 50.0, 0.0, 2.0))
        score -= float(max(q99[2] - 30.0, 0.0) / 30.0)
        score -= float(max(q99[:2].max() - 300.0, 0.0) / 300.0)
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


def load_point_cloud_bin(path: Path) -> Tuple[np.ndarray, int]:
    raw = np.fromfile(path, dtype=np.float32)
    dim = infer_point_dim(raw)
    pts = raw.reshape(-1, dim)

    xyz = pts[:, :3]
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]

    keep = (
        (np.abs(xyz[:, 0]) < 250)
        & (np.abs(xyz[:, 1]) < 250)
        & (xyz[:, 2] > -20)
        & (xyz[:, 2] < 50)
    )
    xyz = xyz[keep]

    return xyz.astype(np.float32), dim


def normalize_class_name(x: Any) -> str:
    if x is None:
        return "UNKNOWN"
    s = str(x).strip().upper()
    aliases = {
        "CAR": "CAR",
        "TRAILER": "TRAILER",
        "TRUCK": "TRUCK",
        "VAN": "VAN",
        "PEDESTRIAN": "PEDESTRIAN",
        "BUS": "BUS",
        "BICYCLE": "BICYCLE",
        "MOTORCYCLE": "MOTORCYCLE",
    }
    return aliases.get(s, s if s else "UNKNOWN")



def infer_object_class(obj: Dict[str, Any]) -> str:
    """
    TUMTraf/OpenLABEL can store class/type in different places depending on
    whether we are looking at top-level object metadata or frame-level data.
    Try the common locations first, then inspect text attributes.
    """
    od = obj.get("object_data", {}) if isinstance(obj.get("object_data", {}), dict) else {}

    direct_candidates = [
        obj.get("type"),
        obj.get("name"),
        obj.get("object_type"),
        obj.get("class"),
        obj.get("category"),
        od.get("type"),
        od.get("name"),
        od.get("object_type"),
        od.get("class"),
        od.get("category"),
    ]

    for c in direct_candidates:
        cls = normalize_class_name(c)
        if cls != "UNKNOWN":
            return cls

    # OpenLABEL often stores metadata in object_data.*.attributes.text
    def scan_attributes(container):
        if not isinstance(container, dict):
            return None

        attrs = container.get("attributes", {})
        if isinstance(attrs, dict):
            text_attrs = attrs.get("text", [])
            if isinstance(text_attrs, list):
                for item in text_attrs:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name", "")).lower()
                    val = item.get("val")
                    if name in ["type", "class", "category", "object_type"]:
                        return val

        return None

    # Scan object_data itself.
    attr_val = scan_attributes(od)
    if attr_val is not None:
        cls = normalize_class_name(attr_val)
        if cls != "UNKNOWN":
            return cls

    # Scan nested object_data entries such as cuboid.
    for v in od.values():
        if isinstance(v, dict):
            attr_val = scan_attributes(v)
            if attr_val is not None:
                cls = normalize_class_name(attr_val)
                if cls != "UNKNOWN":
                    return cls
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    attr_val = scan_attributes(item)
                    if attr_val is not None:
                        cls = normalize_class_name(attr_val)
                        if cls != "UNKNOWN":
                            return cls

    return "UNKNOWN"


def extract_cuboid_val(obj: Dict[str, Any]) -> Any:
    od = obj.get("object_data", obj)

    for key in ["cuboid", "cuboids"]:
        if key not in od:
            continue

        item = od[key]

        if isinstance(item, dict):
            if "val" in item:
                return item["val"]
            if "values" in item:
                return item["values"]

        if isinstance(item, list) and item:
            first = item[0]
            if isinstance(first, dict):
                if "val" in first:
                    return first["val"]
                if "values" in first:
                    return first["values"]
            if isinstance(first, (int, float)):
                return item

    return None


def iter_openlabel_objects(label_data: Dict[str, Any]):
    openlabel = label_data.get("openlabel", label_data)
    top_objects = openlabel.get("objects", {}) or {}

    # Top-level OpenLABEL objects.
    for obj_id, obj in top_objects.items():
        yield str(obj_id), obj

    # Frame-level objects, merged with top-level metadata if available.
    frames = openlabel.get("frames", {}) or {}
    for frame_id, frame in frames.items():
        frame_objects = frame.get("objects", {}) or {}
        for obj_id, frame_obj in frame_objects.items():
            base = top_objects.get(obj_id, {}) or {}
            merged = dict(base)
            merged.update(frame_obj)
            if "object_data" not in merged and "object_data" in base:
                merged["object_data"] = base["object_data"]
            yield str(obj_id), merged


def yaw_from_quat(q: List[float], mode: str) -> float:
    q = [float(v) for v in q]
    if mode == "xyzw":
        qx, qy, qz, qw = q
    elif mode == "wxyz":
        qw, qx, qy, qz = q
    else:
        raise ValueError(mode)

    # z-yaw from quaternion.
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def parse_boxes_from_label(label_path: Path, quat_mode: str) -> List[Dict[str, Any]]:
    data = json.loads(label_path.read_text())
    boxes = []
    seen = set()

    for obj_id, obj in iter_openlabel_objects(data):
        val = extract_cuboid_val(obj)
        if val is None:
            continue

        if isinstance(val, dict):
            # Rare defensive case.
            val = val.get("val") or val.get("values")

        if not isinstance(val, list) or len(val) < 10:
            continue

        vals = [float(v) for v in val[:10]]
        cx, cy, cz = vals[0:3]
        quat = vals[3:7]
        dx, dy, dz = vals[7:10]

        if not all(np.isfinite([cx, cy, cz, dx, dy, dz])):
            continue
        if dx <= 0 or dy <= 0 or dz <= 0:
            continue
        if dx > 60 or dy > 60 or dz > 20:
            continue

        yaw = yaw_from_quat(quat, quat_mode)

        cls = infer_object_class(obj)

        key = (obj_id, round(cx, 3), round(cy, 3), round(cz, 3), cls)
        if key in seen:
            continue
        seen.add(key)

        boxes.append(
            {
                "id": obj_id,
                "class_name": cls,
                "center": [cx, cy, cz],
                "size": [dx, dy, dz],
                "yaw": yaw,
                "quat_mode": quat_mode,
                "quat_raw": quat,
            }
        )

    return boxes


def points_in_box_mask(points: np.ndarray, box: Dict[str, Any], margin: float = 0.15) -> np.ndarray:
    c = np.asarray(box["center"], dtype=np.float32)
    dx, dy, dz = [float(v) for v in box["size"]]
    yaw = float(box["yaw"])

    rel = points[:, :3] - c.reshape(1, 3)

    co = math.cos(-yaw)
    si = math.sin(-yaw)

    local_x = co * rel[:, 0] - si * rel[:, 1]
    local_y = si * rel[:, 0] + co * rel[:, 1]
    local_z = rel[:, 2]

    mask = (
        (np.abs(local_x) <= dx / 2.0 + margin)
        & (np.abs(local_y) <= dy / 2.0 + margin)
        & (np.abs(local_z) <= dz / 2.0 + margin)
    )
    return mask


def box_corners_lidar(box: Dict[str, Any]) -> np.ndarray:
    cx, cy, cz = [float(v) for v in box["center"]]
    dx, dy, dz = [float(v) for v in box["size"]]
    yaw = float(box["yaw"])

    xs = [-dx / 2, dx / 2]
    ys = [-dy / 2, dy / 2]
    zs = [-dz / 2, dz / 2]

    local = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float32)

    co = math.cos(yaw)
    si = math.sin(yaw)

    rot = np.array(
        [
            [co, -si, 0.0],
            [si, co, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    return local @ rot.T + np.array([cx, cy, cz], dtype=np.float32)


def box_edges_from_corners(corners_web: np.ndarray) -> List[List[List[float]]]:
    # Corner index order from xs, ys, zs nested list:
    # 0(-x,-y,-z),1(-x,-y,+z),2(-x,+y,-z),3(-x,+y,+z),
    # 4(+x,-y,-z),5(+x,-y,+z),6(+x,+y,-z),7(+x,+y,+z)
    edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [[corners_web[a].tolist(), corners_web[b].tolist()] for a, b in edges]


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


def read_image_size(path: Path) -> Tuple[int, int]:
    if Image is None:
        return 1920, 1200
    with Image.open(path) as img:
        return img.size


def camera_frustum_from_calib(cam_name: str, cam: Dict[str, Any], frustum_depth: float) -> Dict[str, Any]:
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
    corners_cam = rays_cam * frustum_depth
    corners_lidar = transform_points(T_sensor_to_lidar, corners_cam)

    lines_lidar = []
    for c in corners_lidar:
        lines_lidar.append([center_lidar.tolist(), c.tolist()])
    for i in range(4):
        lines_lidar.append([corners_lidar[i].tolist(), corners_lidar[(i + 1) % 4].tolist()])

    return {
        "name": cam_name,
        "group": cam["group"],
        "image_path": cam["resolved_image_path"],
        "image_width": width,
        "image_height": height,
        "center_lidar": center_lidar.tolist(),
        "center_web": point_lidar_to_web(center_lidar),
        "lines_web": [
            [point_lidar_to_web(np.asarray(a)), point_lidar_to_web(np.asarray(b))]
            for a, b in lines_lidar
        ],
        "camera_intrinsics": cam["camera_intrinsics"],
        "sensor2lidar": cam["sensor2lidar"],
        "lidar2image": cam["lidar2image"],
    }


def project_points_lidar_to_image(points_lidar: np.ndarray, lidar2image: Any, width: int, height: int):
    P = np.asarray(lidar2image, dtype=np.float64)
    pts = np.asarray(points_lidar, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)

    hom = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1))], axis=1)
    proj = (P @ hom.T).T
    depth = proj[:, 2]
    valid_depth = depth > 1e-6

    u = np.full((pts.shape[0],), np.nan, dtype=np.float64)
    v = np.full((pts.shape[0],), np.nan, dtype=np.float64)
    u[valid_depth] = proj[valid_depth, 0] / depth[valid_depth]
    v[valid_depth] = proj[valid_depth, 1] / depth[valid_depth]

    in_image = valid_depth & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    return u, v, depth, in_image


def choose_quat_mode(label_path: Path, points: np.ndarray) -> Tuple[str, List[Dict[str, Any]]]:
    candidates = []
    for mode in ["xyzw", "wxyz"]:
        boxes = parse_boxes_from_label(label_path, mode)
        total_inside = 0
        nonempty = 0
        for box in boxes:
            mask = points_in_box_mask(points, box, margin=0.25)
            n = int(mask.sum())
            total_inside += n
            if n > 5:
                nonempty += 1
        candidates.append((mode, total_inside, nonempty, boxes))

    candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return candidates[0][0], candidates[0][3]


def build_scene_data(
    manifest: Dict[str, Any],
    max_background_points: int,
    max_object_points: int,
    min_object_points: int,
    seed: int,
    frustum_depth: float,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    lidar_path = Path(manifest["paths"]["registered_lidar_resolved"])
    label_path = Path(manifest["paths"]["label_resolved"])

    points, point_dim = load_point_cloud_bin(lidar_path)

    quat_mode, boxes = choose_quat_mode(label_path, points)

    cameras = [
        camera_frustum_from_calib(cam_name, cam, frustum_depth=frustum_depth)
        for cam_name, cam in manifest["cameras"].items()
    ]

    object_union_mask = np.zeros((points.shape[0],), dtype=bool)
    objects = []

    for box_idx, box in enumerate(boxes):
        mask = points_in_box_mask(points, box, margin=0.20)
        inside_idx = np.flatnonzero(mask)
        raw_count = int(inside_idx.shape[0])

        if raw_count < min_object_points:
            continue

        object_union_mask |= mask

        if raw_count > max_object_points:
            inside_idx = rng.choice(inside_idx, size=max_object_points, replace=False)

        obj_points_lidar = points[inside_idx]
        obj_points_web = lidar_to_web(obj_points_lidar)

        corners_lidar = box_corners_lidar(box)
        corners_web = lidar_to_web(corners_lidar)
        edges_web = box_edges_from_corners(corners_web)

        center_lidar = np.asarray(box["center"], dtype=np.float32)
        center_web = point_lidar_to_web(center_lidar)

        class_name = box["class_name"]
        color = CLASS_COLORS.get(class_name, CLASS_COLORS["UNKNOWN"])

        projections = []
        for cam in cameras:
            cam_width = int(cam["image_width"])
            cam_height = int(cam["image_height"])

            cu, cv, cdepth, center_in = project_points_lidar_to_image(
                center_lidar.reshape(1, 3),
                cam["lidar2image"],
                cam_width,
                cam_height,
            )

            if obj_points_lidar.shape[0] > 0:
                _, _, _, pts_in = project_points_lidar_to_image(
                    obj_points_lidar,
                    cam["lidar2image"],
                    cam_width,
                    cam_height,
                )
                pts_in_count = int(pts_in.sum())
            else:
                pts_in_count = 0

            projections.append(
                {
                    "camera": cam["name"],
                    "center_u": None if not np.isfinite(cu[0]) else float(cu[0]),
                    "center_v": None if not np.isfinite(cv[0]) else float(cv[0]),
                    "depth": None if not np.isfinite(cdepth[0]) else float(cdepth[0]),
                    "center_in_image": bool(center_in[0]),
                    "object_points_in_image": pts_in_count,
                }
            )

        objects.append(
            {
                "object_id": f"obj_{len(objects):03d}",
                "source_label_id": box["id"],
                "class_name": class_name,
                "color": color,
                "center_lidar": [float(v) for v in center_lidar.tolist()],
                "center_web": center_web,
                "size_lwh": [float(v) for v in box["size"]],
                "yaw_rad": float(box["yaw"]),
                "yaw_deg": float(math.degrees(box["yaw"])),
                "raw_points_inside": raw_count,
                "shown_points": int(obj_points_lidar.shape[0]),
                "points_lidar": np.round(obj_points_lidar, 4).tolist(),
                "points_web": np.round(obj_points_web, 4).tolist(),
                "box_corners_lidar": np.round(corners_lidar, 4).tolist(),
                "box_corners_web": np.round(corners_web, 4).tolist(),
                "box_edges_web": edges_web,
                "projections": projections,
            }
        )

    # Background points: exclude object points when possible.
    bg_idx = np.flatnonzero(~object_union_mask)
    if bg_idx.shape[0] == 0:
        bg_idx = np.arange(points.shape[0])

    if bg_idx.shape[0] > max_background_points:
        bg_idx = rng.choice(bg_idx, size=max_background_points, replace=False)

    bg_lidar = points[bg_idx]
    bg_web = lidar_to_web(bg_lidar)

    all_web = bg_web
    if objects:
        obj_centers = np.asarray([o["center_web"] for o in objects], dtype=np.float32)
        all_web = np.concatenate([bg_web, obj_centers], axis=0)

    mins = all_web.min(axis=0)
    maxs = all_web.max(axis=0)
    center = (mins + maxs) / 2.0
    extent = float(np.linalg.norm(maxs - mins))

    return {
        "title": "TUMTraf-V2X BEV Calibration Lab - Phase 1B Object-Centric Scene",
        "target_frame": manifest["target_frame"],
        "train_index": manifest["train_index"],
        "point_cloud": {
            "path": str(lidar_path),
            "label_path": str(label_path),
            "inferred_point_dim": int(point_dim),
            "total_points_after_filter": int(points.shape[0]),
            "background_points_shown": int(bg_web.shape[0]),
            "background_points_web": np.round(bg_web, 4).tolist(),
        },
        "labels": {
            "quat_mode_selected": quat_mode,
            "boxes_parsed": int(len(boxes)),
            "objects_kept": int(len(objects)),
            "min_object_points": int(min_object_points),
        },
        "objects": objects,
        "cameras": cameras,
        "bounds": {
            "min": mins.tolist(),
            "max": maxs.tolist(),
            "center": center.tolist(),
            "extent": extent,
        },
        "coordinate_mapping": {
            "lidar_to_web": "web_x=lidar_x, web_y=lidar_z, web_z=-lidar_y",
        },
    }


def html_template(scene_data: Dict[str, Any]) -> str:
    scene_json = json.dumps(scene_data)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TUMTraf-V2X BEV Calibration Lab - Object-Centric Scene</title>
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
      width: 72vw;
      height: 100vh;
      background: #000;
    }}
    #panel {{
      position: absolute;
      right: 0;
      top: 0;
      width: 28vw;
      height: 100vh;
      overflow: auto;
      box-sizing: border-box;
      padding: 16px;
      background: #101216;
      border-left: 1px solid #2c2f36;
      color: #e8e8e8;
    }}
    h1 {{ font-size: 18px; margin: 0 0 8px 0; }}
    h2 {{ font-size: 15px; margin: 18px 0 8px 0; }}
    button {{
      background: #1d2633;
      border: 1px solid #3a4758;
      color: #e8e8e8;
      border-radius: 6px;
      padding: 6px 8px;
      margin: 4px 4px 4px 0;
      cursor: pointer;
    }}
    button:hover {{ background: #2b384a; }}
    .small {{
      font-size: 12px;
      color: #b9bec8;
      line-height: 1.35;
      word-break: break-word;
    }}
    .object-card {{
      border: 1px solid #30343c;
      border-radius: 8px;
      padding: 10px;
      margin: 10px 0;
      background: #171a20;
      cursor: pointer;
    }}
    .object-card:hover {{ border-color: #7aa2ff; }}
    .badge {{
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 11px;
      margin-bottom: 5px;
      color: #000;
      font-weight: bold;
    }}
    code {{ color: #cfe6ff; }}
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
    Click object box/center to inspect object projection.
  </div>

  <div id="panel">
    <h1>TUMTraf-V2X Calibration Lab</h1>
    <div class="small">
      <b>Phase 1B:</b> object-centric 3D scene<br/>
      <b>Frame:</b><br/><code id="frame-id"></code>
    </div>

    <h2>Toggles</h2>
    <button id="toggle-bg">Toggle background</button>
    <button id="toggle-frustums">Toggle frustums</button>
    <button id="toggle-boxes">Toggle boxes</button>

    <h2>Scene Summary</h2>
    <div class="small" id="scene-summary"></div>

    <h2>Selected Object</h2>
    <div class="small" id="selected-info">
      Click an object box, object center, or object card.
    </div>

    <h2>Objects</h2>
    <div id="object-list"></div>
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
    document.getElementById("scene-summary").innerHTML = `
      Total LiDAR points after filter: <b>${{SCENE_DATA.point_cloud.total_points_after_filter}}</b><br/>
      Background points shown: <b>${{SCENE_DATA.point_cloud.background_points_shown}}</b><br/>
      Parsed GT boxes: <b>${{SCENE_DATA.labels.boxes_parsed}}</b><br/>
      Objects kept: <b>${{SCENE_DATA.labels.objects_kept}}</b><br/>
      Quaternion mode: <b>${{SCENE_DATA.labels.quat_mode_selected}}</b><br/>
      LiDAR file:<br/><code>${{SCENE_DATA.point_cloud.path}}</code>
    `;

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

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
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

    const grid = new THREE.GridHelper(180, 36, 0x333333, 0x181818);
    grid.position.y = 0;
    scene.add(grid);

    const origin = new THREE.Vector3(0, 0, 0);
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), origin, 8, 0xff4444, 1.0, 0.5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), origin, 8, 0x44ff44, 1.0, 0.5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), origin, 8, 0x4488ff, 1.0, 0.5));

    function hexToThreeColor(hex) {{
      return new THREE.Color(hex);
    }}

    function makePoints(points, colorHex, size, opacity) {{
      const positions = new Float32Array(points.length * 3);
      for (let i = 0; i < points.length; i++) {{
        positions[3 * i + 0] = points[i][0];
        positions[3 * i + 1] = points[i][1];
        positions[3 * i + 2] = points[i][2];
      }}

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));

      const mat = new THREE.PointsMaterial({{
        size,
        color: hexToThreeColor(colorHex),
        transparent: true,
        opacity,
        sizeAttenuation: true,
        depthWrite: false
      }});

      return new THREE.Points(geom, mat);
    }}

    const backgroundPoints = makePoints(
      SCENE_DATA.point_cloud.background_points_web,
      "#7aa2c2",
      0.08,
      0.23
    );
    scene.add(backgroundPoints);

    function addLineSegment(a, b, colorHex, opacity = 1.0) {{
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(a[0], a[1], a[2]),
        new THREE.Vector3(b[0], b[1], b[2])
      ]);
      const mat = new THREE.LineBasicMaterial({{
        color: hexToThreeColor(colorHex),
        transparent: true,
        opacity
      }});
      const line = new THREE.Line(geom, mat);
      scene.add(line);
      return line;
    }}

    const frustumGroup = new THREE.Group();
    scene.add(frustumGroup);

    const cameraColors = ["#ffcc00", "#00e5ff", "#ff66cc", "#66ff66"];
    SCENE_DATA.cameras.forEach((cam, idx) => {{
      const color = cameraColors[idx % cameraColors.length];
      const sphereGeom = new THREE.SphereGeometry(0.35, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({{ color: hexToThreeColor(color) }});
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(cam.center_web[0], cam.center_web[1], cam.center_web[2]);
      frustumGroup.add(sphere);

      cam.lines_web.forEach(seg => {{
        const geom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(seg[0][0], seg[0][1], seg[0][2]),
          new THREE.Vector3(seg[1][0], seg[1][1], seg[1][2])
        ]);
        const mat = new THREE.LineBasicMaterial({{ color: hexToThreeColor(color), transparent: true, opacity: 0.9 }});
        frustumGroup.add(new THREE.Line(geom, mat));
      }});
    }});

    function makeBoxMesh(obj) {{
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

      const mat = new THREE.MeshBasicMaterial({{
        color: hexToThreeColor(obj.color),
        transparent: true,
        opacity: 0.06,
        side: THREE.DoubleSide,
        depthWrite: false
      }});

      const mesh = new THREE.Mesh(geom, mat);
      mesh.userData.objectId = obj.object_id;
      clickable.push(mesh);
      scene.add(mesh);
      return mesh;
    }}

    SCENE_DATA.objects.forEach(obj => {{
      const group = {{
        object: obj,
        pointCloud: null,
        lines: [],
        centerSphere: null,
        mesh: null
      }};

      const pts = makePoints(obj.points_web, obj.color, 0.18, 0.90);
      scene.add(pts);
      group.pointCloud = pts;

      obj.box_edges_web.forEach(edge => {{
        group.lines.push(addLineSegment(edge[0], edge[1], obj.color, 0.95));
      }});

      const sphereGeom = new THREE.SphereGeometry(0.42, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({{ color: hexToThreeColor(obj.color) }});
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(obj.center_web[0], obj.center_web[1], obj.center_web[2]);
      sphere.userData.objectId = obj.object_id;
      clickable.push(sphere);
      scene.add(sphere);
      group.centerSphere = sphere;

      group.mesh = makeBoxMesh(obj);

      objectGroups.set(obj.object_id, group);
    }});

    const objectList = document.getElementById("object-list");
    SCENE_DATA.objects.forEach((obj, idx) => {{
      const div = document.createElement("div");
      div.className = "object-card";
      div.dataset.objectId = obj.object_id;
      div.innerHTML = `
        <span class="badge" style="background:${{obj.color}}">${{obj.class_name}}</span><br/>
        <b>${{idx + 1}}. ${{obj.object_id}}</b><br/>
        <div class="small">
          Center: <code>[${{obj.center_lidar.map(v => v.toFixed(2)).join(", ")}}]</code><br/>
          Size: <code>[${{obj.size_lwh.map(v => v.toFixed(2)).join(", ")}}]</code><br/>
          Points: ${{obj.raw_points_inside}} raw / ${{obj.shown_points}} shown
        </div>
      `;
      div.addEventListener("click", () => selectObject(obj.object_id));
      objectList.appendChild(div);
    }});

    function selectObject(objectId) {{
      selectedObjectId = objectId;

      objectGroups.forEach((group, id) => {{
        const selected = id === objectId;

        group.pointCloud.material.opacity = selected ? 1.0 : 0.22;
        group.pointCloud.material.size = selected ? 0.28 : 0.12;

        group.lines.forEach(line => {{
          line.material.opacity = selected ? 1.0 : 0.22;
        }});

        group.centerSphere.scale.setScalar(selected ? 1.8 : 1.0);
        group.mesh.material.opacity = selected ? 0.18 : 0.03;
      }});

      const group = objectGroups.get(objectId);
      if (!group) return;

      const obj = group.object;
      const visible = obj.projections.filter(p => p.center_in_image || p.object_points_in_image > 0);

      const projectionHtml = obj.projections.map(p => {{
        const status = p.center_in_image ? "CENTER IN IMAGE" : (p.object_points_in_image > 0 ? "POINTS IN IMAGE" : "not visible");
        const uv = p.center_u === null ? "n/a" : `(${{p.center_u.toFixed(1)}}, ${{p.center_v.toFixed(1)}})`;
        const depth = p.depth === null ? "n/a" : p.depth.toFixed(2);
        return `
          <div style="margin:8px 0; padding:8px; border:1px solid #2e3440; border-radius:6px;">
            <b>${{p.camera}}</b><br/>
            status: <b>${{status}}</b><br/>
            center pixel: <code>${{uv}}</code><br/>
            depth: <code>${{depth}}</code><br/>
            object points in image: <b>${{p.object_points_in_image}}</b>
          </div>
        `;
      }}).join("");

      document.getElementById("selected-info").innerHTML = `
        <span class="badge" style="background:${{obj.color}}">${{obj.class_name}}</span><br/>
        <b>${{obj.object_id}}</b><br/><br/>

        <b>3D box in LiDAR coordinates</b><br/>
        center: <code>[${{obj.center_lidar.map(v => v.toFixed(3)).join(", ")}}]</code><br/>
        size L/W/H: <code>[${{obj.size_lwh.map(v => v.toFixed(3)).join(", ")}}]</code><br/>
        yaw: <code>${{obj.yaw_deg.toFixed(2)}}°</code><br/>
        points inside: <b>${{obj.raw_points_inside}}</b><br/><br/>

        <b>Camera visibility</b><br/>
        Visible/partially visible cameras: <b>${{visible.length}}</b>
        ${{projectionHtml}}

        <b>Next story</b><br/>
        <code>p_lidar = [x, y, z, 1]</code><br/>
        <code>pixel = lidar2image @ p_lidar</code><br/>
        Phase 2 will animate this selected object/point into a camera pixel.
      `;

      controls.target.set(obj.center_web[0], obj.center_web[1], obj.center_web[2]);
    }}

    renderer.domElement.addEventListener('click', (event) => {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, viewCamera);
      const hits = raycaster.intersectObjects(clickable, false);
      if (hits.length > 0) {{
        const objectId = hits[0].object.userData.objectId;
        if (objectId) selectObject(objectId);
      }}
    }});

    document.getElementById("toggle-bg").addEventListener("click", () => {{
      backgroundPoints.visible = !backgroundPoints.visible;
    }});

    document.getElementById("toggle-frustums").addEventListener("click", () => {{
      frustumGroup.visible = !frustumGroup.visible;
    }});

    document.getElementById("toggle-boxes").addEventListener("click", () => {{
      objectGroups.forEach(group => {{
        group.lines.forEach(line => line.visible = !line.visible);
        group.mesh.visible = !group.mesh.visible;
      }});
    }});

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

    if (SCENE_DATA.objects.length > 0) {{
      selectObject(SCENE_DATA.objects[0].object_id);
    }}
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--max-background-points", type=int, default=12000)
    parser.add_argument("--max-object-points", type=int, default=900)
    parser.add_argument("--min-object-points", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--frustum-depth", type=float, default=10.0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    short_frame = manifest["target_frame"].split("_s110")[0]
    out_dir = args.out_root / f"frame_{short_frame}"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_data = build_scene_data(
        manifest=manifest,
        max_background_points=args.max_background_points,
        max_object_points=args.max_object_points,
        min_object_points=args.min_object_points,
        seed=args.seed,
        frustum_depth=args.frustum_depth,
    )

    scene_json_path = out_dir / "scene_data.json"
    index_path = out_dir / "index.html"

    scene_json_path.write_text(json.dumps(scene_data, indent=2))
    index_path.write_text(html_template(scene_data))

    print("===== Phase 1B object-centric 3D scene built =====")
    print("Frame:", scene_data["target_frame"])
    print("Output dir:", out_dir)
    print("HTML:", index_path)
    print("Scene JSON:", scene_json_path)
    print("Point cloud path:", scene_data["point_cloud"]["path"])
    print("Label path:", scene_data["point_cloud"]["label_path"])
    print("Inferred point dim:", scene_data["point_cloud"]["inferred_point_dim"])
    print("Total points after filter:", scene_data["point_cloud"]["total_points_after_filter"])
    print("Background points shown:", scene_data["point_cloud"]["background_points_shown"])
    print("Quaternion mode selected:", scene_data["labels"]["quat_mode_selected"])
    print("GT boxes parsed:", scene_data["labels"]["boxes_parsed"])
    print("Objects kept:", scene_data["labels"]["objects_kept"])
    print("Cameras:", len(scene_data["cameras"]))

    print("\nObjects:")
    for obj in scene_data["objects"][:80]:
        visible = [
            p["camera"]
            for p in obj["projections"]
            if p["center_in_image"] or p["object_points_in_image"] > 0
        ]
        print(
            f" - {obj['object_id']} {obj['class_name']:12s} "
            f"points={obj['raw_points_inside']:4d} "
            f"center={np.round(obj['center_lidar'], 2).tolist()} "
            f"visible_cameras={visible}"
        )


if __name__ == "__main__":
    main()
