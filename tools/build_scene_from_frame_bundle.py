#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from caliblab.schema.validate_bundle import validate_bundle


COLORS = [
    "#ff4d4d", "#4da6ff", "#66ff66", "#ffcc00", "#cc66ff",
    "#ff884d", "#00dddd", "#ff66cc", "#99ff33", "#ffaaee",
]


def scene_to_web(points_xyz: np.ndarray) -> np.ndarray:
    """
    Canonical scene frame -> Three.js web frame.

    web_x = scene_x
    web_y = scene_z
    web_z = -scene_y
    """
    p = np.asarray(points_xyz, dtype=np.float32)
    out = np.empty((p.shape[0], 3), dtype=np.float32)
    out[:, 0] = p[:, 0]
    out[:, 1] = p[:, 2]
    out[:, 2] = -p[:, 1]
    return out


def scene_point_to_web_list(p_xyz: Any) -> list[float]:
    p = np.asarray(p_xyz, dtype=np.float32).reshape(1, 3)
    w = scene_to_web(p)[0]
    return [round(float(x), 5) for x in w.tolist()]


def round_nested(x: Any, ndigits: int = 5) -> Any:
    arr = np.asarray(x)
    if arr.ndim == 0:
        return round(float(arr), ndigits)
    return np.round(arr.astype(float), ndigits).tolist()


def project_points(points_scene: np.ndarray, lidar2image: np.ndarray, width: int, height: int):
    points_scene = np.asarray(points_scene, dtype=np.float64)
    ones = np.ones((points_scene.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([points_scene[:, :3], ones], axis=1)

    uvw = (lidar2image @ pts_h.T).T
    z = uvw[:, 2]
    valid_depth = z > 1e-6

    u = np.full(points_scene.shape[0], np.nan, dtype=np.float64)
    v = np.full(points_scene.shape[0], np.nan, dtype=np.float64)

    u[valid_depth] = uvw[valid_depth, 0] / z[valid_depth]
    v[valid_depth] = uvw[valid_depth, 1] / z[valid_depth]

    in_image = (
        valid_depth
        & np.isfinite(u)
        & np.isfinite(v)
        & (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )

    return u, v, z, in_image


def make_lidar2image(K: np.ndarray, T_scene_to_camera: np.ndarray) -> np.ndarray:
    return K @ T_scene_to_camera[:3, :]


def make_camera_frustum(cam: dict[str, Any], depth: float) -> tuple[list[float], list[list[list[float]]]]:
    K = np.asarray(cam["K"], dtype=np.float64)
    T_camera_to_scene = np.asarray(cam["T_camera_to_scene"], dtype=np.float64)

    invK = np.linalg.inv(K)
    w = int(cam["image_width"])
    h = int(cam["image_height"])

    pixels = np.asarray(
        [
            [0, 0, 1],
            [w, 0, 1],
            [w, h, 1],
            [0, h, 1],
        ],
        dtype=np.float64,
    )

    rays_cam = (invK @ pixels.T).T
    rays_cam = rays_cam * depth

    corners_scene = []
    for r in rays_cam:
        p_cam_h = np.array([r[0], r[1], r[2], 1.0], dtype=np.float64)
        p_scene = T_camera_to_scene @ p_cam_h
        corners_scene.append(p_scene[:3])

    center_scene = T_camera_to_scene[:3, 3]

    center_web = scene_point_to_web_list(center_scene)
    corners_web = [scene_point_to_web_list(c) for c in corners_scene]

    lines = []
    for c in corners_web:
        lines.append([center_web, c])

    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        lines.append([corners_web[i], corners_web[j]])

    return center_web, lines


def pca_obb_from_corners(corners_xyz: np.ndarray):
    corners = np.asarray(corners_xyz, dtype=np.float64)
    center = corners.mean(axis=0)

    X = corners - center
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    axes = vt.T

    local = X @ axes
    half = np.max(np.abs(local), axis=0)

    # Stabilize sign to reduce random flips.
    for i in range(3):
        j = np.argmax(np.abs(axes[:, i]))
        if axes[j, i] < 0:
            axes[:, i] *= -1

    return center, axes, half


def corners_from_obb(center: np.ndarray, axes: np.ndarray, half: np.ndarray) -> np.ndarray:
    signs = np.asarray(
        [
            [-1, -1, -1],
            [ 1, -1, -1],
            [-1,  1, -1],
            [ 1,  1, -1],
            [-1, -1,  1],
            [ 1, -1,  1],
            [-1,  1,  1],
            [ 1,  1,  1],
        ],
        dtype=np.float64,
    )

    local = signs * half.reshape(1, 3)
    return center.reshape(1, 3) + local @ axes.T


def make_box_edges_web(corners_scene: np.ndarray) -> list[list[list[float]]]:
    corners_web = [scene_point_to_web_list(c) for c in corners_scene]
    pairs = [
        (0, 1), (1, 3), (3, 2), (2, 0),
        (4, 5), (5, 7), (7, 6), (6, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [[corners_web[i], corners_web[j]] for i, j in pairs]


def points_inside_obb(points_xyz: np.ndarray, center: np.ndarray, axes: np.ndarray, half: np.ndarray, margin: float = 0.15):
    local = (points_xyz[:, :3] - center.reshape(1, 3)) @ axes
    return np.all(np.abs(local) <= (half.reshape(1, 3) + margin), axis=1)


def sample_points(points: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx]


def build_scene_from_bundle(
    bundle_path: Path,
    out_dir: Path,
    max_background_points: int,
    max_object_points: int,
    frustum_depth: float,
    seed: int,
) -> Path:
    bundle = validate_bundle(bundle_path)
    bundle_dir = bundle_path.parent

    out_dir.mkdir(parents=True, exist_ok=True)

    points = np.load(bundle_dir / bundle["point_cloud"]["path"]).astype(np.float32)
    points_xyz = points[:, :3]

    finite = np.isfinite(points_xyz).all(axis=1)
    points_xyz = points_xyz[finite]

    bg = sample_points(points_xyz, max_background_points, seed=seed)
    bg_web = scene_to_web(bg)

    min_xyz = np.percentile(bg_web, 1, axis=0)
    max_xyz = np.percentile(bg_web, 99, axis=0)
    center_web = ((min_xyz + max_xyz) / 2.0).tolist()
    extent = float(np.max(max_xyz - min_xyz))

    cameras = []
    for sensor in bundle["sensors"]:
      if sensor["type"] != "camera":
        continue

      K = np.asarray(sensor["K"], dtype=np.float64)
      T_scene_to_camera = np.asarray(sensor["T_scene_to_camera"], dtype=np.float64)
      T_camera_to_scene = np.asarray(sensor["T_camera_to_scene"], dtype=np.float64)

      if sensor.get("P_scene_to_image") is not None:
          lidar2image = np.asarray(sensor["P_scene_to_image"], dtype=np.float64)
          projection_source = "P_scene_to_image"
      else:
          lidar2image = make_lidar2image(K, T_scene_to_camera)
          projection_source = "K @ T_scene_to_camera"

      center_w, lines_w = make_camera_frustum(sensor, frustum_depth)

      image_path = bundle_dir / sensor["image_path"]

      cameras.append(
          {
              "name": sensor["name"],
              "type": "camera",
              "group": sensor.get("group", "unknown"),
              "image_path": str(image_path.resolve()),
              "local_image_src": None,
              "image_width": int(sensor["image_width"]),
              "image_height": int(sensor["image_height"]),
              "camera_intrinsics": round_nested(K),
              "K": round_nested(K),
              "sensor2lidar": round_nested(T_camera_to_scene),
              "T_camera_to_scene": round_nested(T_camera_to_scene),
              "T_scene_to_camera": round_nested(T_scene_to_camera),
              "lidar2image": round_nested(lidar2image),
              "projection_source": projection_source,
              "center_web": center_w,
              "lines_web": lines_w,
              "timestamp": sensor.get("timestamp"),
          }
      )

    objects = []
    for idx, obj in enumerate(bundle["objects"]):
        box = obj["box3d"]
        color = COLORS[idx % len(COLORS)]

        center = np.asarray(box["center_xyz"], dtype=np.float64)

        if "corners_xyz" in box:
            # Important:
            # Preserve exact dataset/exported corners for visualization and image projection.
            # Do NOT reconstruct them with PCA, because that can subtly rotate/resize the
            # projected 2D bbox and break image alignment.
            corners = np.asarray(box["corners_xyz"], dtype=np.float64)

            # PCA is used only to estimate an OBB for point-in-box extraction.
            obb_center, axes, half = pca_obb_from_corners(corners)
        else:
            size = np.asarray(box.get("size_lwh", [1.0, 1.0, 1.0]), dtype=np.float64)
            axes = np.eye(3, dtype=np.float64)
            half = size / 2.0
            corners = corners_from_obb(center, axes, half)
            obb_center = center

        inside = points_inside_obb(points_xyz, obb_center, axes, half)
        obj_points = points_xyz[inside]
        raw_count = int(obj_points.shape[0])

        obj_points_sample = sample_points(
            obj_points,
            max_object_points,
            seed=seed + idx + 1,
        ) if raw_count > 0 else np.zeros((0, 3), dtype=np.float32)

        obj_points_web = scene_to_web(obj_points_sample) if raw_count > 0 else np.zeros((0, 3), dtype=np.float32)

        corners_web = scene_to_web(corners)

        projections = []
        for cam in cameras:
            lidar2image = np.asarray(cam["lidar2image"], dtype=np.float64)
            width = int(cam["image_width"])
            height = int(cam["image_height"])

            cu, cv, cdepth, cin = project_points(center.reshape(1, 3), lidar2image, width, height)
            bu, bv, bdepth, bin_img = project_points(corners, lidar2image, width, height)

            if raw_count > 0:
                pu, pv, pdepth, pin = project_points(obj_points_sample, lidar2image, width, height)
                obj_points_in_image = int(pin.sum())
            else:
                obj_points_in_image = 0

            box_pixels = []
            for j in np.flatnonzero(bin_img):
                box_pixels.append([round(float(bu[j]), 2), round(float(bv[j]), 2)])

            if len(box_pixels) > 0:
                bp = np.asarray(box_pixels, dtype=np.float64)
                box_bbox_2d = [
                    round(float(bp[:, 0].min()), 2),
                    round(float(bp[:, 1].min()), 2),
                    round(float(bp[:, 0].max()), 2),
                    round(float(bp[:, 1].max()), 2),
                ]
            else:
                box_bbox_2d = None

            projections.append(
                {
                    "camera": cam["name"],
                    "center_in_image": bool(cin[0]),
                    "center_pixel": [
                        None if not np.isfinite(cu[0]) else round(float(cu[0]), 2),
                        None if not np.isfinite(cv[0]) else round(float(cv[0]), 2),
                    ],
                    "center_depth": round(float(cdepth[0]), 4),
                    "box_corners_in_image": int(bin_img.sum()),
                    "box_bbox_2d": box_bbox_2d,
                    "object_points_in_image": obj_points_in_image,
                }
            )

        size_lwh = box.get("size_lwh")
        if not size_lwh:
            size_lwh = [float(2.0 * h) for h in half.tolist()]

        objects.append(
            {
                "object_id": obj["object_id"],
                "class_name": obj.get("class_name", "UNKNOWN"),
                "source": obj.get("source", "gt"),
                "color": color,
                "center_lidar": round_nested(center),
                "center_web": scene_point_to_web_list(center),
                "size_lwh": round_nested(size_lwh),
                "box_corners_lidar": round_nested(corners),
                "box_corners_web": round_nested(corners_web),
                "box_edges_web": make_box_edges_web(corners),
                "points_lidar": round_nested(obj_points_sample),
                "points_scene": round_nested(obj_points_sample),
                "points_web": round_nested(obj_points_web),
                "raw_points_inside": raw_count,
                "shown_points": int(obj_points_sample.shape[0]),
                "projections": projections,
            }
        )

    scene = {
        "schema_version": "generic_scene_v0.1",
        "source": "CalibLab canonical frame bundle",
        "source_bundle": str(bundle_path),
        "dataset": bundle["dataset"],
        "split": bundle["sequence_id"],
        "target_frame": bundle["frame_id"],
        "scene_frame": bundle["scene_frame"],
        "bounds": {
            "center": [round(float(x), 5) for x in center_web],
            "extent": round(float(extent), 5),
        },
        "point_cloud": {
            "background_points_web": round_nested(bg_web),
            "num_points_loaded": int(points_xyz.shape[0]),
            "num_background_points": int(bg_web.shape[0]),
        },
        "cameras": cameras,
        "objects": objects,
        "metadata": {
            "builder": "tools/build_scene_from_frame_bundle.py",
            "note": "Dataset-agnostic scene_data.json built from CalibLab canonical frame bundle.",
        },
    }

    out_path = out_dir / "scene_data.json"
    out_path.write_text(json.dumps(scene, indent=2))

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-background-points", type=int, default=7000)
    parser.add_argument("--max-object-points", type=int, default=700)
    parser.add_argument("--frustum-depth", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out_path = build_scene_from_bundle(
        bundle_path=args.bundle,
        out_dir=args.out_dir,
        max_background_points=args.max_background_points,
        max_object_points=args.max_object_points,
        frustum_depth=args.frustum_depth,
        seed=args.seed,
    )

    scene = json.loads(out_path.read_text())

    print("===== Built generic scene_data.json from canonical bundle =====")
    print("Bundle:", args.bundle)
    print("Output:", out_path)
    print("Cameras:", len(scene["cameras"]))
    print("Objects:", len(scene["objects"]))
    print("Background points:", scene["point_cloud"]["num_background_points"])


if __name__ == "__main__":
    main()
