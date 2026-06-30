#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = PROJECT_ROOT / "outputs/phase3_camera_pixel_ray_story/frame_1688626046_047552884/scene_data.json"
DEFAULT_OUT = PROJECT_ROOT / "data/canonical/tumtraf_v2x/frame_1688626046_047552884"


def web_to_scene_xyz(points_web: np.ndarray) -> np.ndarray:
    """
    Current viewer convention:
      web_x = scene_x
      web_y = scene_z
      web_z = -scene_y

    Therefore:
      scene_x = web_x
      scene_y = -web_z
      scene_z = web_y
    """
    points_web = np.asarray(points_web, dtype=np.float32)
    out = np.empty_like(points_web[:, :3], dtype=np.float32)
    out[:, 0] = points_web[:, 0]
    out[:, 1] = -points_web[:, 2]
    out[:, 2] = points_web[:, 1]
    return out


def to_4x4(mat: Any) -> list[list[float]]:
    arr = np.asarray(mat, dtype=float)

    if arr.shape == (4, 4):
        out = arr
    elif arr.shape == (3, 4):
        out = np.eye(4, dtype=float)
        out[:3, :] = arr
    else:
        raise ValueError(f"Expected 3x4 or 4x4 matrix, got {arr.shape}")

    return np.round(out, 8).tolist()


def invert_4x4(mat: Any) -> list[list[float]]:
    arr = np.asarray(to_4x4(mat), dtype=float)
    return np.round(np.linalg.inv(arr), 8).tolist()


def collect_points(scene: dict[str, Any]) -> np.ndarray:
    chunks = []

    bg = scene.get("point_cloud", {}).get("background_points_web", [])
    if bg:
        chunks.append(web_to_scene_xyz(np.asarray(bg, dtype=np.float32)))

    for obj in scene.get("objects", []):
        pts = obj.get("points_web", [])
        if pts:
            chunks.append(web_to_scene_xyz(np.asarray(pts, dtype=np.float32)))

    if not chunks:
        raise RuntimeError("No points found in scene_data.json")

    points = np.concatenate(chunks, axis=0)

    # Add dummy intensity column for now.
    intensity = np.ones((points.shape[0], 1), dtype=np.float32)
    return np.concatenate([points.astype(np.float32), intensity], axis=1)


def copy_camera_image(scene_dir: Path, cam: dict[str, Any], image_out_dir: Path) -> str:
    image_out_dir.mkdir(parents=True, exist_ok=True)

    candidates = []

    if cam.get("local_image_src"):
        candidates.append(scene_dir / cam["local_image_src"])

    if cam.get("image_path"):
        candidates.append(Path(cam["image_path"]))

    src = None
    for c in candidates:
        if c.exists():
            src = c
            break

    if src is None:
        raise FileNotFoundError(
            f"Could not resolve image for camera {cam.get('name')}: {candidates}"
        )

    safe_name = f"{cam['name']}__{src.name}"
    dst = image_out_dir / safe_name
    shutil.copy2(src, dst)

    return f"images/{safe_name}"


def export_bundle(scene_path: Path, out_dir: Path) -> Path:
    scene = json.loads(scene_path.read_text())
    scene_dir = scene_path.parent

    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = out_dir / "images"

    points = collect_points(scene)
    np.save(out_dir / "point_cloud.npy", points)

    sensors = []
    for cam in scene.get("cameras", []):
        sensor2lidar = cam.get("sensor2lidar")
        if sensor2lidar is None:
            raise RuntimeError(f"Camera {cam.get('name')} missing sensor2lidar")

        T_camera_to_scene = to_4x4(sensor2lidar)
        T_scene_to_camera = invert_4x4(T_camera_to_scene)

        image_rel = copy_camera_image(scene_dir, cam, image_dir)

        sensor_record = {
            "name": cam["name"],
            "type": "camera",
            "group": cam.get("group", "unknown"),
            "image_path": image_rel,
            "image_width": int(cam["image_width"]),
            "image_height": int(cam["image_height"]),
            "camera_model": "pinhole_rectified",
            "K": np.round(np.asarray(cam["camera_intrinsics"], dtype=float), 8).tolist(),
            "T_camera_to_scene": T_camera_to_scene,
            "T_scene_to_camera": T_scene_to_camera,
            "timestamp": cam.get("timestamp"),
            "source_fields": {
                "sensor2lidar": "used as T_camera_to_scene",
                "lidar2image": "exported as optional P_scene_to_image for image overlays"
            }
        }

        # Optional but important:
        # Some datasets/toolchains provide an authoritative scene-to-image projection
        # matrix that is not exactly equal to K @ T_scene_to_camera.
        # The viewer should use this for image overlays when available.
        if cam.get("lidar2image") is not None:
            sensor_record["P_scene_to_image"] = np.round(
                np.asarray(cam["lidar2image"], dtype=float), 8
            ).tolist()

        sensors.append(sensor_record)

    objects = []
    for obj in scene.get("objects", []):
        box3d = {
            "frame": "scene",
            "center_xyz": [float(x) for x in obj["center_lidar"]],
            "size_lwh": [float(x) for x in obj.get("size_lwh", [])],
        }

        if obj.get("box_corners_lidar"):
            box3d["corners_xyz"] = obj["box_corners_lidar"]

        object_record = {
            "object_id": obj["object_id"],
            "class_name": obj.get("class_name", "UNKNOWN"),
            "source": obj.get("source", "gt"),
            "box3d": box3d,
            "num_points": int(obj.get("raw_points_inside", 0)),
        }

        # Optional but very useful:
        # preserve object-specific point samples when the source scene already has them.
        # This prevents the generic builder from having to rediscover clusters.
        if obj.get("points_web"):
            pts_scene = web_to_scene_xyz(np.asarray(obj["points_web"], dtype=np.float32))
            object_record["points_xyz"] = np.round(pts_scene, 5).tolist()
            object_record["points_xyz_note"] = "Object point sample preserved from source scene."

        objects.append(object_record)

    bundle = {
        "schema_version": "0.1",
        "dataset": scene.get("dataset", "tumtraf_v2x"),
        "sequence_id": scene.get("split", "unknown"),
        "frame_id": scene.get("target_frame", scene_path.parent.name),
        "scene_frame": "registered_lidar_or_scene",
        "units": "meters",
        "point_cloud": {
            "path": "point_cloud.npy",
            "format": "npy",
            "fields": ["x", "y", "z", "intensity"],
            "note": "Exported from current viewer scene. This may be downsampled, not full raw LiDAR.",
        },
        "sensors": sensors,
        "objects": objects,
        "metadata": {
            "source_scene_data": str(scene_path),
            "exporter": "tools/export_scene_to_frame_bundle.py",
            "note": "Bridge exporter from current TUMTraf scene_data.json to canonical CalibLab bundle.",
        },
    }

    bundle_path = out_dir / "frame_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2))

    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    bundle_path = export_bundle(args.scene, args.out_dir)

    print("===== Exported CalibLab canonical frame bundle =====")
    print("Input scene:", args.scene)
    print("Output bundle:", bundle_path)
    print("Output dir:", args.out_dir)


if __name__ == "__main__":
    main()
