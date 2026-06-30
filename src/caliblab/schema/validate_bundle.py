from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class BundleValidationError(RuntimeError):
    pass


def _require(obj: dict[str, Any], key: str, where: str) -> Any:
    if key not in obj:
        raise BundleValidationError(f"Missing key {key!r} in {where}")
    return obj[key]


def _check_matrix(name: str, value: Any, shape: tuple[int, int], where: str) -> None:
    arr = np.asarray(value, dtype=float)
    if arr.shape != shape:
        raise BundleValidationError(
            f"{where}.{name} must have shape {shape}, got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise BundleValidationError(f"{where}.{name} contains non-finite values")


def _check_vector(name: str, value: Any, length: int, where: str) -> None:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,):
        raise BundleValidationError(
            f"{where}.{name} must have length {length}, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise BundleValidationError(f"{where}.{name} contains non-finite values")


def validate_bundle(bundle_path: str | Path) -> dict[str, Any]:
    bundle_path = Path(bundle_path)
    bundle_dir = bundle_path.parent

    if not bundle_path.exists():
        raise BundleValidationError(f"Bundle does not exist: {bundle_path}")

    bundle = json.loads(bundle_path.read_text())

    for key in [
        "schema_version",
        "dataset",
        "sequence_id",
        "frame_id",
        "scene_frame",
        "units",
        "point_cloud",
        "sensors",
        "objects",
    ]:
        _require(bundle, key, "bundle")

    pc = bundle["point_cloud"]
    pc_path = bundle_dir / _require(pc, "path", "point_cloud")
    if not pc_path.exists():
        raise BundleValidationError(f"Point cloud file missing: {pc_path}")

    if pc_path.suffix == ".npy":
        points = np.load(pc_path)
        if points.ndim != 2 or points.shape[1] < 3:
            raise BundleValidationError(
                f"point_cloud.npy must be Nx3 or more, got {points.shape}"
            )
        if not np.isfinite(points[:, :3]).all():
            raise BundleValidationError("point_cloud.npy contains non-finite xyz values")

    sensors = bundle["sensors"]
    if not isinstance(sensors, list):
        raise BundleValidationError("sensors must be a list")

    for i, sensor in enumerate(sensors):
        where = f"sensors[{i}]"
        name = _require(sensor, "name", where)
        stype = _require(sensor, "type", where)

        if stype != "camera":
            continue

        image_path = bundle_dir / _require(sensor, "image_path", where)
        if not image_path.exists():
            raise BundleValidationError(f"Image missing for camera {name}: {image_path}")

        width = _require(sensor, "image_width", where)
        height = _require(sensor, "image_height", where)
        if int(width) <= 0 or int(height) <= 0:
            raise BundleValidationError(f"{where} image dimensions must be positive")

        _check_matrix("K", _require(sensor, "K", where), (3, 3), where)
        _check_matrix(
            "T_camera_to_scene",
            _require(sensor, "T_camera_to_scene", where),
            (4, 4),
            where,
        )
        _check_matrix(
            "T_scene_to_camera",
            _require(sensor, "T_scene_to_camera", where),
            (4, 4),
            where,
        )

        if "P_scene_to_image" in sensor:
            _check_matrix(
                "P_scene_to_image",
                sensor["P_scene_to_image"],
                (3, 4),
                where,
            )

        T_cam_to_scene = np.asarray(sensor["T_camera_to_scene"], dtype=float)
        T_scene_to_cam = np.asarray(sensor["T_scene_to_camera"], dtype=float)
        ident = T_cam_to_scene @ T_scene_to_cam
        err = float(np.abs(ident - np.eye(4)).max())
        if err > 1e-3:
            raise BundleValidationError(
                f"{where} transform inverse check failed, max error={err}"
            )

    objects = bundle["objects"]
    if not isinstance(objects, list):
        raise BundleValidationError("objects must be a list")

    for i, obj in enumerate(objects):
        where = f"objects[{i}]"
        _require(obj, "object_id", where)
        _require(obj, "class_name", where)
        box = _require(obj, "box3d", where)
        _check_vector("center_xyz", _require(box, "center_xyz", where + ".box3d"), 3, where + ".box3d")

        if "size_lwh" in box:
            _check_vector("size_lwh", box["size_lwh"], 3, where + ".box3d")

        if "corners_xyz" in box:
            corners = np.asarray(box["corners_xyz"], dtype=float)
            if corners.ndim != 2 or corners.shape[1] != 3:
                raise BundleValidationError(
                    f"{where}.box3d.corners_xyz must be Nx3, got {corners.shape}"
                )

    return bundle
