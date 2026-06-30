#!/usr/bin/env python3
from pathlib import Path
import json
import pickle
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data/raw/tumtraf_v2x"
PROCESSED_ROOT = PROJECT_ROOT / "data/processed/tumtraf_v2x_coopdet3d_processed"

TARGET_FRAME = "1688626046_047552884_s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"
TARGET_TIME = "1688626046_047552884"

TRAIN_PKL = PROCESSED_ROOT / "tumtraf_v2x_nusc_infos_train.pkl"
OUT_PATH = PROJECT_ROOT / "configs/phase1_frame_manifest.json"


def to_jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.int32, np.int64)):
        return int(x)
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x


def resolve_dataset_path(path_value):
    """
    Resolve paths from CoopDet3D PKL into this standalone repo.

    The PKL may store paths like:
      data/tumtraf_v2x_cooperative_perception_dataset/train/images/...
      data/tumtraf_v2x_cooperative_perception_dataset_processed/train/point_clouds/...
      train/images/...
      train/point_clouds/...

    In this repo:
      RAW_ROOT points to the raw TUMTraf-V2X dataset.
      PROCESSED_ROOT points to CoopDet3D processed files.
    """
    if path_value is None:
        return None

    raw = str(path_value)
    p = Path(raw)

    known_prefixes = [
        "data/tumtraf_v2x_cooperative_perception_dataset/",
        "data/tumtraf_v2x_cooperative_perception_dataset_processed/",
        "tumtraf_v2x_cooperative_perception_dataset/",
        "tumtraf_v2x_cooperative_perception_dataset_processed/",
    ]

    stripped_variants = [raw]
    for prefix in known_prefixes:
        if raw.startswith(prefix):
            stripped_variants.append(raw[len(prefix):])

    candidates = []

    if p.is_absolute:
        candidates.append(p)

    for variant in stripped_variants:
        vp = Path(variant)
        candidates.extend([
            RAW_ROOT / vp,
            PROCESSED_ROOT / vp,
            PROJECT_ROOT / vp,
            PROJECT_ROOT / "external_coopdet3d" / vp,
        ])

    # de-duplicate while preserving order
    unique = []
    seen = set()
    for c in candidates:
        cs = str(c)
        if cs not in seen:
            unique.append(c)
            seen.add(cs)

    for c in unique:
        if c.exists():
            return str(c)

    # Return the most likely local raw path if nothing exists.
    if len(stripped_variants) > 1:
        return str(RAW_ROOT / stripped_variants[-1])

    return str(unique[0]) if unique else raw


def mat_shape(x):
    try:
        arr = np.asarray(x)
        return list(arr.shape)
    except Exception:
        return None


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(TRAIN_PKL, "rb") as f:
        obj = pickle.load(f)

    infos = obj["infos"] if isinstance(obj, dict) and "infos" in obj else obj

    match = None
    match_index = None
    for i, info in enumerate(infos):
        s = str(info)
        if TARGET_FRAME in s or TARGET_TIME in s:
            match = info
            match_index = i
            break

    if match is None:
        raise RuntimeError(f"Could not find target frame: {TARGET_FRAME}")

    print("Found target frame at train index:", match_index)
    print("Info keys:", list(match.keys()))

    registered_lidar_path = match.get("registered_lidar_path")
    infrastructure_lidar_path = match.get("infrastructure_lidar_path")
    vehicle_lidar_path = match.get("vehicle_lidar_path")
    label_path = match.get("lidar_anno_path")

    cameras = {}

    for group_name in ["infrastructure_cams", "vehicle_cams"]:
        cam_group = match.get(group_name, {})
        print(f"\n===== {group_name} =====")
        for cam_name, cam in cam_group.items():
            print("\nCamera:", cam_name)
            print("Keys:", list(cam.keys()))

            data_path = cam.get("data_path")
            resolved_image = resolve_dataset_path(data_path)

            camera_entry = {
                "group": group_name,
                "name": cam_name,
                "data_path": data_path,
                "resolved_image_path": resolved_image,
                "image_exists": Path(resolved_image).exists() if resolved_image else False,
                "available_keys": list(cam.keys()),
            }

            # Keep all calibration-ish fields without assuming exact schema.
            for k, v in cam.items():
                lk = str(k).lower()
                if any(term in lk for term in [
                    "intrinsic", "extrinsic", "lidar2", "camera2",
                    "sensor2", "cam2", "rotation", "translation",
                    "ego2", "transform"
                ]):
                    camera_entry[k] = to_jsonable(v)
                    print(f"  {k}: shape={mat_shape(v)}")

            cameras[cam_name] = camera_entry
            print("  image:", resolved_image)
            print("  exists:", camera_entry["image_exists"])

    manifest = {
        "project": "tum_v2x_bev_calibration_lab",
        "phase": "phase1_static_3d_scene",
        "source": "CoopDet3D processed train PKL",
        "target_frame": TARGET_FRAME,
        "target_time": TARGET_TIME,
        "train_pkl": str(TRAIN_PKL),
        "train_index": match_index,
        "paths": {
            "registered_lidar_path": registered_lidar_path,
            "registered_lidar_resolved": resolve_dataset_path(registered_lidar_path),
            "registered_lidar_exists": Path(resolve_dataset_path(registered_lidar_path)).exists(),
            "infrastructure_lidar_path": infrastructure_lidar_path,
            "infrastructure_lidar_resolved": resolve_dataset_path(infrastructure_lidar_path),
            "infrastructure_lidar_exists": Path(resolve_dataset_path(infrastructure_lidar_path)).exists(),
            "vehicle_lidar_path": vehicle_lidar_path,
            "vehicle_lidar_resolved": resolve_dataset_path(vehicle_lidar_path),
            "vehicle_lidar_exists": Path(resolve_dataset_path(vehicle_lidar_path)).exists(),
            "label_path": label_path,
            "label_resolved": resolve_dataset_path(label_path),
            "label_exists": Path(resolve_dataset_path(label_path)).exists(),
        },
        "frame_metadata": {
            "timestamp": to_jsonable(match.get("timestamp")),
            "location": to_jsonable(match.get("location")),
            "vehicle2infrastructure": to_jsonable(match.get("vehicle2infrastructure")),
            "gt_names_count": len(match.get("gt_names", [])) if match.get("gt_names") is not None else None,
            "gt_boxes_shape": mat_shape(match.get("gt_boxes")),
        },
        "cameras": cameras,
    }

    OUT_PATH.write_text(json.dumps(manifest, indent=2))
    print("\nSaved manifest:", OUT_PATH)

    print("\n===== SUMMARY =====")
    print("registered lidar:", manifest["paths"]["registered_lidar_resolved"])
    print("registered lidar exists:", manifest["paths"]["registered_lidar_exists"])
    print("label:", manifest["paths"]["label_resolved"])
    print("label exists:", manifest["paths"]["label_exists"])
    print("num cameras:", len(cameras))

    for cam_name, cam in cameras.items():
        print(f"{cam_name}: image_exists={cam['image_exists']} keys={cam['available_keys']}")


if __name__ == "__main__":
    main()
