#!/usr/bin/env python3
from pathlib import Path
import json
import pickle
import numpy as np
from pprint import pprint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data/raw/tumtraf_v2x"
PROCESSED_ROOT = PROJECT_ROOT / "data/processed/tumtraf_v2x_coopdet3d_processed"

TARGET_FRAME = "1688626046_047552884_s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"
TARGET_TIME = "1688626046_047552884"
TARGET_SHORT = "1688626046"


def header(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def summarize_value(v, depth=0):
    if isinstance(v, np.ndarray):
        return {
            "type": "ndarray",
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "sample": v.flatten()[:8].tolist() if v.size else [],
        }
    if isinstance(v, (list, tuple)):
        if len(v) == 0:
            return []
        if depth >= 2:
            return f"{type(v).__name__}(len={len(v)})"
        return [summarize_value(x, depth + 1) for x in v[:3]]
    if isinstance(v, dict):
        if depth >= 2:
            return f"dict(keys={list(v.keys())[:20]})"
        return {k: summarize_value(val, depth + 1) for k, val in list(v.items())[:30]}
    if isinstance(v, Path):
        return str(v)
    return v


def find_files_containing(root: Path, terms, limit=120):
    hits = []
    for p in root.rglob("*"):
        s = str(p)
        name = p.name
        if any(t in s or t in name for t in terms):
            hits.append(p)
    hits = sorted(hits)
    for p in hits[:limit]:
        try:
            print(p.relative_to(root))
        except Exception:
            print(p)
    print("Total hits:", len(hits))
    return hits


def inspect_label_json():
    label_path = RAW_ROOT / "train/labels_point_clouds/s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered" / f"{TARGET_FRAME}.json"
    header("RAW LABEL JSON")
    print("Path:", label_path)
    if not label_path.exists():
        print("Missing label JSON")
        return

    data = json.loads(label_path.read_text())
    print("Top-level keys:", list(data.keys()))

    print("\nSummary:")
    pprint(summarize_value(data))

    print("\nSearching label JSON text for camera/calib/image/path hints:")
    text = label_path.read_text()
    for term in ["camera", "image", "calib", "intrinsic", "extrinsic", "lidar", "transform", "coordinate"]:
        print(f"{term:12s} count:", text.lower().count(term))


def inspect_processed_pkls():
    header("PROCESSED PKL SEARCH FOR TARGET FRAME")

    pkl_paths = [
        PROCESSED_ROOT / "tumtraf_v2x_nusc_infos_train.pkl",
        PROCESSED_ROOT / "tumtraf_v2x_nusc_infos_val.pkl",
    ]

    for pkl_path in pkl_paths:
        print("\n--- PKL:", pkl_path)
        if not pkl_path.exists():
            print("Missing")
            continue

        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)

        print("Top object type:", type(obj))
        if isinstance(obj, dict):
            print("Top keys:", list(obj.keys()))

        infos = None
        if isinstance(obj, dict):
            for key in ["infos", "data_list", "samples"]:
                if key in obj:
                    infos = obj[key]
                    print("Using list key:", key)
                    break
        elif isinstance(obj, list):
            infos = obj

        if infos is None:
            print("Could not find infos list")
            pprint(summarize_value(obj))
            continue

        print("Number of infos:", len(infos))

        matches = []
        for i, info in enumerate(infos):
            s = str(info)
            if TARGET_FRAME in s or TARGET_TIME in s:
                matches.append((i, info))

        print("Target matches:", len(matches))

        for idx, info in matches[:5]:
            print("\nMATCH INDEX:", idx)
            print("Info keys:", list(info.keys()) if isinstance(info, dict) else type(info))
            pprint(summarize_value(info))

            # Extra useful camera-ish fields
            if isinstance(info, dict):
                for key in [
                    "cams", "camera", "images", "image_paths",
                    "lidar_path", "lidar_points", "lidar2ego",
                    "lidar2camera", "lidar2img", "cam_intrinsic",
                    "sensor2lidar_rotation", "sensor2lidar_translation",
                ]:
                    if key in info:
                        print(f"\nFIELD: {key}")
                        pprint(summarize_value(info[key]))


def inspect_raw_nearby_files():
    header("RAW FILES CONTAINING TARGET TIME / TARGET SECOND")
    find_files_containing(RAW_ROOT, [TARGET_TIME, TARGET_FRAME], limit=200)

    header("RAW FILES CONTAINING TARGET SECOND ONLY")
    find_files_containing(RAW_ROOT, [TARGET_SHORT], limit=200)


def inspect_likely_dirs():
    header("LIKELY RAW CAMERA/CALIBRATION DIRECTORIES")
    keywords = ["image", "camera", "calib", "intrinsic", "extrinsic", "lidar"]
    dirs = []
    for p in RAW_ROOT.rglob("*"):
        if p.is_dir():
            s = str(p).lower()
            if any(k in s for k in keywords):
                dirs.append(p)
    for p in sorted(dirs)[:250]:
        try:
            print(p.relative_to(RAW_ROOT))
        except Exception:
            print(p)
    print("Total dirs:", len(dirs))


def main():
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("RAW_ROOT:", RAW_ROOT.resolve())
    print("PROCESSED_ROOT:", PROCESSED_ROOT.resolve())
    print("TARGET_FRAME:", TARGET_FRAME)

    inspect_label_json()
    inspect_processed_pkls()
    inspect_raw_nearby_files()
    inspect_likely_dirs()


if __name__ == "__main__":
    main()
