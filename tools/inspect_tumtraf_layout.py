#!/usr/bin/env python3
from pathlib import Path
from collections import defaultdict
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data/raw/tumtraf_v2x"
PROCESSED_ROOT = PROJECT_ROOT / "data/processed/tumtraf_v2x_coopdet3d_processed"

TARGET_FRAME = "1688626046_047552884_s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"

EXT_GROUPS = {
    "point_cloud": [".pcd", ".bin", ".npy", ".npz"],
    "image": [".jpg", ".jpeg", ".png"],
    "calibration": [".json", ".yaml", ".yml", ".txt"],
    "pickle": [".pkl"],
}


def print_header(title: str):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def safe_resolve(p: Path) -> str:
    try:
        return str(p.resolve())
    except Exception:
        return str(p)


def list_tree(root: Path, max_depth: int = 3, max_items: int = 250):
    root = root.resolve()
    print(f"Root: {root}")
    count = 0
    for p in sorted(root.rglob("*")):
        try:
            rel = p.relative_to(root)
        except Exception:
            continue
        if len(rel.parts) > max_depth:
            continue
        print(("DIR  " if p.is_dir() else "FILE ") + str(rel))
        count += 1
        if count >= max_items:
            print(f"... stopped after {max_items} items")
            break


def find_by_extension(root: Path, exts, limit=40):
    found = []
    for ext in exts:
        found.extend(root.rglob(f"*{ext}"))
    found = sorted(found)
    for p in found[:limit]:
        print(p.relative_to(root))
    print(f"Total found: {len(found)}")
    return found


def find_target_frame(root: Path, target: str, limit=100):
    hits = []
    for p in root.rglob("*"):
        if target in p.name or target in str(p):
            hits.append(p)
    hits = sorted(hits)
    for p in hits[:limit]:
        try:
            print(p.relative_to(root))
        except Exception:
            print(p)
    print(f"Total hits: {len(hits)}")
    return hits


def summarize_dirs(root: Path, max_depth=4):
    counts = defaultdict(int)
    for p in root.rglob("*"):
        if p.is_file():
            try:
                rel = p.relative_to(root)
            except Exception:
                continue
            parent = Path(*rel.parts[: min(len(rel.parts) - 1, max_depth)])
            counts[str(parent)] += 1

    for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:80]:
        print(f"{v:6d} files  {k}")


def main():
    print_header("PROJECT PATHS")
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("RAW_ROOT:", RAW_ROOT)
    print("RAW_ROOT resolves to:", safe_resolve(RAW_ROOT))
    print("PROCESSED_ROOT:", PROCESSED_ROOT)
    print("PROCESSED_ROOT resolves to:", safe_resolve(PROCESSED_ROOT))

    print_header("RAW TOP-LEVEL TREE")
    if RAW_ROOT.exists():
        list_tree(RAW_ROOT, max_depth=3)
    else:
        print("Missing RAW_ROOT")

    print_header("PROCESSED TOP-LEVEL TREE")
    if PROCESSED_ROOT.exists():
        list_tree(PROCESSED_ROOT, max_depth=3)
    else:
        print("Missing PROCESSED_ROOT")

    print_header("RAW DIRECTORY FILE COUNTS")
    if RAW_ROOT.exists():
        summarize_dirs(RAW_ROOT)

    print_header("PROCESSED DIRECTORY FILE COUNTS")
    if PROCESSED_ROOT.exists():
        summarize_dirs(PROCESSED_ROOT)

    for name, exts in EXT_GROUPS.items():
        print_header(f"RAW SAMPLE {name.upper()} FILES")
        if RAW_ROOT.exists():
            find_by_extension(RAW_ROOT, exts, limit=50)

    for name, exts in EXT_GROUPS.items():
        print_header(f"PROCESSED SAMPLE {name.upper()} FILES")
        if PROCESSED_ROOT.exists():
            find_by_extension(PROCESSED_ROOT, exts, limit=50)

    print_header("TARGET FRAME SEARCH IN RAW")
    if RAW_ROOT.exists():
        find_target_frame(RAW_ROOT, TARGET_FRAME)

    print_header("TARGET FRAME SEARCH IN PROCESSED")
    if PROCESSED_ROOT.exists():
        find_target_frame(PROCESSED_ROOT, TARGET_FRAME)

    print_header("DONE")


if __name__ == "__main__":
    main()
