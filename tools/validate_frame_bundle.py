#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from caliblab.schema.validate_bundle import validate_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()

    bundle = validate_bundle(args.bundle)

    print("===== CalibLab frame bundle validation OK =====")
    print("Bundle:", args.bundle)
    print("Dataset:", bundle["dataset"])
    print("Sequence:", bundle["sequence_id"])
    print("Frame:", bundle["frame_id"])
    print("Scene frame:", bundle["scene_frame"])
    print("Sensors:", len(bundle["sensors"]))
    print("Objects:", len(bundle["objects"]))


if __name__ == "__main__":
    main()
