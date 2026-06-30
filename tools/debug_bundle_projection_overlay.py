#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def project(points_xyz: np.ndarray, P: np.ndarray, width: int, height: int):
    pts = points_xyz[:, :3].astype(np.float64)
    h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)

    q = (P @ h.T).T
    z = q[:, 2]

    u = np.full(len(pts), np.nan)
    v = np.full(len(pts), np.nan)

    valid = z > 1e-6
    u[valid] = q[valid, 0] / z[valid]
    v[valid] = q[valid, 1] / z[valid]

    in_img = (
        valid
        & np.isfinite(u)
        & np.isfinite(v)
        & (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )

    return u, v, z, in_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-points", type=int, default=30000)
    args = ap.parse_args()

    bundle_path = args.bundle
    bundle = json.loads(bundle_path.read_text())
    bundle_dir = bundle_path.parent

    pc_path = bundle_dir / bundle["point_cloud"]["path"]
    points = np.load(pc_path)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    report = []

    for cam in bundle["sensors"]:
        if cam.get("type") != "camera":
            continue

        if "P_scene_to_image" not in cam:
            print("skip, no P_scene_to_image:", cam["name"])
            continue

        img_path = bundle_dir / cam["image_path"]
        img = Image.open(img_path).convert("RGB")
        width, height = img.size

        P = np.asarray(cam["P_scene_to_image"], dtype=np.float64)

        u, v, z, in_img = project(points, P, width, height)
        idx = np.flatnonzero(in_img)

        if len(idx) > args.max_points:
            rng = np.random.default_rng(7)
            idx = rng.choice(idx, size=args.max_points, replace=False)

        draw = ImageDraw.Draw(img)

        # Draw yellow projected LiDAR dots.
        for i in idx:
            x = int(round(float(u[i])))
            y = int(round(float(v[i])))
            draw.rectangle((x - 1, y - 1, x + 1, y + 1), fill=(255, 255, 0))

        out = args.out_dir / f"{cam['name']}_direct_projection.jpg"
        img.save(out)

        report.append(
            {
                "camera": cam["name"],
                "image": str(img_path),
                "image_size": [width, height],
                "visible_points": int(np.count_nonzero(in_img)),
                "drawn_points": int(len(idx)),
                "out": str(out),
                "P_row0": P[0].round(5).tolist(),
            }
        )

    report_path = args.out_dir / "projection_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("Wrote:", args.out_dir)
    print(report_path)
    for r in report:
        print(r["camera"], "visible:", r["visible_points"], "out:", r["out"])


if __name__ == "__main__":
    main()
