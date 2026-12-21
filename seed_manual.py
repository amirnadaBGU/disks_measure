#!/usr/bin/env python3
"""Put frames into the review app when the detector cannot find the disk.

Press Run, then open the review app and drag.

WHY THIS EXISTS

The automatic detector was written for a clean pool floor. In a working pond -
a fish, scattered feed, ropes, a coil of black pipe - it finds nothing, because
every one of those is a large dark blob and the annulus test throws them all
out. That is the right behaviour: a detector that guessed here would quietly
put a rim on a pipe and no one would notice.

So the frames are seeded with a PLACEHOLDER ellipse instead, marked as such,
and the reviewer drags it onto the ring. Everything downstream then runs
exactly as it does for the automatic clips - the same sub-pixel constraint, the
same radial/tangential split, the same statistics - so the numbers stay
comparable with the calibration set. Measuring in some other tool would not be:
we already know a change of method moved the rims by 6.6 %.

A placeholder is never counted. It is written with status "pending" and
placeholder=True, and `disk.py height` and the field fit only ever read
accepted records, so an untouched frame cannot leak into a result.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import store                                    # noqa: E402
from diskmeasure.geometry import disk_geometry                   # noqa: E402

# =============================================================================
#  SETTINGS - change a value here and press Run.
# =============================================================================

FRAMES_DIR = "extracted/0310 pond 1 74"        # what extract_frames.py wrote
RAW_DIR = "raw_videos/0310 pond 1 74"          # the clips they came from
POSITION = "0310 pond 1 74"                    # the category name in the UI
OUT_ROOT = "output"

# --- what the pond was ------------------------------------------------------
WATER_LEVEL_MM = 740.0       # 74 cm, from the folder name
DISK_ABOVE_FLOOR_MM = 1.45      # the loop tips the disk about its own centre,
                                # so the centre stays on the floor: half the
                                # thickness, not the height of the loop
NOTE = ("Water level 740 mm, from the folder name - not a tape reading, and this "
        "pond is known to slope, so it is the depth SOMEWHERE in the pond and not "
        "necessarily under the disk. The disk hangs on a speckled cord and images "
        "as a clear ellipse, so it is tipped: a tilt foreshortens only ACROSS its "
        "rotation axis, so measure the LONG axis with the line tool - that length "
        "is the true 43.6 mm diameter. Mode C (4:3, 5312 x 3984, ZFOV 138.2256, "
        "ZMPL 0.654883), the same format as pond2 - 031025 and the same camera "
        "body, so their scales are identical. In frame 000900 the disk sits near "
        "rho 0.63, out towards the corner; the frames worth most are the ones "
        "where it is nearest the middle.")

# --- the placeholder --------------------------------------------------------
SEED_X = 4621.0              # where to park the ellipse. Somewhere near the
SEED_Y = 1238.0              # ring saves dragging; it does not have to be right
SEED_D = 200.0               # a starting diameter, px

FULL_WIDTH = 1600            # the reviewing-size copy the UI shows
CROP_SIZE = 700              # the close-up around the placeholder
OVERWRITE = False            # True: rebuild even if measure.json exists

# =============================================================================


def imwrite(path, image, params=None):
    """cv2.imwrite that survives a non-ASCII path (see extract_frames.py)."""
    ok, buf = cv2.imencode(os.path.splitext(str(path))[1], image, params or [])
    if not ok:
        return False
    Path(path).write_bytes(buf.tobytes())
    return True


def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    frames_root = Path(FRAMES_DIR)
    if not frames_root.exists():
        print(f"no such folder: {FRAMES_DIR}")
        print("run extract_frames.py first")
        return 1

    clips = sorted(d for d in frames_root.iterdir() if d.is_dir())
    if not clips:
        print(f"no clip folders under {FRAMES_DIR}")
        return 1

    raw = Path(RAW_DIR)
    total = 0
    for cdir in clips:
        jpgs = sorted(cdir.glob("frame_*.jpg"))
        if not jpgs:
            continue
        out_dir = Path(OUT_ROOT) / POSITION / cdir.name
        mj = out_dir / "measure.json"
        if mj.exists() and not OVERWRITE:
            print(f"{cdir.name}: measure.json exists, skipping "
                  "(set OVERWRITE = True to rebuild)")
            continue

        src = next((p for p in raw.glob("*")
                    if p.suffix.lower() in (".mp4", ".mov") and p.stem == cdir.name),
                   None)
        fps, every = 29.97, 15
        if src is not None:
            cap = cv2.VideoCapture(str(src))
            fps = cap.get(cv2.CAP_PROP_FPS) or fps
            cap.release()

        first = imread(jpgs[0])
        if first is None:
            print(f"{cdir.name}: cannot read {jpgs[0].name}")
            continue
        H, W = first.shape[:2]
        shape = (H, W, 3)
        print(f"{cdir.name}: {len(jpgs)} frames, {W}x{H}")

        (out_dir / "full").mkdir(parents=True, exist_ok=True)
        (out_dir / "crops").mkdir(parents=True, exist_ok=True)

        records = []
        t0 = time.time()
        for i, jp in enumerate(jpgs):
            name = jp.stem                            # frame_001234
            idx = int(name.split("_")[1])
            img = imread(jp)
            if img is None:
                continue

            ell = ((SEED_X, SEED_Y), (SEED_D, SEED_D), 0.0)
            g = disk_geometry(ell, shape)
            x0 = int(max(0, min(W - CROP_SIZE, SEED_X - CROP_SIZE / 2)))
            y0 = int(max(0, min(H - CROP_SIZE, SEED_Y - CROP_SIZE / 2)))

            records.append({
                "name": name,
                "frame_index": idx,
                "timestamp_s": round(idx / fps, 3),
                "ellipse": {"cx": SEED_X, "cy": SEED_Y,
                            "d1": SEED_D, "d2": SEED_D, "angle": 0.0},
                "rho": round(g["rho"], 5),
                "azimuth_deg": round(g["azimuth_deg"], 2),
                "d_radial_px": round(g["r_radial"] * 2, 3),
                "d_tangential_px": round(g["r_tangential"] * 2, 3),
                "d_mean_px": round(g["r_mean"] * 2, 3),
                "axis_ratio": round(g["axis_ratio"], 4),
                "fit_fill": None,
                "hole_contrast": None,
                "crop": {"x0": x0, "y0": y0, "size": CROP_SIZE},
                "status": "pending",
                "note": "",
                "edited": False,
                "placeholder": True,          # nothing may count this as a disk
                "time": "",
            })

            small = cv2.resize(img, (FULL_WIDTH, round(H * FULL_WIDTH / W)),
                               interpolation=cv2.INTER_AREA)
            imwrite(out_dir / "full" / f"{name}.jpg", small,
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
            imwrite(out_dir / "crops" / f"{name}.jpg",
                    img[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

            if (i + 1) % 25 == 0:
                print(f"\r   {i+1}/{len(jpgs)}   {time.time()-t0:.0f} s",
                      end="", flush=True)

        meta = {
            "video": src.name if src is not None else cdir.name,
            "source_path": str(src) if src is not None else "",
            "position": POSITION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fps": fps,
            "every": every,
            "frame_size": [W, H],
            "rotation_meta_deg": 0.0,
            "water_level_mm": WATER_LEVEL_MM,
            "disk_above_floor_mm": DISK_ABOVE_FLOOR_MM,
            "diameter_mm": 43.6,
            "thickness_mm": 2.9,
            "frames_without_disk": 0,
            "seeded_by_hand": True,
            "note": NOTE,
            "frames": records,
        }
        store.save_meta(mj, meta)
        print(f"\r   {len(records)} frames -> {mj}" + " " * 24)
        total += len(records)

    print(f"\n{total} frames seeded into {OUT_ROOT}/{POSITION}")
    print("\nNow:  python review.py     ->  http://127.0.0.1:5055")
    print(f"  pick the category '{POSITION}'")
    print("  every frame opens with a circle parked near the ring; drag it on,")
    print("  size it to the LONG axis, and press A to accept")
    print("\n  Frames left untouched stay 'pending' and are counted nowhere.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
