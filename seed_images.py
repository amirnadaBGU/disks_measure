#!/usr/bin/env python3
"""Put loose still images into the review app. Press Run.

seed_manual.py works from frames this project extracted itself, so it knows the
clip they came from and can read the lens metadata off it. Stills grabbed by
hand - a VLC snapshot, a screenshot - carry none of that, so the geometry has
to be stated here instead and is written into the file beside them.

The lens block is read from the companion clip if one is named, because the
polynomial is per MODE, not per camera: a 4:3 clip and a 16:9 clip from the
same HERO11 have different POLY, different ZMPL and a different corner radius.
Using one clip's model on another's frames is a 10% error that looks like
nothing.
"""
from __future__ import annotations

import json
import math
import os
import re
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

IMAGES = "raw_videos/pond2 - 031025"     # a folder of stills, or one image
CLIP = "raw_videos/pond2 - 031025/GX010739 - בריכה 2.MP4"   # for the lens block
POSITION = "pond2 - 031025"              # the category name in the UI
OUT_ROOT = "output"

WATER_LEVEL_MM = None        # measured, in mm. None = not recorded
DISK_ABOVE_FLOOR_MM = None   # None = unknown; the answer wanted here is the
                             # height to the disk's FACE, which needs neither

SEED_D = 400.0               # the placeholder's starting diameter, px
FULL_WIDTH = 1600
CROP_SIZE = 900

# =============================================================================


def imwrite(path, image, params=None):
    ok, buf = cv2.imencode(os.path.splitext(str(path))[1], image, params or [])
    if not ok:
        return False
    Path(path).write_bytes(buf.tobytes())
    return True


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def lens_block(clip):
    """GoPro's own projection for this clip: POLY, ZMPL, ZFOV."""
    import struct
    FMT = {b"f": ("f", 4), b"L": ("I", 4), b"l": ("i", 4), b"c": (None, 1)}

    def walk(buf, off, end):
        out = []
        while off + 8 <= end:
            key = buf[off:off+4]
            if not re.match(rb"^[A-Za-z0-9_]{4}$", key):
                off += 4
                continue
            typ, esz = buf[off+4:off+5], buf[off+5]
            cnt = struct.unpack(">H", buf[off+6:off+8])[0]
            n = esz*cnt
            pay = buf[off+8:off+8+n]
            if typ == b"\x00":
                out += walk(buf, off+8, off+8+n)
            elif typ == b"c":
                out.append((key.decode(), pay.decode("ascii", "replace").strip("\x00 ")))
            elif typ in FMT and FMT[typ][0]:
                f, s = FMT[typ]
                if n % s == 0:
                    out.append((key.decode(),
                                list(struct.unpack(">"+f*(n//s), pay[:n]))))
            off += 8 + n + (4 - n % 4) % 4
        return out

    size = os.path.getsize(clip)
    with open(clip, "rb") as fh:
        fh.seek(max(0, size - 40_000_000))
        buf = fh.read()
    i = buf.find(b"FOVL")
    if i < 0:
        return None
    d = {}
    for k, v in walk(buf, max(0, i-8), min(len(buf), i+900)):
        d.setdefault(k, v)
    return d


def main():
    src = Path(IMAGES)
    files = ([src] if src.is_file() else
             sorted(p for p in src.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")))
    if not files:
        print(f"no images under {IMAGES}")
        return 1

    lens = lens_block(CLIP) if CLIP and os.path.exists(CLIP) else None
    if lens:
        print(f"lens block from {os.path.basename(CLIP)}:")
        print(f"   {lens.get('DVNM')}   ZFOV {lens['ZFOV'][0]:.4f}   "
              f"ZMPL {lens['ZMPL'][0]:.6f}   aspect {lens['ARUW'][0]:.4f}")
        print(f"   POLY {[round(c, 6) for c in lens['POLY'][:5]]}")
    else:
        print("!! no lens block - the scale cannot be computed for these frames")

    first = imread(files[0])
    H, W = first.shape[:2]
    shape = (H, W, 3)
    RMAX = math.hypot((W-1)/2, (H-1)/2)
    print(f"\n{len(files)} image(s), {W}x{H}, corner at {RMAX:.1f} px")
    if lens:
        P1, ZM = lens["POLY"][1], lens["ZMPL"][0]
        f_air = RMAX/(ZM*P1)
        print(f"   f_air {f_air:.1f} px   f_water {f_air*1.333:.1f} px")
        print(f"   h to the disk face = 43.6 * {f_air*1.333:.1f} / d_eq"
              f" = {43.6*f_air*1.333:.0f} / d_eq mm")

    out_dir = Path(OUT_ROOT)/POSITION/"stills"
    (out_dir/"full").mkdir(parents=True, exist_ok=True)
    (out_dir/"crops").mkdir(parents=True, exist_ok=True)
    records = []
    for i, p in enumerate(files):
        img = imread(p)
        if img is None or img.shape[:2] != (H, W):
            print(f"   skipped {p.name}: {None if img is None else img.shape[:2]}")
            continue
        name = re.sub(r"[^A-Za-z0-9_-]", "_", p.stem)[:40]
        cx, cy = (W-1)/2, (H-1)/2
        g = disk_geometry(((cx, cy), (SEED_D, SEED_D), 0.0), shape)
        x0 = int(max(0, min(W-CROP_SIZE, cx-CROP_SIZE/2)))
        y0 = int(max(0, min(H-CROP_SIZE, cy-CROP_SIZE/2)))
        records.append({
            "name": name, "frame_index": i, "timestamp_s": 0.0,
            "ellipse": {"cx": cx, "cy": cy, "d1": SEED_D, "d2": SEED_D,
                        "angle": 0.0},
            "rho": round(g["rho"], 5), "azimuth_deg": round(g["azimuth_deg"], 2),
            "d_radial_px": round(g["r_radial"]*2, 3),
            "d_tangential_px": round(g["r_tangential"]*2, 3),
            "d_mean_px": round(g["r_mean"]*2, 3),
            "axis_ratio": round(g["axis_ratio"], 4),
            "fit_fill": None, "hole_contrast": None,
            "crop": {"x0": x0, "y0": y0, "size": CROP_SIZE},
            "status": "pending", "note": "", "edited": False,
            "placeholder": True, "source_image": str(p), "time": "",
        })
        small = cv2.resize(img, (FULL_WIDTH, round(H*FULL_WIDTH/W)),
                           interpolation=cv2.INTER_AREA)
        imwrite(out_dir/"full"/f"{name}.jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
        imwrite(out_dir/"crops"/f"{name}.jpg",
                img[y0:y0+CROP_SIZE, x0:x0+CROP_SIZE],
                [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"   {p.name}  ->  {name}")

    meta = {
        "video": os.path.basename(CLIP) if CLIP else "",
        "source_path": str(CLIP) if CLIP else "",
        "position": POSITION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fps": 0, "every": 0, "frame_size": [W, H], "rotation_meta_deg": 0.0,
        "water_level_mm": WATER_LEVEL_MM,
        "disk_above_floor_mm": DISK_ABOVE_FLOOR_MM,
        "diameter_mm": 43.6, "thickness_mm": 2.9,
        "frames_without_disk": 0, "seeded_by_hand": True,
        "lens": ({"DVNM": lens.get("DVNM"), "ZFOV": lens["ZFOV"][0],
                  "ZMPL": lens["ZMPL"][0], "POLY": lens["POLY"],
                  "aspect": lens["ARUW"][0]} if lens else None),
        "note": ("Stills grabbed by hand from the companion clip. The lens block "
                 "is that clip's own - POLY and ZMPL are per MODE, and this one "
                 "is 4:3, not 16:9. Measure the disk's LONG axis with the line "
                 "tool if it is tipped."),
        "frames": records,
    }
    store.save_meta(out_dir/"measure.json", meta)
    print(f"\n{len(records)} image(s) -> {out_dir/'measure.json'}")
    print(f"\n  python review.py   ->  the category '{POSITION}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
