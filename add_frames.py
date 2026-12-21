#!/usr/bin/env python3
"""Add a run of consecutive frames to a clip that is already in the review app.

Press Run.

The 2 fps sampling is right for finding where the disk is; it is wrong once it
has been found. A disk sitting still for a second gives thirty near-identical
views, and averaging them beats any single one - the rim is placed by hand and
the hand is the noise. So this pulls every frame in a chosen range and merges
them into the clip's existing measure.json.

Frames already in the file are left exactly as they are, verdicts and lines
included. Only genuinely new indices are added, and the list is kept in frame
order so the review app steps through them in the order they were filmed.
"""
from __future__ import annotations

import json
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

POSITION = "200426 - pond 1 75"          # the category, as it appears in the UI
CLIP = "GX010902 - בריכה 1"              # the clip folder inside it

FIRST_FRAME = 600                        # inclusive
LAST_FRAME = 620                         # inclusive
STEP = 1                                 # 1 = every frame in the range

OUT_ROOT = "output"
RAW_ROOT = "raw_videos"

FULL_WIDTH = 1600                        # the reviewing-size copy
CROP_SIZE = 700                          # the close-up around the placeholder

# =============================================================================


def imwrite(path, image, params=None):
    """cv2.imwrite that survives a non-ASCII path."""
    ok, buf = cv2.imencode(os.path.splitext(str(path))[1], image, params or [])
    if not ok:
        return False
    Path(path).write_bytes(buf.tobytes())
    return True


def main():
    out_dir = Path(OUT_ROOT) / POSITION / CLIP
    mj = out_dir / "measure.json"
    if not mj.exists():
        print(f"no measure.json at {mj}")
        return 1
    meta = json.loads(mj.read_text(encoding="utf-8"))

    src = Path(meta.get("source_path") or "")
    if not src.exists():
        src = Path(RAW_ROOT) / POSITION / (meta.get("video") or "")
    if not src.exists():
        print(f"cannot find the clip: {src}")
        return 1

    have = {r["frame_index"] for r in meta["frames"]}
    want = [i for i in range(FIRST_FRAME, LAST_FRAME + 1, STEP) if i not in have]
    already = len([i for i in range(FIRST_FRAME, LAST_FRAME + 1, STEP) if i in have])
    print(f"{POSITION} / {CLIP}")
    print(f"   {len(meta['frames'])} frames in the file already")
    print(f"   range {FIRST_FRAME}..{LAST_FRAME} step {STEP}: "
          f"{len(want)} to add, {already} already there")
    if not want:
        print("   nothing to do")
        return 0

    # the placeholder: whatever the nearest existing frame used, so a disk that
    # has already been found once does not have to be found again
    near = min(meta["frames"],
               key=lambda r: abs(r["frame_index"] - (FIRST_FRAME + LAST_FRAME) / 2))
    seed = dict(near["ellipse"])
    print(f"   placeholder taken from {near['name']}: "
          f"({seed['cx']:.0f}, {seed['cy']:.0f}) d {seed['d1']:.0f}x{seed['d2']:.0f}"
          + ("  [that frame is reviewed, so this is a real fit]"
             if near.get("edited") else "  [that frame is still a placeholder]"))

    fs = meta.get("frame_size") or [5312, 2988]
    W, H = int(fs[0]), int(fs[1])
    shape = (H, W, 3)
    fps = meta.get("fps") or 29.97
    (out_dir / "full").mkdir(parents=True, exist_ok=True)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)      # never auto-rotate
    if not cap.isOpened():
        print(f"cannot open {src}")
        return 1

    t0 = time.time()
    added = 0
    # read forward from the first wanted frame rather than seeking each one:
    # seeking a long-GOP clip decodes back to the previous keyframe every time
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(want))
    idx = min(want)
    wanted = set(want)
    while idx <= max(want):
        ok, img = cap.read()
        if not ok:
            print(f"\n   could not read frame {idx}")
            break
        if idx in wanted:
            name = f"frame_{idx:06d}"
            g = disk_geometry(((seed["cx"], seed["cy"]),
                               (seed["d1"], seed["d2"]), seed["angle"]), shape)
            x0 = int(max(0, min(W - CROP_SIZE, seed["cx"] - CROP_SIZE / 2)))
            y0 = int(max(0, min(H - CROP_SIZE, seed["cy"] - CROP_SIZE / 2)))
            meta["frames"].append({
                "name": name,
                "frame_index": idx,
                "timestamp_s": round(idx / fps, 3),
                "ellipse": dict(seed),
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
                "placeholder": True,
                "time": "",
            })
            small = cv2.resize(img, (FULL_WIDTH, round(H * FULL_WIDTH / W)),
                               interpolation=cv2.INTER_AREA)
            imwrite(out_dir / "full" / f"{name}.jpg", small,
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
            imwrite(out_dir / "crops" / f"{name}.jpg",
                    img[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
            added += 1
        idx += 1
    cap.release()

    meta["frames"].sort(key=lambda r: r["frame_index"])
    store.save_meta(mj, meta)
    print(f"\n   added {added} frames in {time.time()-t0:.0f} s")
    print(f"   the clip now holds {len(meta['frames'])} frames")
    print(f"\n   reload the review app; they appear in order between "
          f"{FIRST_FRAME-1} and {LAST_FRAME+1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
