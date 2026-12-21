#!/usr/bin/env python3
"""Calibrate the camera from a video of a chessboard. Press Run.

WHY THIS SETTLES IT

Everything so far has had to guess one of a pair. The disk gives D*f/h: knowing
the disk's size fixes the product, never f and h separately, so every answer
needed an assumed field of view or an assumed height. A chessboard breaks that.
Its squares are a known size AND the board appears at many angles, and the
angles alone fix the focal length - no distance enters the arithmetic at all.

It also returns the whole projection, which is the thing a published field of
view cannot give: the distortion coefficients, the two focal lengths
separately, and the principal point.

WHAT TO SHOOT

  * The same camera settings as the fish and disk clips - HERO11 Black, Wide,
    5.3K 16:9. A different digital lens is a different calibration.
  * Under water, in the same housing. The flat port refracts, and what comes
    out here is the effective model including that refraction, which is exactly
    what the measurements need.
  * A rigid, flat board. Printed paper taped to acrylic or foam board; paper
    that curls in water ruins the fit silently.
  * 30-60 seconds, moving slowly. The script samples frames itself.
  * COVER THE WHOLE FRAME, corners included. This is the part that is missing
    from the disk data and the reason the edge behaviour is unknown. Work the
    board into all four corners.
  * TILT IT. Views that are all face-on cannot separate focal length from
    distance. Tilt 30-45 degrees, in different directions.
  * Keep it sharp. Slow movement, good light, no motion blur.

WHAT COMES BACK

  fx, fy, cx, cy, the distortion coefficients, and the reprojection error in
  pixels. Under 0.5 px is good; over 1 px means the poses are too alike, the
  board bent, or frames were blurred.

Then f_ref = sqrt(fx*fy) drops straight into the disk formula, and the report
at the end applies it to the calibration disks so the answer can be compared
with the 3476 / 3789 / 4065 that the other routes produced.
"""
from __future__ import annotations

import math
import os
import sys

from pathlib import Path

import cv2
import numpy as np

# =============================================================================
#  SETTINGS - change a value here and press Run.
# =============================================================================

VIDEO = "calibration board"      # one clip, or a folder of them

# --- the board --------------------------------------------------------------
# INNER corners, not squares: a board of 10x7 squares has 9x6 inner corners.
BOARD_COLS = 9        # inner corners across - a 7x10 board of squares
BOARD_ROWS = 6        # inner corners down
SQUARE_MM = 15.0      # www.calib.io | 7x10 | Checker Size: 15 mm             # the side of one square, millimetres

# --- which frames to try ----------------------------------------------------
EVERY = 12                   # sample every Nth frame
MAX_VIEWS = 60               # keep at most this many good, well-spread views
MIN_VIEWS = 10               # refuse to fit on fewer than this
SKIP_ENDS = 0.08             # ignore this fraction at each end of every clip,
                             # where the board is being carried in and the
                             # frames are blurred
DETECT_SCALE = 0.5           # find the board on a copy this size, then refine
                             # the corners on the full-resolution frame

# --- the model --------------------------------------------------------------
MODEL = "both"            # "fisheye" for Wide (correct), "standard" to compare
                             # "both" fits each and prints them side by side

# --- what to do with the answer --------------------------------------------
DISK_D_MM = 43.6             # to convert the result into a height, as a check
DISK_T_MM = 2.9
DISK_D_EQ_PX = 336.25        # the calibration disks, mean inside rho <= 0.15

SAVE_OVERLAY = True          # write figures/board_coverage.png - where the
                             # corners actually landed. Look at it: empty
                             # corners mean the edge is still uncalibrated.

# =============================================================================

W_REF, H_REF = 5312, 2988


def clips_of(source):
    p = Path(source)
    if p.is_file():
        return [p]
    return sorted(c for c in p.iterdir()
                  if c.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"))


def find_views(path, tag=""):
    """Sample one clip and keep the frames where the whole board is visible."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    if not cap.isOpened():
        print(f"cannot open {path}", file=sys.stderr)
        return [], None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo, hi = int(total * SKIP_ENDS), int(total * (1 - SKIP_ENDS))
    size = None
    found = []
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
    idx = 0
    tried = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if lo <= idx <= hi and idx % EVERY == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if size is None:
                size = (g.shape[1], g.shape[0])
            # find it on a smaller copy - the search is the expensive part and
            # it does not need full resolution; the refinement below does
            small = cv2.resize(g, None, fx=DETECT_SCALE, fy=DETECT_SCALE,
                               interpolation=cv2.INTER_AREA)
            ok2, corners = cv2.findChessboardCorners(
                small, (BOARD_COLS, BOARD_ROWS), flags)
            tried += 1
            if ok2:
                corners = corners / DETECT_SCALE      # back to full-res pixels
                cv2.cornerSubPix(
                    g, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
                found.append((idx, corners))
            print(f"\r  {tag} frame {idx}/{total}   tried {tried}   "
                  f"boards found: {len(found)}", end="", flush=True)
        idx += 1
    cap.release()
    print()
    return found, size


def spread(found, size, keep):
    """Keep the views whose boards sit in the most different places.

    A calibration fed forty views of the middle of the frame knows nothing
    about the corners, and says so only through a wide error bar that is easy
    to ignore. Choosing by position instead of by order forces coverage.
    """
    if len(found) <= keep:
        return found
    cells = {}
    W, H = size
    for item in found:
        c = item[1].reshape(-1, 2).mean(axis=0)
        key = (int(4*c[0]/W), int(4*c[1]/H))       # a 4x4 grid over the frame
        cells.setdefault(key, []).append(item)
    out, i = [], 0
    while len(out) < keep:                          # round robin over the cells
        added = False
        for key in sorted(cells):
            if i < len(cells[key]) and len(out) < keep:
                out.append(cells[key][i]); added = True
        if not added:
            break
        i += 1
    return out


def main():
    if not os.path.exists(VIDEO):
        print(f"no such path: {VIDEO}")
        print("set VIDEO at the top of this file to the clip or folder")
        return 1

    print(f"board {BOARD_COLS} x {BOARD_ROWS} inner corners, "
          f"{SQUARE_MM} mm squares")
    clips = clips_of(VIDEO)
    if not clips:
        print(f"no clips under {VIDEO}")
        return 1
    print(f"{len(clips)} clip(s), every {EVERY}th frame, "
          f"skipping {100*SKIP_ENDS:.0f} % at each end\n")
    found, size = [], None
    for i, clip in enumerate(clips, 1):
        f, sz = find_views(clip, tag=f"[{i}/{len(clips)}] {clip.name[:14]}")
        size = size or sz
        if sz and sz != size:
            print(f"  !! {clip.name} is {sz}, not {size} - skipped")
            continue
        found += [(f"{clip.stem}:{idx}", c) for idx, c in f]
        print(f"  {clip.name}: {len(f)} views")
    if len(found) < MIN_VIEWS:
        print(f"\nonly {len(found)} usable views - need at least {MIN_VIEWS}.")
        print("Shoot more slowly, light the board better, and keep it flat.")
        return 1
    views = spread(found, size, MAX_VIEWS)
    print(f"{len(found)} views with the board; using {len(views)} chosen for "
          "spread across the frame\n")

    objp = np.zeros((BOARD_COLS*BOARD_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_COLS, 0:BOARD_ROWS].T.reshape(-1, 2)
    objp *= SQUARE_MM
    img_pts = [v[1] for v in views]

    results = {}
    models = ["fisheye", "standard"] if MODEL == "both" else [MODEL]
    for m in models:
        if m == "fisheye":
            op = [objp.reshape(-1, 1, 3) for _ in views]
            ip = [c.reshape(-1, 1, 2).astype(np.float64) for c in img_pts]
            K = np.zeros((3, 3)); Dc = np.zeros((4, 1))
            flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
                     | cv2.fisheye.CALIB_FIX_SKEW)
            try:
                rms, K, Dc, *_ = cv2.fisheye.calibrate(
                    op, ip, size, K, Dc, flags=flags,
                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                              100, 1e-8))
            except cv2.error as e:
                print(f"fisheye fit failed: {str(e).splitlines()[-1]}")
                continue
        else:
            op = [objp for _ in views]
            rms, K, Dc, *_ = cv2.calibrateCamera(
                op, [c.astype(np.float32) for c in img_pts], size, None, None)
        results[m] = (rms, K, Dc.ravel())

    if not results:
        print("no model converged")
        return 1

    print(f"{'model':<12}{'rms px':>9}{'f_x':>10}{'f_y':>10}{'f_y/f_x':>10}"
          f"{'c_x':>10}{'c_y':>10}")
    for m, (rms, K, Dc) in results.items():
        print(f"{m:<12}{rms:>9.3f}{K[0,0]:>10.1f}{K[1,1]:>10.1f}"
              f"{100*(K[1,1]/K[0,0]-1):>+9.2f}%{K[0,2]:>10.1f}{K[1,2]:>10.1f}")
    print(f"{'frame centre':<12}{'':>9}{'':>10}{'':>10}{'':>10}"
          f"{(size[0]-1)/2:>10.1f}{(size[1]-1)/2:>10.1f}")
    print()
    for m, (rms, K, Dc) in results.items():
        print(f"   {m} distortion: " + ", ".join(f"{v:+.5f}" for v in Dc))

    m0 = models[0] if models[0] in results else list(results)[0]
    rms, K, Dc = results[m0]
    fx, fy = K[0, 0], K[1, 1]
    f_ref = math.sqrt(fx*fy)
    scale = math.sqrt((size[0]/W_REF)*(size[1]/H_REF))
    print(f"\n{'='*66}")
    print(f"f_ref = sqrt(f_x*f_y) = {f_ref:.1f} px   (from the {m0} model)")
    if abs(scale-1) > 1e-6:
        print(f"   the clip is {size[0]}x{size[1]}, not {W_REF}x{H_REF}; "
              f"scaled to the reference: {f_ref/scale:.1f} px")
        f_ref = f_ref/scale
    h = DISK_D_MM*f_ref/DISK_D_EQ_PX + DISK_T_MM
    print(f"\napplied to the calibration disks ({DISK_D_EQ_PX:.2f} px):")
    print(f"   h_floor = {DISK_D_MM} * {f_ref:.1f} / {DISK_D_EQ_PX:.2f} "
          f"+ {DISK_T_MM} = {h:.1f} mm")
    print(f"   lens depth against 560 mm of water = {h-560:+.0f} mm")
    print(f"\nfor comparison, what the other routes gave:")
    for lab, fv in (("field of view, pinhole", 3476.3),
                    ("the 715 mm disk shot", 3789.0),
                    ("anchored on the water", 4065.0)):
        print(f"   {lab:<26} f = {fv:>6.0f}   "
              f"({100*(fv/f_ref-1):+5.1f} % from this)   "
              f"h = {DISK_D_MM*fv/DISK_D_EQ_PX + DISK_T_MM:.0f} mm")

    if SAVE_OVERLAY:
        os.makedirs("figures", exist_ok=True)
        canvas = np.zeros((size[1]//4, size[0]//4, 3), np.uint8)
        canvas[:] = (24, 28, 34)
        for c in img_pts:
            for p in c.reshape(-1, 2):
                cv2.circle(canvas, (int(p[0]/4), int(p[1]/4)), 2,
                           (90, 170, 230), -1)
        cv2.imwrite("figures/board_coverage.png", canvas)
        print("\nwrote figures/board_coverage.png - if the corners of that")
        print("picture are empty, the edge of the frame is still uncalibrated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
