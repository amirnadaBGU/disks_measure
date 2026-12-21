#!/usr/bin/env python3
"""Pull frames out of a clip at a chosen rate, full resolution. Press Run.

For footage the automatic detector cannot handle - a working pond, with fish,
feed, ropes and pipes in shot - the frames come out here and the disk is found
by eye instead.

Frames are written at the sensor's own resolution because the disk has to be
measured on them; a downscaled copy would throw away the precision the whole
calibration rests on. They are JPEG rather than PNG for size: at quality 95 the
difference to the measured rim is far below the scatter between frames, and a
run of a thousand PNGs would be twenty gigabytes.

A contact sheet is written alongside, so the frames worth measuring can be
picked without opening a thousand files.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def imwrite(path, image, params=None):
    """cv2.imwrite that survives a non-ASCII path.

    On Windows cv2.imwrite hands the path to the C runtime as bytes in the
    system codepage, so a Hebrew folder name makes it return False and write
    nothing - silently. Encoding in memory and writing the bytes from Python
    sidesteps that entirely.
    """
    ok, buf = cv2.imencode(os.path.splitext(str(path))[1], image, params or [])
    if not ok:
        return False
    Path(path).write_bytes(buf.tobytes())
    return True

# =============================================================================
#  SETTINGS - change a value here and press Run.
# =============================================================================

SOURCE = "raw_videos/0310 pond 1 74"    # a folder of clips, or one clip
OUT_DIR = "extracted/0310 pond 1 74"

FPS_OUT = 2.0            # frames per second to keep
QUALITY = 95             # JPEG quality, 1-100

START_S = 0.0            # skip the first seconds (setup footage)
END_S = None             # stop after this many seconds; None = to the end

CONTACT_SHEET = True     # write a grid of thumbnails to pick from
SHEET_COLS = 8
SHEET_THUMB = 320        # thumbnail width in the sheet

DRY_RUN = False          # True: report how many frames and how big, write nothing

# =============================================================================


def clips_of(source):
    p = Path(source)
    if p.is_file():
        return [p]
    return sorted(c for c in p.iterdir()
                  if c.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"))


def main():
    src = Path(SOURCE)
    if not src.exists():
        print(f"no such path: {SOURCE}")
        return 1
    clips = clips_of(SOURCE)
    if not clips:
        print(f"no clips under {SOURCE}")
        return 1

    out = Path(OUT_DIR)
    total_kept = 0
    t0 = time.time()
    sheet_items = []

    for ci, clip in enumerate(clips, 1):
        cap = cv2.VideoCapture(str(clip))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)     # never auto-rotate
        if not cap.isOpened():
            print(f"cannot open {clip.name}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, int(round(fps/FPS_OUT)))
        first = int(START_S*fps)
        last = n if END_S is None else min(n, int(END_S*fps))
        planned = max(0, (last-first + step-1)//step)

        print(f"[{ci}/{len(clips)}] {clip.name}")
        print(f"        {w}x{h}  {fps:.2f} fps  {n} frames  "
              f"({n/fps/60:.1f} min)")
        print(f"        every {step} -> {planned} frames at {FPS_OUT} fps")
        if DRY_RUN:
            cap.release()
            total_kept += planned
            continue

        dest = out / clip.stem
        dest.mkdir(parents=True, exist_ok=True)
        idx, kept = first, 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        while idx < last:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx-first) % step == 0:
                name = f"frame_{idx:06d}.jpg"
                imwrite(dest/name, frame,
                        [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
                kept += 1
                if CONTACT_SHEET:
                    th = cv2.resize(frame,
                                    (SHEET_THUMB,
                                     int(SHEET_THUMB*frame.shape[0]/frame.shape[1])),
                                    interpolation=cv2.INTER_AREA)
                    sheet_items.append((f"{clip.stem[:8]} {idx}", th))
                if kept % 25 == 0:
                    el = time.time()-t0
                    print(f"\r        {kept}/{planned}   {el:.0f} s elapsed",
                          end="", flush=True)
            idx += 1
        cap.release()
        mb = sum(f.stat().st_size for f in dest.glob("*.jpg"))/1e6
        print(f"\r        {kept} frames -> {dest}   {mb:.0f} MB" + " "*20)
        total_kept += kept

    if DRY_RUN:
        print(f"\ndry run: {total_kept} frames would be written")
        print("  set DRY_RUN = False to write them")
        return 0

    print(f"\n{total_kept} frames in {time.time()-t0:.0f} s -> {out}")

    if CONTACT_SHEET and sheet_items:
        tw = sheet_items[0][1].shape[1]
        th = sheet_items[0][1].shape[0]
        cols = SHEET_COLS
        rows = math.ceil(len(sheet_items)/cols)
        sheet = np.full((rows*(th+18), cols*tw, 3), 28, np.uint8)
        for i, (label, img) in enumerate(sheet_items):
            r, c = divmod(i, cols)
            y, x = r*(th+18), c*tw
            sheet[y:y+th, x:x+tw] = img
            cv2.putText(sheet, label, (x+4, y+th+13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 220), 1,
                        cv2.LINE_AA)
        path = out/"contact_sheet.jpg"
        imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"contact sheet: {path}  ({sheet.shape[1]}x{sheet.shape[0]})")
        print("   pick the frames where the ring is nearest the middle of the")
        print("   frame - those are worth far more than the rest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
