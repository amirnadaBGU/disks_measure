#!/usr/bin/env python3
"""Take a folder of clips all the way into the review app. Press Run.

Runs extract_frames.py and seed_manual.py back to back on each session listed
below, so a new shoot becomes a reviewable category in one go instead of two
files edited by hand.

The water level is read from the folder name where it ends in a number of
centimetres - "200426 - pond 1 75" is 750 mm - because a level typed in one
place and used in another is a level that eventually disagrees with itself.
Anything it cannot read is left unset rather than guessed: an unset depth
shows up as missing, a wrong one silently biases every height taken from that
session.
"""
from __future__ import annotations

import importlib
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# =============================================================================
#  SETTINGS - change a value here and press Run.
# =============================================================================

SESSIONS = [
    "200426 - dolev 20 57",
    "200426 - pond 1 75",
]

FPS_OUT = 2.0            # frames per second to keep
SEED_X, SEED_Y = 2656.0, 1494.0   # where the placeholder ellipse is parked:
SEED_D = 300.0                    # the middle of the frame, and a rough size

DISK_ABOVE_FLOOR_MM = None   # how high the disk's face sits. None = unknown,
                             # which is honest until it has been looked at

# =============================================================================


def level_from(name: str):
    """The water level in mm from a folder name ending in centimetres."""
    m = re.search(r"(\d{2,3})\s*$", name)
    if not m:
        return None
    cm = int(m.group(1))
    return float(cm * 10) if 20 <= cm <= 200 else None


def main():
    ok = []
    for session in SESSIONS:
        raw = Path("raw_videos") / session
        if not raw.exists():
            print(f"!! no such folder: {raw}")
            continue
        level = level_from(session)
        print("=" * 70)
        print(f"{session}")
        print(f"   water level read from the name: "
              + (f"{level:.0f} mm" if level else "NOT FOUND - left unset"))
        print("=" * 70)

        t0 = time.time()
        import extract_frames as EF
        importlib.reload(EF)
        EF.SOURCE = str(raw)
        EF.OUT_DIR = f"extracted/{session}"
        EF.FPS_OUT = FPS_OUT
        EF.DRY_RUN = False
        if EF.main() != 0:
            print(f"!! extraction failed for {session}")
            continue

        import seed_manual as SM
        importlib.reload(SM)
        SM.FRAMES_DIR = f"extracted/{session}"
        SM.RAW_DIR = str(raw)
        SM.POSITION = session
        SM.WATER_LEVEL_MM = level
        SM.DISK_ABOVE_FLOOR_MM = DISK_ABOVE_FLOOR_MM
        SM.SEED_X, SM.SEED_Y, SM.SEED_D = SEED_X, SEED_Y, SEED_D
        SM.NOTE = (
            f"{session}. Water level "
            + (f"{level:.0f} mm, from the folder name. " if level
               else "NOT RECORDED - set it before using this session. ")
            + "How the disk sits - flat, or tipped on a rope loop - is not "
              "recorded either. If it is tipped, measure the LONG axis with "
              "the line tool: a tilt foreshortens only across its own rotation "
              "axis, so the long axis is still the true 43.6 mm diameter."
        )
        SM.OVERWRITE = False
        SM.main()
        print(f"   {time.time()-t0:.0f} s for this session\n")
        ok.append(session)

    print("=" * 70)
    print(f"{len(ok)} session(s) ready: " + ", ".join(ok))
    print("\n  python review.py    ->  http://127.0.0.1:5055")
    print("  the placeholder is parked at the middle of the frame; drag it to")
    print("  the ring, then press L and draw the line along the long axis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
