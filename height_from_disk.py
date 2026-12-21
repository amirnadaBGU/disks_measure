#!/usr/bin/env python3
"""How high was the camera, from the size of a disk in the picture.

Press Run. Everything is set in the SETTINGS block below.

WHAT THIS IS FOR

The calibration clips fixed one number, f_ref: how many pixels one radian
covers at the centre of the frame. Once that is known, any later picture of
the same disk gives its own distance for free -

    h_floor = D * f_ref / d_eq  +  t

with no field of view, no projection model and no water in the arithmetic.

f_ref BELONGS TO A COMBINATION, NOT TO THE LENS

It is only valid for the camera, the digital lens (Wide / Linear / ...), the
output resolution and the medium it was measured in. Change the digital lens
and it is void - Linear is a different mapping and needs its own calibration.
Change only the resolution and it simply scales with the width, because f_ref
is counted in pixels; RESOLUTION_SCALE below does that.

TWO WAYS TO USE IT

  MODE = "height"   you know f_ref, you want h. The everyday case.
  MODE = "solve"    you know two heights and measured the disk in both. Solves
                    for f_ref itself, using no water depth and no FOV at all:

                        f_ref = (d1*d2 * (h2 - h1)) / (D * (d2 - d1))

                    This is the calibration that assumes nothing. Photograph
                    the disk on the floor and again on a block of known height.
"""
from __future__ import annotations

import math

# =============================================================================
#  SETTINGS - change a value here and press Run.
# =============================================================================

MODE = "height"          # "height" (h from a disk) or "solve" (f_ref from two)

# --- the disk ---------------------------------------------------------------
D_MM = 43.6              # outer diameter, mm
T_MM = 2.9               # thickness, mm - (8) reaches the top face, not the floor

# --- the calibration --------------------------------------------------------
F_REF_PX = 4065.0        # HERO11 Black, Wide, 5312x2988, under water.
                         # Anchored on the water depth: five filming positions
                         # then agree on a lens 31.5 +- 3.0 mm below the surface.
RESOLUTION_SCALE = 1.0   # new_width / 5312, if the clip is a different size and
                         # the digital lens is unchanged. 4K -> 3840/5312

# --- MODE = "height" --------------------------------------------------------
D_EQ_PX = 336.25         # the disk's equal-area diameter, sqrt(d_rad * d_tan)
KNOWN_H_MM = None        # if you know the height independently, put it here and
                         # the run becomes a test instead of a measurement

# --- MODE = "solve" ---------------------------------------------------------
PAIR = [(530.0, 336.25),   # (h_floor mm, d_eq px) - the disk on the floor
        (480.0, 372.02)]   # (h_floor mm, d_eq px) - the disk on a 50 mm block

# =============================================================================

W_REF = 5312             # the width f_ref was measured at


def height_from(d_eq, f_ref=None):
    """h to the floor, from one disk. The whole method in one line."""
    f = (f_ref if f_ref is not None else F_REF_PX) * RESOLUTION_SCALE
    return D_MM * f / d_eq + T_MM


def solve_f_ref(h1, d1, h2, d2):
    """f_ref from two heights, with no optics assumed anywhere.

    Each picture says   h - t = D * f / d.  Subtracting the two removes both
    D*f/d's unknown scale and leaves f alone:

        (h1 - t) - (h2 - t) = D*f*(1/d1 - 1/d2)
        f = (h1 - h2) * d1 * d2 / (D * (d2 - d1))
    """
    if abs(d2 - d1) < 1e-9:
        raise ValueError("the two disks are the same size - no information")
    return (h1 - h2) * d1 * d2 / (D_MM * (d2 - d1))


def main():
    print(f"disk {D_MM} mm across, {T_MM} mm thick")
    print()

    if MODE == "solve":
        (h1, d1), (h2, d2) = PAIR[0], PAIR[1]
        f = solve_f_ref(h1, d1, h2, d2)
        print("SOLVING FOR f_ref FROM TWO KNOWN HEIGHTS")
        print("   no field of view, no projection model, no water")
        print()
        print(f"   {h1:.1f} mm  ->  {d1:.2f} px")
        print(f"   {h2:.1f} mm  ->  {d2:.2f} px")
        print()
        print(f"   f_ref = ({h1:.1f} - {h2:.1f}) * {d1:.2f} * {d2:.2f}"
              f" / ({D_MM} * ({d2:.2f} - {d1:.2f}))")
        print(f"         = {f:.1f} px")
        print()
        print(f"   check: {h1:.1f} -> {height_from(d1, f):.1f} mm,   "
              f"{h2:.1f} -> {height_from(d2, f):.1f} mm")
        print(f"   the value in the settings is {F_REF_PX:.1f} px "
              f"({100*(f/F_REF_PX-1):+.1f} % away)")
        return 0

    if MODE != "height":
        raise ValueError(f'MODE is {MODE!r}; expected "height" or "solve"')

    f = F_REF_PX * RESOLUTION_SCALE
    h = height_from(D_EQ_PX)
    print(f"f_ref {F_REF_PX:.1f} px" +
          (f" x {RESOLUTION_SCALE} = {f:.1f} px" if RESOLUTION_SCALE != 1 else ""))
    print(f"disk measured at {D_EQ_PX:.2f} px")
    print()
    print(f"   h = {D_MM} * {f:.1f} / {D_EQ_PX:.2f} + {T_MM} = {h:.1f} mm to the floor")
    print(f"   one pixel there covers {D_MM/D_EQ_PX:.6f} mm")

    if KNOWN_H_MM is not None:
        err = h - KNOWN_H_MM
        print()
        print(f"   you say it was {KNOWN_H_MM:.1f} mm")
        print(f"   the disk says  {h:.1f} mm")
        print(f"   difference     {err:+.1f} mm  ({100*err/KNOWN_H_MM:+.2f} %)")
        print()
        print(f"   f_ref that would have been needed: "
              f"{(KNOWN_H_MM - T_MM) * D_EQ_PX / D_MM / RESOLUTION_SCALE:.1f} px")

    print()
    print("   how sure is this? the disk measurement carries about 0.7 %:")
    for pc in (-1.0, -0.5, 0.5, 1.0):
        print(f"      d_eq {pc:+.1f} %  ->  h = {height_from(D_EQ_PX*(1+pc/100)):.1f} mm")
    return 0


if __name__ == "__main__":
    main()
