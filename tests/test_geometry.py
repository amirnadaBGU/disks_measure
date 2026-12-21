"""Does the ellipse maths actually say what it claims?

Everything downstream rests on reading two numbers off a fitted ellipse - its
width along the line to the optical centre and across it. OpenCV's angle
convention is easy to get backwards, and a swap would put the radial
magnification where the tangential one belongs and go unnoticed, because both
are near 1. So the reading is checked against ellipses whose answer is known by
construction.

Run:  python -m tests.test_geometry
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from diskmeasure.geometry import (corner_radius, disk_geometry, optical_center,
                                  semi_diameter)

SHAPE = (2988, 5312, 3)


def make_ellipse(cx, cy, a, b, ang_deg, n=400):
    """Points on an ellipse with semi-axes a, b, the a axis at ang_deg."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    x = cx + a * np.cos(t) * ca - b * np.sin(t) * sa
    y = cy + a * np.cos(t) * sa + b * np.sin(t) * ca
    return np.stack([x, y], axis=1).astype(np.float32)


def main():
    ok = True
    cx0, cy0 = optical_center(SHAPE)
    print(f"optical centre {cx0:.1f}, {cy0:.1f}   corner radius "
          f"{corner_radius(SHAPE):.1f}\n")

    # --- a circle reads the same in every direction ------------------------
    ell = cv2.fitEllipse(make_ellipse(3000, 1500, 150, 150, 0))
    rr = [semi_diameter(ell, (math.cos(t), math.sin(t)))
          for t in np.linspace(0, np.pi, 9)]
    spread = max(rr) - min(rr)
    print(f"circle r=150: semi-diameter {min(rr):.3f}..{max(rr):.3f} "
          f"(spread {spread:.4f})")
    ok &= spread < 0.02 and abs(np.mean(rr) - 150) < 0.05

    # --- an axis-aligned ellipse reads its own axes ------------------------
    ell = cv2.fitEllipse(make_ellipse(3000, 1500, 200, 100, 0))
    along_x = semi_diameter(ell, (1, 0))
    along_y = semi_diameter(ell, (0, 1))
    print(f"ellipse 200 x 100 at 0 deg: along x {along_x:.2f} (want 200), "
          f"along y {along_y:.2f} (want 100)")
    ok &= abs(along_x - 200) < 0.1 and abs(along_y - 100) < 0.1

    # --- and rotating it by 90 deg swaps them ------------------------------
    ell = cv2.fitEllipse(make_ellipse(3000, 1500, 200, 100, 90))
    along_x = semi_diameter(ell, (1, 0))
    along_y = semi_diameter(ell, (0, 1))
    print(f"the same at 90 deg:         along x {along_x:.2f} (want 100), "
          f"along y {along_y:.2f} (want 200)")
    ok &= abs(along_x - 100) < 0.1 and abs(along_y - 200) < 0.1

    # --- 45 deg: the reading in between is the ellipse formula -------------
    ell = cv2.fitEllipse(make_ellipse(3000, 1500, 200, 100, 45))
    got = semi_diameter(ell, (1, 0))
    want = 1 / math.sqrt((math.cos(math.radians(45)) / 200) ** 2
                         + (math.sin(math.radians(45)) / 100) ** 2)
    print(f"the same at 45 deg:         along x {got:.2f} (want {want:.2f})")
    ok &= abs(got - want) < 0.2

    # --- radial vs tangential, placed where the answer is obvious ----------
    # a disk to the right of the centre, stretched horizontally: the stretch
    # lies along the line to the centre, so it must show up as radial
    ell = cv2.fitEllipse(make_ellipse(cx0 + 1200, cy0, 200, 100, 0))
    g = disk_geometry(ell, SHAPE)
    print(f"\ndisk right of centre, wide: radial {g['r_radial']:.1f} (want 200), "
          f"tangential {g['r_tangential']:.1f} (want 100)")
    ok &= abs(g["r_radial"] - 200) < 0.2 and abs(g["r_tangential"] - 100) < 0.2

    # the same disk placed above the centre: now the stretch is across it
    ell = cv2.fitEllipse(make_ellipse(cx0, cy0 - 1200, 200, 100, 0))
    g = disk_geometry(ell, SHAPE)
    print(f"disk above centre, wide:   radial {g['r_radial']:.1f} (want 100), "
          f"tangential {g['r_tangential']:.1f} (want 200)")
    ok &= abs(g["r_radial"] - 100) < 0.2 and abs(g["r_tangential"] - 200) < 0.2

    # --- rho is 0 at the centre and 1 at the corner ------------------------
    g = disk_geometry(cv2.fitEllipse(make_ellipse(cx0, cy0, 150, 150, 0)), SHAPE)
    print(f"\ndisk at the optical centre: rho {g['rho']:.4f} (want 0)")
    ok &= g["rho"] < 1e-6
    g = disk_geometry(cv2.fitEllipse(make_ellipse(0, 0, 150, 150, 0)), SHAPE)
    print(f"disk at the image corner:   rho {g['rho']:.4f} (want 1)")
    ok &= abs(g["rho"] - 1) < 1e-3

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
