"""Does locking the ellipse to the radius actually recover the right widths?

Two claims are being made by the constrained fit, and both need checking
because both are easy to get silently wrong.

The first is competence: given rim points from an ellipse that really is
aligned with the radius, the locked fit must return its two widths. If the
rotation into the radial frame is backwards, or the conic solution is
mis-inverted, the radial and tangential widths come back swapped - and since
both are within a few percent of each other, nothing downstream would look
obviously broken. It would just quietly invert the sign of the anisotropy the
whole calibration is trying to measure.

The second is the reason for doing it at all. A free fit to a *circle* with
rim noise must report a nonzero elongation - the estimate lives in a plane
whose origin is the circle, and noise pushes it off the origin in some
direction, so its magnitude is biased upward however much data you take. The
locked fit cannot do this: it has no direction to chase. The test measures
both, so the claim is a number rather than an assertion.

Run:  python -m tests.test_constrained_fit
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from diskmeasure.detect import fit_axis_aligned
from diskmeasure.geometry import (constrain_to_radial, disk_geometry,
                                  optical_center, radial_direction,
                                  semi_diameter)

SHAPE = (2988, 5312, 3)


def rim(cx, cy, a, b, ang_deg, n=180, noise=0.0, seed=0):
    """Points on an ellipse with semi-axes a, b, the a axis at ang_deg."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    x = cx + a * np.cos(t) * ca - b * np.sin(t) * sa
    y = cy + a * np.cos(t) * sa + b * np.sin(t) * ca
    if noise:
        # noise along the outward normal, which is how a rim finder errs
        nx, ny = x - cx, y - cy
        nn = np.hypot(nx, ny)
        d = rng.normal(0, noise, n)
        x, y = x + d * nx / nn, y + d * ny / nn
    return np.stack([x, y], axis=1)


def main():
    ok = True
    cx0, cy0 = optical_center(SHAPE)

    # --- a disk off to one side, genuinely radially elongated --------------
    cx, cy = cx0 + 1100, cy0 + 600
    u_r, u_t = radial_direction(cx, cy, SHAPE)
    ang = math.degrees(math.atan2(u_r[1], u_r[0]))
    A, B = 160.0, 152.0                      # radial semi-axis, tangential
    pts = rim(cx, cy, A, B, ang)

    got = fit_axis_aligned(pts, u_r)
    (gx, gy), (d1, d2), gang = got
    print(f"locked fit: centre off by {math.hypot(gx-cx, gy-cy):.4f} px, "
          f"radial {d1/2:.3f} (want {A}), tangential {d2/2:.3f} (want {B})")
    ok &= math.hypot(gx - cx, gy - cy) < 0.02
    ok &= abs(d1 / 2 - A) < 0.02 and abs(d2 / 2 - B) < 0.02

    # the widths must survive being read back through the geometry, which is
    # the path the calibration actually uses
    g = disk_geometry(got, SHAPE)
    print(f"read back: r_radial {g['r_radial']:.3f}, r_tangential "
          f"{g['r_tangential']:.3f}  (a swap would show here)")
    ok &= abs(g["r_radial"] - A) < 0.02 and abs(g["r_tangential"] - B) < 0.02

    # --- and the other way round, so a swap cannot pass -------------------
    pts2 = rim(cx, cy, 152.0, 160.0, ang)
    g2 = disk_geometry(fit_axis_aligned(pts2, u_r), SHAPE)
    print(f"tangentially elongated: r_radial {g2['r_radial']:.2f} (want 152), "
          f"r_tangential {g2['r_tangential']:.2f} (want 160)")
    ok &= abs(g2["r_radial"] - 152) < 0.02 and abs(g2["r_tangential"] - 160) < 0.02

    # --- constrain_to_radial keeps exactly the two widths it should --------
    free = cv2.fitEllipse(rim(cx, cy, 170.0, 150.0, ang + 33).astype(np.float32))
    before = (semi_diameter(free, u_r), semi_diameter(free, u_t))
    con = constrain_to_radial(free, SHAPE)
    after = (semi_diameter(con, u_r), semi_diameter(con, u_t))
    print(f"\nconstrain_to_radial: widths {before[0]:.3f}/{before[1]:.3f} -> "
          f"{after[0]:.3f}/{after[1]:.3f} (must be unchanged)")
    ok &= abs(after[0] - before[0]) < 1e-6 and abs(after[1] - before[1]) < 1e-6
    ok &= abs(((con[2] - ang + 90) % 180) - 90) < 1e-6   # axis now on the radius

    # --- the point of the exercise: a noisy circle -------------------------
    print("\na true circle (ratio 1.000) with rim noise, 200 repeats:")
    print(f"  {'noise px':>9} {'free ratio':>12} {'locked ratio':>14}")
    for noise in (0.5, 1.0, 2.0):
        fr, lk = [], []
        for seed in range(200):
            p = rim(cx, cy, 155.0, 155.0, 0.0, noise=noise, seed=seed)
            f = cv2.fitEllipse(p.astype(np.float32))
            fr.append(max(f[1]) / min(f[1]))
            l = fit_axis_aligned(p, u_r)
            if l:
                lk.append(max(l[1]) / min(l[1]))
        print(f"  {noise:>9.1f} {np.mean(fr):>12.5f} {np.mean(lk):>14.5f}")
        # the free fit must show the upward bias; the locked one must not
        ok &= np.mean(fr) > np.mean(lk)
        ok &= abs(np.mean(lk) - 1.0) < abs(np.mean(fr) - 1.0)

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
