"""Build a camera whose answer is known, photograph a disk with it, get it back.

The height calculation is three lines of trigonometry, which is exactly the
kind of code that is never checked and is wrong by a factor of two for a year.
So instead of testing the formula against itself, this places a synthetic
camera at a known height, works out what size a 50 mm disk would appear from
there, and asks the module how high the camera is.

Run:  python -m tests.test_height
"""
from __future__ import annotations

import math

from diskmeasure import height as H

W, HH = 5312, 2988
TRUE_H_TO_DISK = 535.0      # mm, lens to the top face of the disk
HFOV = 92.0
DIAM, THICK = 50.0, 5.0


def fake_records(f_px, h_mm, n=40, spread=0.0):
    """Disks as they would be measured from f_px pixels and h_mm away."""
    d = f_px * DIAM / h_mm
    out = []
    for i in range(n):
        # laid along a horizontal line through the optical centre, so the
        # region tests below have something to cut through
        cx = (W - 1) / 2 + (i - n / 2) * 40
        wob = 1 + spread * ((i % 5) - 2) / 2
        out.append({"name": f"f{i:03d}", "clip": "c1", "status": "pending",
                    "ellipse": {"cx": cx, "cy": (HH - 1) / 2,
                                "d1": d * wob, "d2": d * wob, "angle": 0.0},
                    "d_radial_px": d * wob, "d_tangential_px": d * wob})
    return out


def main():
    ok = True

    # --- the focal length round-trips through the field of view ------------
    f = H.focal_px(HFOV, W)
    back = H.fov_deg(f, W)
    print(f"HFOV {HFOV} deg over {W} px -> f = {f:.1f} px -> back to {back:.3f} deg")
    ok &= abs(back - HFOV) < 1e-6

    # a 90 degree field is the case anyone can check in their head: the
    # half-frame equals the focal length
    f90 = H.focal_px(90.0, 1000)
    print(f"a 90 deg field over 1000 px gives f = {f90:.1f} px (want 500)")
    ok &= abs(f90 - 500) < 1e-9

    # --- a known camera gives its own height back --------------------------
    recs = fake_records(f, TRUE_H_TO_DISK)
    r = H.measure(recs, frame_size=(W, HH), diameter_mm=DIAM, thickness_mm=THICK,
                  hfov_deg=HFOV, water_level_mm=560.0)
    print(f"\n{r['n']} disks of {r['d_mean_px']:.2f} px -> "
          f"h to disk {r['h_to_disk_mm']:.2f} mm (true {TRUE_H_TO_DISK})")
    ok &= abs(r["h_to_disk_mm"] - TRUE_H_TO_DISK) < 0.01

    # the floor is one disk thickness further than the disk's top face
    print(f"h to floor {r['h_to_floor_mm']:.2f} mm (want {TRUE_H_TO_DISK+THICK})")
    ok &= abs(r["h_to_floor_mm"] - (TRUE_H_TO_DISK + THICK)) < 0.01

    # and the lens sits that far above the water surface
    want_above = TRUE_H_TO_DISK + THICK - 560.0
    print(f"lens above water {r['lens_above_water_mm']:+.2f} mm (want {want_above:+.1f})")
    ok &= abs(r["lens_above_water_mm"] - want_above) < 0.01

    # --- vertical field of view must agree with the horizontal one ---------
    vfov = H.fov_deg(f, HH)
    r2 = H.measure(recs, frame_size=(W, HH), hfov_deg=HFOV, vfov_deg=vfov)
    print(f"\nVFOV implied by the same lens: {vfov:.2f} deg, "
          f"f disagreement {r2['f_disagreement_pct']:+.4f}% (want 0)")
    ok &= abs(r2["f_disagreement_pct"]) < 1e-6

    # a wrong VFOV must show up rather than pass quietly
    r3 = H.measure(recs, frame_size=(W, HH), hfov_deg=HFOV, vfov_deg=vfov * 1.1)
    print(f"a VFOV 10% too large is reported as {r3['f_disagreement_pct']:+.1f}% off")
    ok &= r3["f_disagreement_pct"] < -5

    # --- water makes everything look nearer --------------------------------
    # the same disk as r, or the ratio picks up the change of diameter too
    r4 = H.measure(recs, frame_size=(W, HH), diameter_mm=DIAM, thickness_mm=THICK,
                   hfov_deg=HFOV, n_medium=H.WATER_N)
    print(f"\nthrough a flat water surface: h {r4['h_to_disk_mm']:.1f} mm, "
          f"{r4['h_to_disk_mm']/r['h_to_disk_mm']:.3f}x the in-air answer "
          f"(want {H.WATER_N})")
    ok &= abs(r4["h_to_disk_mm"] / r["h_to_disk_mm"] - H.WATER_N) < 1e-9

    # --- the region actually restricts which disks are used ----------------
    cx0 = (W - 1) / 2
    r5 = H.measure(recs, frame_size=(W, HH), hfov_deg=HFOV,
                   region=(cx0 - 100, 0, cx0 + 100, HH))
    print(f"\na 200 px wide region keeps {r5['n']} of {r['n']} disks, "
          f"rho {r5['rho_min']:.3f}..{r5['rho_max']:.3f}")
    ok &= 0 < r5["n"] < r["n"] and r5["rho_max"] < 0.05
    r6 = H.measure(recs, frame_size=(W, HH), hfov_deg=HFOV, region=(0, 0, 10, 10))
    print(f"an empty corner region keeps {r6['n']} and says: {r6.get('note')}")
    ok &= r6["n"] == 0 and "no disks" in (r6.get("note") or "")

    # --- scatter in the disks propagates into the height -------------------
    noisy = fake_records(f, TRUE_H_TO_DISK, spread=0.04)
    r7 = H.measure(noisy, frame_size=(W, HH), hfov_deg=HFOV)
    rel_d = r7["d_sd_pct"] / 100
    rel_h = r7["h_sd_mm"] / r7["h_to_disk_mm"]
    print(f"\ndisk spread {100*rel_d:.2f}% -> height spread {100*rel_h:.2f}% "
          "(h goes as 1/d, so these must match)")
    ok &= abs(rel_d - rel_h) < 1e-9
    print(f"and the mean is better by root-n: sem {r7['h_sem_mm']:.2f} mm "
          f"vs sd {r7['h_sd_mm']:.2f} mm over n={r7['n']}")
    ok &= abs(r7["h_sem_mm"] * math.sqrt(r7["n"]) - r7["h_sd_mm"]) < 1e-9

    # --- non-square pixels: which focal length applies? --------------------
    # There is no single one. But for an equal-area diameter - the geometric
    # mean of two perpendicular widths - the right constant is sqrt(fx*fy),
    # whatever azimuth the disk happens to sit at. That is what makes the
    # conversion well defined, so it is checked rather than assumed.
    fx = H.focal_px(HFOV, W)
    fy = fx * 1.02                       # a 2% non-square grid
    g = H.effective_focal(fx, fy)
    print(f"\nnon-square pixels, fy/fx = 1.02:  sqrt(fx*fy) = {g:.2f}")
    print(f"  {'azimuth':>8}{'f along':>10}{'f across':>10}{'their GM':>11}{'vs ref':>9}")
    worst = 0.0
    for deg in (0, 22.5, 45, 67.5, 90):
        t = math.radians(deg)
        a1 = H.effective_focal(fx, fy, t)
        a2 = H.effective_focal(fx, fy, t + math.pi / 2)
        gm = math.sqrt(a1 * a2)
        worst = max(worst, abs(gm / g - 1))
        print(f"  {deg:>8.1f}{a1:>10.1f}{a2:>10.1f}{gm:>11.2f}{100*(gm/g-1):>+8.4f}%")
    ok &= worst < 1e-3
    print(f"  worst departure {100*worst:.4f}% -> one correct constant for the "
          "equal-area diameter")
    # and it must sit between the two axes, not on either of them
    ok &= fx < g < fy
    print(f"  and it lies between fx {fx:.1f} and fy {fy:.1f}, on neither")

    # --- no field of view, no height, and it says so -----------------------
    r8 = H.measure(recs, frame_size=(W, HH))
    print(f"\nwith no FOV given: h is {r8.get('h_to_disk_mm')}, "
          f"note {r8.get('note')!r}")
    ok &= r8.get("h_to_disk_mm") is None and "field of view" in (r8.get("note") or "")
    print(f"but the scale is still there: {r8['mm_per_px']:.4f} mm/px")
    ok &= r8["mm_per_px"] > 0

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
