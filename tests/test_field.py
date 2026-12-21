"""Inject a known lens and a known pixel aspect; check both come back out.

The field fit claims to do something delicate: separate a lens (a function of
rho, the same in every direction) from non-square pixels (a function of
azimuth, the same at every radius) using data where both are present at once
and neither is labelled. If that separation is subtly wrong - a sign, a factor
of two, an aspect leaking into the lens - the fit will still converge and still
report tidy standard errors, and nothing downstream would notice.

So a synthetic camera is built with both effects set by hand, and asked for
them back. The per-clip baselines are also scrambled, because in the real data
the camera was hand-held and the clips differ by about 5%; a fit that only
works when the clips agree would be useless.

Run:  python -m tests.test_field
"""
from __future__ import annotations

import math

import numpy as np

from diskmeasure import field as FD

K1_TRUE = -0.040          # the lens
EPS_TRUE = -0.009         # fy/fx - 1
NOISE = 0.010             # 1% per width, about what the real rim fits show


def make(seed=11, n_clips=6, per_clip=70, k1=K1_TRUE, eps=EPS_TRUE, noise=NOISE):
    rng = np.random.default_rng(seed)
    disks = []
    for c in range(n_clips):
        A = 320.0 * (1 + rng.normal(0, 0.03))      # this clip's own camera height
        # every clip must reach the centre, or it has no baseline
        rho = np.concatenate([rng.uniform(0.02, 0.20, 10),
                              rng.uniform(0.02, 0.70, per_clip - 10)])
        az = rng.uniform(-math.pi, math.pi, len(rho))
        for r, a in zip(rho, az):
            m_rad = 1 + 3 * k1 * r * r
            m_tan = 1 + k1 * r * r
            dr = A * m_rad * (1 + eps * math.sin(a) ** 2) * (1 + rng.normal(0, noise))
            dt = A * m_tan * (1 + eps * math.cos(a) ** 2) * (1 + rng.normal(0, noise))
            disks.append(FD.Disk(f"pos{c}", f"clip{c}", f"f{len(disks):04d}",
                                 float(r), float(a), float(dr), float(dt),
                                 "accepted", False))
    return disks


def main():
    ok = True
    disks = make()
    print(f"{len(disks)} synthetic disks, {len({d.key('clip') for d in disks})} clips")
    print(f"truth: k1 = {K1_TRUE:+.5f}, fy/fx - 1 = {EPS_TRUE:+.5f}, "
          f"{100*NOISE:.0f}% noise per width\n")

    f = FD.fit(disks)
    print(f"k1        {f.k1:+.5f} +- {f.k1_se:.5f}   "
          f"({(f.k1-K1_TRUE)/f.k1_se:+.1f} se from the truth)")
    print(f"fy/fx - 1 {f.eps:+.5f} +- {f.eps_se:.5f}   "
          f"({(f.eps-EPS_TRUE)/f.eps_se:+.1f} se from the truth)")
    print(f"eta       {f.eta:+.5f} +- {f.eta_se:.5f}   (should be 0)")
    ok &= abs(f.k1 - K1_TRUE) < 3 * f.k1_se
    ok &= abs(f.eps - EPS_TRUE) < 3 * f.eps_se
    ok &= abs(f.eta) < 3 * f.eta_se

    # the curve is what gets used, not the coefficient
    rho = np.linspace(0.05, 0.7, 20)
    err = max(np.abs(f.m_rad(rho) - (1 + 3 * K1_TRUE * rho ** 2)).max(),
              np.abs(f.m_tan(rho) - (1 + K1_TRUE * rho ** 2)).max())
    print(f"worst curve error over rho 0.05-0.7: {100*err:.3f}%")
    ok &= err < 0.005

    print(f"\nthe two halves, which must agree:")
    print(f"  from size  {f.k1_size:+.5f} +- {f.k1_size_se:.5f}")
    print(f"  from shape {f.k1_shape:+.5f} +- {f.k1_shape_se:.5f}")
    d = abs(f.k1_size - f.k1_shape) / math.hypot(f.k1_size_se, f.k1_shape_se)
    print(f"  {d:.1f} sigma apart")
    ok &= d < 3

    # the aspect must not leak into the lens, and the lens must not leak out
    print("\nno crosstalk: change one truth, the other estimate must not move")
    base = FD.fit(make(seed=5, eps=0.0))
    more = FD.fit(make(seed=5, eps=-0.03))
    print(f"  eps 0.000 -> -0.030 : recovered {base.eps:+.5f} -> {more.eps:+.5f}"
          f"   k1 stayed {base.k1:+.5f} -> {more.k1:+.5f}")
    ok &= abs(more.eps - (-0.03)) < 3 * more.eps_se
    ok &= abs(more.k1 - base.k1) < 3 * math.hypot(base.k1_se, more.k1_se)

    flat = FD.fit(make(seed=9, k1=0.0, eps=0.0))
    print(f"\nan undistorted camera with square pixels: k1 {flat.k1:+.5f} "
          f"+- {flat.k1_se:.5f}, eps {flat.eps:+.5f} +- {flat.eps_se:.5f}")
    ok &= abs(flat.k1) < 3 * flat.k1_se and abs(flat.eps) < 3 * flat.eps_se

    # A group with nothing near the axis must not be silently normalised
    # against somebody else's camera height. It is kept, but its baseline
    # radius is widened, and the widening has to be reported - a baseline taken
    # at rho 0.4 leans on the model in a way one at rho 0.1 does not.
    d2 = [d for d in make(seed=3) if not (d.position == "pos0" and d.rho < 0.25)]
    f2 = FD.fit(d2)
    used = f2.baseline_rho_used.get("pos0")
    print(f"\na group with no central disks: baseline widened to "
          f"{used:.2f} (default {FD.BASELINE_RHO}), k1 still {f2.k1:+.5f}")
    ok &= used is not None and used > FD.BASELINE_RHO
    ok &= all(v <= FD.BASELINE_RHO + 1e-9
              for k, v in f2.baseline_rho_used.items() if k != "pos0")
    bias = np.abs(f2.m_rad(rho) - (1 + 3 * K1_TRUE * rho ** 2)).max()
    print(f"  the widening costs {100*bias:.2f}% on the radial curve "
          "(first-order correction, so not free)")
    ok &= bias < 0.01

    # Here every clip is its own position, so the two groupings describe the
    # same partition and must agree exactly. If they do not, the key is wrong.
    d3 = make(seed=13)
    fp, fc = FD.fit(d3, group_by="position"), FD.fit(d3, group_by="clip")
    print(f"group by position {fp.k1:+.5f}, by clip {fc.k1:+.5f} "
          f"(one clip per position, so these must match)")
    ok &= abs(fp.k1 - fc.k1) < 1e-9

    ho = FD.leave_one_clip_out(make(seed=7))
    print(f"\nleave-one-clip-out mean {np.mean(list(ho.values())):.3f}% "
          f"(noise floor is {100*NOISE:.1f}%)")
    ok &= np.mean(list(ho.values())) < 100 * NOISE * 1.6

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
