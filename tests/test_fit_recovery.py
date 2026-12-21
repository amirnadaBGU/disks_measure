"""Put a known lens in, and check the same lens comes out.

The fit has to do two things at once: find the shape of the magnification
field, and give every clip its own scale because the camera was not held at
the same height twice. Those two can trade against each other - a field that
grows with rho looks a lot like a clip that was filmed slightly lower - so the
question is not whether the fit converges but whether it converges to the
right answer when the truth is known.

The truth used here is a radial distortion g = 1 + k1 rho^2 + k2 rho^4, which
under a radial stretch gives M_tan = g across the radius and M_rad = 1 + 3 k1
rho^2 + 5 k2 rho^4 along it. Five clips are simulated at deliberately
different heights, each sweeping its own stretch of rho, with rim noise on
every measurement.

Run:  python -m tests.test_fit_recovery
"""
from __future__ import annotations

import numpy as np

from diskmeasure import fit as F
from diskmeasure import store

K1_TRUE, K2_TRUE = -0.030, 0.010
DIAM_MM = 50.0
NOISE_PCT = 0.4


def make(seed=7, n_clips=5, per_clip=25, noise_pct=NOISE_PCT):
    rng = np.random.default_rng(seed)
    samples = []
    # each clip its own height, so its own pixel scale: the nuisance parameter
    scales = 320 * (1 + rng.normal(0, 0.03, n_clips))
    for c in range(n_clips):
        lo = rng.uniform(0.0, 0.35)
        rho = np.sort(rng.uniform(lo, lo + rng.uniform(0.35, 0.6), per_clip))
        mr, mt = F.m_physical(rho, (K1_TRUE, K2_TRUE))
        for i, r in enumerate(rho):
            dr = scales[c] * mr[i] * (1 + rng.normal(0, noise_pct / 100))
            dt = scales[c] * mt[i] * (1 + rng.normal(0, noise_pct / 100))
            samples.append(F.Sample("pos%d" % c, "clip%d" % c, "f%03d" % i,
                                    float(r), float(dr), float(dt),
                                    max(dr, dt) / min(dr, dt), store.ACCEPTED,
                                    False, 560.0, DIAM_MM))
    return samples, scales


def main():
    ok = True
    samples, scales = make()
    print(f"{len(samples)} synthetic disks, {len({s.key for s in samples})} clips, "
          f"true k1={K1_TRUE:+.4f} k2={K2_TRUE:+.4f}, {NOISE_PCT}% rim noise\n")

    res = F.fit(samples, "physical")
    print(f"recovered  k1={res.beta[0]:+.4f}+-{res.se[0]:.4f}  "
          f"k2={res.beta[1]:+.4f}+-{res.se[1]:.4f}   rms {res.rms_pct:.3f}%")
    print(f"flat model rms {F.flat_rms(samples):.3f}%")

    # what matters is not the coefficients but the curve they draw
    rho = np.linspace(0.05, 0.85, 33)
    mr_t, mt_t = F.m_physical(rho, (K1_TRUE, K2_TRUE))
    mr_f, mt_f = res.m(rho)
    err_r = 100 * np.abs(mr_f - mr_t).max()
    err_t = 100 * np.abs(mt_f - mt_t).max()
    print(f"worst curve error over rho 0.05..0.85: radial {err_r:.3f}%, "
          f"tangential {err_t:.3f}%")
    ok &= err_r < 0.5 and err_t < 0.5

    # the per-clip scales must come back too, up to one overall factor: the
    # field and the scales are only ever identified together
    got = np.array([res.scale[f"pos{c}/clip{c}"] for c in range(len(scales))])
    rel = got / scales
    rel /= rel.mean()
    print(f"per-clip scales recovered to {100 * np.abs(rel - 1).max():.3f}% "
          "(after removing the common factor)")
    ok &= np.abs(rel - 1).max() < 0.01

    # the free model has two extra parameters and the truth is physical, so it
    # must not fit appreciably better - if it did, the constraint would be wrong
    free = F.fit(samples, "free")
    print(f"\nfree model rms {free.rms_pct:.3f}% vs physical {res.rms_pct:.3f}% "
          "(should be close: the truth really is a radial distortion)")
    ok &= free.rms_pct > res.rms_pct * 0.9

    # and a flat lens must yield a flat field, or the fit invents distortion
    flat_samples, _ = make(seed=3)
    for s in flat_samples:
        m = 320.0
        s.d_radial = s.d_tangential = m
    flat = F.fit(flat_samples, "physical")
    span = 100 * abs(float(flat.m(0.8)[0]) - 1)
    print(f"undistorted input -> field departs from 1 by {span:.4f}% at rho 0.8 "
          "(want ~0)")
    ok &= span < 0.05

    # held-out clips: the shape is a property of the lens, not of one clip
    held = F.leave_one_clip_out(samples, "physical")
    mean_held = sum(held.values()) / len(held)
    print(f"leave-one-clip-out mean {mean_held:.3f}% vs in-sample "
          f"{res.rms_pct:.3f}% and flat {F.flat_rms(samples):.3f}%")
    ok &= mean_held < F.flat_rms(samples)

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
