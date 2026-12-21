"""Turn the reviewed disks into a magnification field, and into h.

The reason this works at all is a piece of geometry worth stating plainly.
Point a pinhole camera straight down at a flat floor and the map from floor to
image is a *pure uniform scale* f/h: every point of the floor is the same
distance h away, so a 50 mm disk projects to the same number of pixels wherever
it lands in the frame. Under an ideal lens the measurement would be flat in
rho. It is not - and whatever slope is left is the lens, because the disk is
one rigid object that never changed size.

That is what no fish could give. A fish supplies one direction at a time, its
own length is unknown, and its posture moves while it swims; the disk supplies
both directions at once, at a known size, from a body that cannot bend.

The model, with one nuisance scale per clip:

    d_radial(clip, frame)     = A_clip * M_rad(rho)
    d_tangential(clip, frame) = A_clip * M_tan(rho)

A_clip = f * D / h_clip absorbs everything constant within a clip - the focal
length, the camera height, the refraction at the surface - so no clip is
compared against another in absolute terms, only in shape. M_rad(0) = M_tan(0)
= 1 by construction, which is what makes the fish correction independent of
ever knowing f or h.

Two models are fitted:

physical  a radial distortion r' = r*g(r), g = 1 + k1*rho^2 + k2*rho^4.
          Stretching a picture radially sets both directions at once: across
          the radius the magnification is g itself, along it the derivative
          d(r g)/dr = 1 + 3 k1 rho^2 + 5 k2 rho^4. Two parameters, both curves.
free      M_rad and M_tan each with their own two coefficients, so four. It
          cannot fit worse; if it fits *much* better, the shape is not a radial
          distortion and something else (tilt, a moving camera) is in the data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import store


@dataclass
class Sample:
    """One reviewed disk: where it sat, and how wide it read in each direction."""
    position: str
    clip: str
    name: str
    rho: float
    d_radial: float
    d_tangential: float
    axis_ratio: float
    status: str
    edited: bool
    water_level_mm: Optional[float]
    diameter_mm: float

    @property
    def key(self) -> str:
        return f"{self.position}/{self.clip}"


def collect(out_root, statuses: Sequence[str] = (store.ACCEPTED,),
            max_ratio: Optional[float] = None,
            min_fill: Optional[float] = None) -> List[Sample]:
    """Every reviewed frame as a Sample, filtered by verdict and fit sanity."""
    out: List[Sample] = []
    for pos, clip, _, meta in store.iter_sets(out_root):
        for r in meta.get("frames", []):
            if statuses and r.get("status") not in statuses:
                continue
            if max_ratio and (r.get("axis_ratio") or 0) > max_ratio:
                continue
            if min_fill is not None and (r.get("fit_fill") or 0) < min_fill:
                continue
            dr, dt = r.get("d_radial_px"), r.get("d_tangential_px")
            if not dr or not dt or not np.isfinite(dr) or not np.isfinite(dt):
                continue
            out.append(Sample(pos, clip, r["name"], float(r["rho"]),
                              float(dr), float(dt), float(r.get("axis_ratio") or 0),
                              r.get("status", store.PENDING),
                              bool(r.get("edited")),
                              meta.get("water_level_mm"),
                              float(meta.get("diameter_mm") or 43.6)))
    return out


# --- the two magnification models ------------------------------------------

def m_physical(rho, beta):
    """(M_rad, M_tan) for a radial distortion with g = 1 + k1 rho^2 + k2 rho^4."""
    k1, k2 = beta
    r2 = np.asarray(rho, float) ** 2
    r4 = r2 ** 2
    return 1 + 3 * k1 * r2 + 5 * k2 * r4, 1 + k1 * r2 + k2 * r4


def m_free(rho, beta):
    """(M_rad, M_tan) with the two curves free of each other."""
    a1, a2, b1, b2 = beta
    r2 = np.asarray(rho, float) ** 2
    r4 = r2 ** 2
    return 1 + a1 * r2 + a2 * r4, 1 + b1 * r2 + b2 * r4


MODELS = {"physical": (m_physical, 2, ("k1", "k2")),
          "free": (m_free, 4, ("a1", "a2", "b1", "b2"))}


@dataclass
class FitResult:
    model: str
    beta: np.ndarray
    se: np.ndarray
    names: Sequence[str]
    scale: Dict[str, float]          # A_clip: px per disk diameter at rho = 0
    n: int
    n_clips: int
    rms_pct: float                   # robust residual scatter, per measurement
    rho_range: tuple
    samples: List[Sample] = field(default_factory=list)
    plain_rms_pct: float = float("nan")   # the same including the bad fits

    def m(self, rho, phi_deg=None):
        """The magnification at rho, along a direction phi from the radius.

        With no direction given, both curves come back. With one, the thesis
        ellipse sqrt(M_rad^2 cos^2 phi + M_tan^2 sin^2 phi).
        """
        fn = MODELS[self.model][0]
        mr, mt = fn(np.asarray(rho, float), self.beta)
        if phi_deg is None:
            return mr, mt
        p = np.radians(np.asarray(phi_deg, float))
        return np.sqrt((mr * np.cos(p)) ** 2 + (mt * np.sin(p)) ** 2)


def _profile_scales(samples, mr, mt, robust: bool = True) -> Dict[str, float]:
    """The best A for each clip given the curves: solved and substituted back.

    Because it is closed form, the search only ever moves the shape
    parameters, and one clip's camera height can never leak into the field.

    The robust version takes the *median* of the scale each measurement implies
    rather than the least-squares mean. One catastrophic rim fit is enough to
    drag a whole clip's scale, and a wrong scale then shows up as curvature -
    the field would inherit the very failure it is meant to be immune to.
    """
    per: Dict[str, list] = {}
    for i, s in enumerate(samples):
        per.setdefault(s.key, []).extend((s.d_radial / mr[i], s.d_tangential / mt[i]))
    if robust:
        return {k: float(np.median(v)) for k, v in per.items()}
    num: Dict[str, float] = {}
    den: Dict[str, float] = {}
    for i, s in enumerate(samples):
        num[s.key] = num.get(s.key, 0.0) + mr[i] * s.d_radial + mt[i] * s.d_tangential
        den[s.key] = den.get(s.key, 0.0) + mr[i] ** 2 + mt[i] ** 2
    return {k: (num[k] / den[k] if den[k] else float("nan")) for k in num}


def _residuals(beta, samples, rho, dr, dt, fn, robust=True):
    mr, mt = fn(rho, beta)
    scales = _profile_scales(samples, mr, mt, robust)
    a = np.array([scales[s.key] for s in samples])
    # relative residuals: a 1% error is worth the same at every disk size
    return np.concatenate([(dr - a * mr) / (a * mr), (dt - a * mt) / (a * mt)])


def fit(samples: List[Sample], model: str = "physical",
        robust: bool = True, f_scale: float = 0.01) -> FitResult:
    """Joint fit of the magnification curves with one free scale per clip.

    Robust by default, and not as a matter of taste. A rim fit fails in one
    direction: it catches a shadow or a ripple and reads the disk far too
    small, or it grabs a neighbouring dark patch and reads it far too large.
    Those frames are not 1% wrong, they are 20% wrong, and under a plain least
    squares a handful of them outweigh six hundred good ones. ``f_scale`` is
    the size of a residual still treated as ordinary noise - 1% by default,
    which is about the frame-to-frame scatter of a clean fit.

    Robustness is a stopgap for review, not a replacement for it: it stops the
    bad frames from bending the curve, but only a person looking at the crop
    can say which frames those are.
    """
    from scipy.optimize import least_squares

    if len(samples) < 6:
        raise ValueError(f"only {len(samples)} reviewed frames - not enough to fit")
    fn, npar, names = MODELS[model]
    rho = np.array([s.rho for s in samples])
    dr = np.array([s.d_radial for s in samples])
    dt = np.array([s.d_tangential for s in samples])

    kw = ({"loss": "soft_l1", "f_scale": f_scale, "method": "trf",
           "x_scale": np.full(npar, 0.05)} if robust else {"method": "lm"})
    sol = least_squares(_residuals, np.zeros(npar),
                        args=(samples, rho, dr, dt, fn, robust),
                        xtol=1e-14, ftol=1e-14, **kw)
    res = sol.fun
    n_clips = len({s.key for s in samples})
    dof = max(len(res) - npar - n_clips, 1)
    # the spread that matters is the one the bad frames do not set: a robust
    # sigma from the median absolute residual, and the plain rms beside it so
    # the gap between them says how much of the data is junk
    mad = float(np.median(np.abs(res - np.median(res))))
    sigma = 1.4826 * mad if robust else math.sqrt(float(res @ res) / dof)
    s2 = sigma ** 2 * len(res) / dof
    try:
        cov = s2 * np.linalg.inv(sol.jac.T @ sol.jac)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(npar, np.nan)

    mr, mt = fn(rho, sol.x)
    out = FitResult(model, sol.x, se, names,
                    _profile_scales(samples, mr, mt, robust), len(samples),
                    n_clips, 100 * sigma,
                    (float(rho.min()), float(rho.max())), samples)
    out.plain_rms_pct = 100 * math.sqrt(float(res @ res) / dof)
    return out


def compare(samples: List[Sample], robust: bool = True) -> Dict[str, FitResult]:
    return {name: fit(samples, name, robust) for name in MODELS}


def leave_one_clip_out(samples: List[Sample], model: str = "physical",
                       robust: bool = True) -> Dict[str, float]:
    """Held-out RMS per clip: does a curve fitted elsewhere describe this clip?

    A distortion field is a property of the lens, so a fit that only works on
    the clips it was trained on is describing camera motion, not optics. The
    held-out clip keeps its own scale - what is tested is the shape.
    """
    out: Dict[str, float] = {}
    for k in sorted({s.key for s in samples}):
        train = [s for s in samples if s.key != k]
        held = [s for s in samples if s.key == k]
        if len({s.key for s in train}) < 2 or len(held) < 3:
            continue
        f = fit(train, model, robust)
        fn = MODELS[model][0]
        rho = np.array([s.rho for s in held])
        mr, mt = fn(rho, f.beta)
        a = _profile_scales(held, mr, mt, robust)[k]
        dr = np.array([s.d_radial for s in held])
        dt = np.array([s.d_tangential for s in held])
        r = np.concatenate([(dr - a * mr) / (a * mr), (dt - a * mt) / (a * mt)])
        out[k] = 100 * (1.4826 * float(np.median(np.abs(r - np.median(r))))
                        if robust else float(np.sqrt(np.mean(r ** 2))))
    return out


def flat_rms(samples: List[Sample], robust: bool = True) -> float:
    """The same scatter if the field were assumed flat: the null to beat."""
    rho = np.array([s.rho for s in samples])
    ones = np.ones_like(rho)
    scales = _profile_scales(samples, ones, ones, robust)
    a = np.array([scales[s.key] for s in samples])
    dr = np.array([s.d_radial for s in samples])
    dt = np.array([s.d_tangential for s in samples])
    r = np.concatenate([(dr - a) / a, (dt - a) / a])
    if robust:
        return 100 * 1.4826 * float(np.median(np.abs(r - np.median(r))))
    return 100 * float(np.sqrt(np.mean(r ** 2)))


# --- from the fitted scales to a distance ----------------------------------

def scale_mm_per_px(result: FitResult) -> Dict[str, float]:
    """mm per pixel at the optical centre, per clip: D / A_clip."""
    diam = {s.key: s.diameter_mm for s in result.samples}
    return {k: diam.get(k, 50.0) / a
            for k, a in result.scale.items() if a and np.isfinite(a)}


def height_from_focal(result: FitResult, f_px: float) -> Dict[str, float]:
    """h = f_px * mm_per_px: the lens-to-floor distance implied by a focal length.

    The disk fixes the product f/h and nothing more - one clip cannot tell a
    long lens far away from a short one close up. Supply f_px (from the camera
    intrinsics or the field of view) and this returns h; it is a conversion,
    not an independent measurement.
    """
    return {k: f_px * mm for k, mm in scale_mm_per_px(result).items()}


def focal_from_heights(result: FitResult, heights: Dict[str, float]) -> Dict[str, float]:
    """The reverse: what f_px each clip implies if its h is known."""
    mm = scale_mm_per_px(result)
    return {k: heights[k] / v for k, v in mm.items() if heights.get(k)}


def height_from_depth_step(result: FitResult, depths: Dict[str, float]) -> Optional[dict]:
    """h from the floor being deeper at the centre than at the corners.

    If the camera holds one height above the *water surface*, then the floor
    step between centre and corners changes h by exactly that step, and the
    ratio of the two scales gives h with no focal length at all:

        mm_per_px(deep) / mm_per_px(shallow) = h_deep / h_shallow

    A 10 mm step on a ~500 mm distance is a 2% effect, so this only means
    anything if the clips within each group agree to well under 2%. The spread
    inside each group is returned so that can be judged rather than assumed.
    """
    mm = scale_mm_per_px(result)
    groups: Dict[float, List[float]] = {}
    for k, v in mm.items():
        d = depths.get(k)
        if d:
            groups.setdefault(round(float(d), 1), []).append(v)
    if len(groups) < 2:
        return None
    ordered = sorted(groups.items())
    d_lo, v_lo = ordered[0]
    d_hi, v_hi = ordered[-1]
    step = d_hi - d_lo
    if step <= 0:
        return None
    m_lo, m_hi = float(np.mean(v_lo)), float(np.mean(v_hi))
    ratio = m_hi / m_lo                       # deeper floor -> larger mm/px
    spread = max(float(np.std(v_lo) / m_lo) if len(v_lo) > 1 else 0.0,
                 float(np.std(v_hi) / m_hi) if len(v_hi) > 1 else 0.0)
    h = step * ratio / (ratio - 1) if ratio > 1 else float("nan")
    return {"step_mm": step, "ratio": ratio, "h_shallow_mm": h,
            "h_deep_mm": h + step, "within_group_spread_pct": 100 * spread,
            "effect_pct": 100 * (ratio - 1),
            "groups": {d: len(v) for d, v in groups.items()}}
