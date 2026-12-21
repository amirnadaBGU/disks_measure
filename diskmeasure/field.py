"""The magnification field, normalised against disks that are actually at the centre.

Every disk gives two widths: along the line to the optical centre and across
it. To turn those into a magnification they have to be divided by what the same
disk reads where the lens does nothing - and the honest way to get that number
is to measure it, from disks that really are near the axis, rather than to fit
it as a free parameter that can trade against the curve it is supposed to
calibrate.

The baseline is per clip and never pooled. The camera was hand-held, so the
clips differ in height by about 5% - four times the whole distortion signal.
A baseline borrowed from another clip would bury the effect it is meant to
reveal.

**Why one baseline and not two.** It is tempting to take separate radial and
tangential baselines, to absorb non-square pixels. It does not work. At the
centre there is no distortion, so M_rad = M_tan = 1 and the two are the same
number; and averaging over azimuth does not split them either, because with
fy/fx = 1+e,

    <d_radial> = A(1 + e/2)        <d_tangential> = A(1 + e/2)

- the *same* factor. Two baselines would measure one number twice and, since
the azimuths in the central region are never uniform, would bake the shape of
the camera's path into the normalisation.

Non-square pixels have to enter where they actually live. Write s = sin(theta),
c = cos(theta) for the disk's azimuth:

    d_radial     = A M_rad(rho) (1 + e s^2)
    d_tangential = A M_tan(rho) (1 + e c^2)

Take the log of the product and of the ratio, and the two effects come apart:

    SIZE   u = 1/2 log(d_rad d_tan) = log A + log sqrt(M_rad M_tan)
    SHAPE  v =     log(d_rad/d_tan) = log(M_rad/M_tan) - e cos(2 theta)

The size is *immune* to the pixel aspect - it contributes (1+e) whatever the
azimuth, and that is absorbed by the per-clip constant. The aspect survives only
in the shape, tagged by cos(2 theta), which no function of rho can imitate. That
orthogonality is what makes it measurable at all, where a regression on powers
of rho alone was hopeless: rho and rho^2 are 97% correlated, cos(2 theta) and
rho are not correlated at all.

And the model then predicts the same thing twice. With g = 1 + k1 rho^2,

    log sqrt(M_rad M_tan) ~ 2 k1 rho^2       (size)
    log (M_rad / M_tan)   ~ 2 k1 rho^2       (shape)

Two independent halves of the same data, one coefficient. If they disagree,
something outside the model is present - and the disk's own thickness is the
first suspect, since a visible side wall adds a term linear in rho to the radial
width alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import store

BASELINE_RHO = 0.20      # disks this close to the axis define "no distortion"
MIN_BASELINE = 3         # fewer than this and the group has no usable reference
MIN_FIT = 6              # below this there is nothing worth fitting


@dataclass
class Disk:
    position: str
    clip: str
    name: str
    rho: float
    azimuth: float          # radians, from the +x axis
    d_rad: float
    d_tan: float
    status: str
    edited: bool

    def key(self, group_by: str = "position") -> str:
        """What counts as one camera setup: a whole category, or one clip.

        Grouping by position pools the clips of a category, the way the coverage
        map shows them. That is what you usually want once the data is
        hand-picked, because a single clip often has too few accepted disks near
        the axis to define a baseline at all. It costs something: clips of the
        same position differ in camera height by one to two percent, and that
        goes straight into the scatter. The fit reports the spread so the price
        is visible rather than assumed.
        """
        return self.position if group_by == "position" else f"{self.position}/{self.clip}"


def collect(out_root, positions: Optional[Sequence[str]] = None,
            accepted_only: bool = False, max_rho: float = 1.1,
            include_experiments: bool = False) -> List[Disk]:
    """Every usable disk. Experiment copies are excluded unless asked for.

    A set made by ``disk.py pair`` holds the *same frames* as the set it was
    copied from, so counting all three would enter each of those disks three
    times and quietly weight the fit towards one position.
    """
    out: List[Disk] = []
    for pos, clip, _, meta in store.iter_sets(out_root):
        if positions and pos not in positions:
            continue
        if meta.get("experiment") and not include_experiments and not positions:
            continue
        for r in meta.get("frames", []):
            if r.get("status") == store.REJECTED:
                continue
            if accepted_only and r.get("status") != store.ACCEPTED:
                continue
            dr, dt, rho = r.get("d_radial_px"), r.get("d_tangential_px"), r.get("rho")
            if not dr or not dt or rho is None or rho > max_rho:
                continue
            out.append(Disk(pos, clip, r["name"], float(rho),
                            math.radians(float(r.get("azimuth_deg") or 0.0)),
                            float(dr), float(dt),
                            r.get("status", store.PENDING), bool(r.get("edited"))))
    return out


@dataclass
class FieldFit:
    k1: float
    k1_se: float
    eps: float               # fy/fx - 1, from the cos(2 azimuth) term
    eps_se: float
    eta: float               # a rotated anisotropy axis; should be zero
    eta_se: float
    k1_size: float           # the same coefficient from the size half alone
    k1_size_se: float
    k1_shape: float          # and from the shape half alone
    k1_shape_se: float
    baselines: Dict[str, float]
    baseline_n: Dict[str, int]
    baseline_rho_used: Dict[str, float]
    clip_spread_pct: Dict[str, float]     # how much the pooled clips disagree
    group_by: str
    n: int
    rms_pct: float
    held_out_pct: Dict[str, float] = dc_field(default_factory=dict)
    first_harmonic: float = float("nan")   # principal-point diagnostic

    def m_rad(self, rho):
        return 1 + 3 * self.k1 * np.asarray(rho, float) ** 2

    def m_tan(self, rho):
        return 1 + self.k1 * np.asarray(rho, float) ** 2


def baselines(disks: List[Disk], max_rho: float = BASELINE_RHO,
              group_by: str = "position", expand: bool = True) -> tuple:
    """Per group, the geometric-mean width of the disks nearest the axis.

    The geometric mean rather than either axis alone, because it is the
    combination the pixel aspect cannot reach.

    Hand-tagged data rarely lands where you would like it, so if a group has
    fewer than ``MIN_BASELINE`` disks inside ``max_rho`` the radius is widened
    until it does. That is not cheating: the fit's refinement pass divides out
    the magnification the baseline disks themselves carry, using the radius
    actually used. But a baseline taken at rho 0.4 rests on the model far more
    than one taken at rho 0.1, so the radius used is reported per group.
    """
    per: Dict[str, list] = {}
    for d in disks:
        per.setdefault(d.key(group_by), []).append((d.rho, math.sqrt(d.d_rad * d.d_tan)))
    A: Dict[str, float] = {}
    n: Dict[str, int] = {}
    used: Dict[str, float] = {}
    mean_rho2: Dict[str, float] = {}
    for k, v in per.items():
        v.sort()
        r = max_rho
        if expand and sum(1 for x in v if x[0] <= r) < MIN_BASELINE:
            if len(v) < MIN_BASELINE:
                n[k] = len(v)
                continue
            r = v[MIN_BASELINE - 1][0]          # widen to just include enough
        sel = [x for x in v if x[0] <= r]
        if len(sel) < MIN_BASELINE:
            n[k] = len(sel)
            continue
        A[k] = float(np.median([x[1] for x in sel]))
        n[k] = len(sel)
        used[k] = r
        mean_rho2[k] = float(np.mean([x[0] ** 2 for x in sel]))
    return A, n, used, mean_rho2


def _design(disks, A, harmonics: bool, group_by: str = "position"):
    """Stack the size rows and the shape rows into one linear system."""
    rows, y = [], []
    for d in disks:
        if d.key(group_by) not in A:
            continue
        rho2 = d.rho ** 2
        c2, s2 = math.cos(2 * d.azimuth), math.sin(2 * d.azimuth)
        c1, s1 = math.cos(d.azimuth), math.sin(d.azimuth)
        # size: immune to the pixel aspect, so zeros in those columns
        u = 0.5 * math.log(d.d_rad * d.d_tan) - math.log(A[d.key(group_by)])
        r = [2 * rho2, 0.0, 0.0]
        if harmonics:
            r += [0.0, 0.0]
        rows.append(r); y.append(u)
        # shape: carries the lens and the aspect together
        v = math.log(d.d_rad / d.d_tan)
        r = [2 * rho2, -c2, -s2]
        if harmonics:
            r += [c1, s1]
        rows.append(r); y.append(v)
    return np.array(rows), np.array(y)


def _lstsq(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(res @ res) / dof
    try:
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    return b, se, res


def fit(disks: List[Disk], baseline_rho: float = BASELINE_RHO,
        harmonics: bool = True, refine: bool = True,
        group_by: str = "position") -> Optional[FieldFit]:
    """Fit k1 and the pixel aspect together, and report each half separately."""
    A, nb, used, mean_rho2 = baselines(disks, baseline_rho, group_by)
    if not A:
        return None
    usable = [d for d in disks if d.key(group_by) in A]
    # Each disk gives two rows, so six of them already outnumber the five
    # parameters. The fit will be poor and its standard errors will say so,
    # which is more useful than refusing to answer while someone is tagging.
    if len(usable) < MIN_FIT:
        return None

    X, y = _design(usable, A, harmonics, group_by)
    b, se, res = _lstsq(X, y)

    if refine:
        # The baseline disks are not exactly at rho = 0, so they carry a little
        # of the very magnification being measured. One pass removes it, using
        # the radius each group's baseline actually came from.
        A = {k: v / math.exp(2 * b[0] * mean_rho2[k]) for k, v in A.items()}
        X, y = _design(usable, A, harmonics, group_by)
        b, se, res = _lstsq(X, y)

    # When clips are pooled, how much do they disagree? That disagreement is
    # camera height, and pooling pays for it in scatter.
    spread: Dict[str, float] = {}
    if group_by == "position":
        for g in A:
            per_clip, _, _, _ = baselines([d for d in usable if d.position == g],
                                          baseline_rho, "clip")
            v = list(per_clip.values())
            if len(v) > 1:
                spread[g] = 100 * (max(v) / min(v) - 1)

    # each half on its own, as a consistency check the model must pass
    half = {}
    for which, sl in (("size", slice(0, None, 2)), ("shape", slice(1, None, 2))):
        Xi, yi = X[sl], y[sl]
        keep = [0] if which == "size" else list(range(X.shape[1]))
        bi, sei, _ = _lstsq(Xi[:, keep], yi)
        half[which] = (float(bi[0]), float(sei[0]))

    return FieldFit(
        k1=float(b[0]), k1_se=float(se[0]),
        eps=float(b[1]), eps_se=float(se[1]),
        eta=float(b[2]), eta_se=float(se[2]),
        k1_size=half["size"][0], k1_size_se=half["size"][1],
        k1_shape=half["shape"][0], k1_shape_se=half["shape"][1],
        baselines=A, baseline_n=nb, baseline_rho_used=used,
        clip_spread_pct=spread, group_by=group_by, n=len(usable),
        rms_pct=100 * float(np.sqrt(np.mean(res ** 2))),
        first_harmonic=(100 * float(math.hypot(b[3], b[4])) if harmonics else float("nan")),
    )


def leave_one_clip_out(disks: List[Disk], **kw) -> Dict[str, float]:
    """Fit on the other clips, test on this one. Its own baseline is kept."""
    out: Dict[str, float] = {}
    keys = sorted({d.key(kw.get("group_by", "position")) for d in disks})
    gb = kw.get("group_by", "position")
    for k in keys:
        train = [d for d in disks if d.key(gb) != k]
        held = [d for d in disks if d.key(gb) == k]
        if len({d.key(gb) for d in train}) < 2 or len(held) < 5:
            continue
        f = fit(train, **kw)
        A, _, _, _ = baselines(held, kw.get("baseline_rho", BASELINE_RHO), gb)
        if f is None or k not in A:
            continue
        r = []
        for d in held:
            rho2 = d.rho ** 2
            pr = math.log(A[k]) + math.log(1 + 3 * f.k1 * rho2) \
                - f.eps * math.cos(2 * d.azimuth) / 2
            pt = math.log(A[k]) + math.log(1 + f.k1 * rho2) \
                + f.eps * math.cos(2 * d.azimuth) / 2
            r += [math.log(d.d_rad) - pr, math.log(d.d_tan) - pt]
        out[k] = 100 * float(np.sqrt(np.mean(np.array(r) ** 2)))
    return out


def points(disks: List[Disk], A: Dict[str, float], eps: float = 0.0,
           group_by: str = "position") -> List[dict]:
    """Each disk as a normalised pair, ready to plot.

    ``eps`` optionally removes the fitted pixel aspect, which otherwise spreads
    the two clouds by a fixed amount that has nothing to do with the lens.
    """
    out = []
    for d in disks:
        if d.key(group_by) not in A:
            continue
        k = d.key(group_by)
        c2 = math.cos(2 * d.azimuth)
        out.append({
            "position": d.position, "clip": d.clip, "name": d.name,
            "rho": d.rho, "azimuth_deg": math.degrees(d.azimuth),
            "y_rad": d.d_rad / A[k] / (1 - eps * c2 / 2),
            "y_tan": d.d_tan / A[k] / (1 + eps * c2 / 2),
            "status": d.status, "edited": d.edited,
        })
    return out
