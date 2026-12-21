#!/usr/bin/env python3
"""How far apart the two models are, as a function of where you are in the frame.

    python poly_vs_fov.py

The two models disagree about the scale by a constant, and then disagree again
by an amount that depends on where in the frame the object sits. The constant
part is invisible to anything that fits a coefficient afterwards - it is
absorbed. The position-dependent part is not, and it is the only part that can
hurt a length measurement.

This separates them. The reference line is not 1: it is f_FOV / f_POLY, the
ratio the two models tend to on the optical axis. A measurement sitting on that
line means the two models differ there by the constant and nothing more.

Drawn as the theory curve - which needs no data, only the lens block - with
every accepted disk laid on top of it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import gpmf                                 # noqa: E402

# =============================================================================
#  SETTINGS
# =============================================================================

CLIP = "raw_videos/center/GX010970.MP4"     # whose lens block draws the curve
OUT = "output"
POSITIONS = ("center", "left up corner", "right up corner",
             "left down corner", "right down corner")
FIGDIR = Path("figures")
FIGNAME = "poly_over_fov.png"
MAPNAME = "poly_over_fov_map.png"

N_WATER = 1.333
D_MM = 43.6

# =============================================================================

DARK, FG = "#14171a", "#dfe4e8"


def lens(clip):
    g = gpmf.settings(clip)
    w, h = (int(x) for x in g["VRES"])
    poly = [float(c) for c in g["POLY"]]
    r_max = math.hypot((w - 1) / 2, (h - 1) / 2)
    half = math.asin(math.sin(math.radians(float(g["ZFOV"]) / 2)) / N_WATER)
    return {"w": w, "h": h, "cx0": (w - 1) / 2, "cy0": (h - 1) / 2,
            "r_max": r_max, "unit": r_max / float(g["ZMPL"]), "poly": poly,
            "f_fov": math.hypot(w, h) / (2 * math.tan(half)),
            "f_poly": N_WATER * (r_max / float(g["ZMPL"])) / poly[1]}


def ground(L, R_px, h=1.0):
    """Where a pixel at radius R lands on a plane h away, in the same units."""
    ta = sum(c * (R_px / L["unit"]) ** i for i, c in enumerate(L["poly"]))
    s = math.sin(ta) / N_WATER
    if abs(s) > 1:
        return float("nan")
    return h * math.tan(math.asin(s))


def ratios(L, rho):
    """POLY's local scale over FOV's, tangentially and radially.

    FOV has one isotropic scale, h/f_FOV mm per pixel, everywhere. POLY has
    two, and they are different: across the radius a pixel covers x/R, along it
    dx/dR. Both are divided by the FOV scale, so the answer is dimensionless
    and h drops out.
    """
    R = rho * L["r_max"]
    if R < 1e-6:
        return 1.0, 1.0            # both tend to f_FOV/f_POLY, normalised below
    x = ground(L, R)
    dR = max(1e-3, R * 1e-5)
    dx = (ground(L, R + dR) - ground(L, R - dR)) / (2 * dR)
    return L["f_fov"] * x / R, L["f_fov"] * dx


def disks():
    """Every accepted disk of the calibration positions: rho and the two axes."""
    out = []
    for pos in POSITIONS:
        for f in sorted((Path(OUT) / pos).glob("*/measure.json")):
            meta = json.loads(f.read_text(encoding="utf-8"))
            w, h = meta["frame_size"]
            cx0, cy0 = (w - 1) / 2, (h - 1) / 2
            corner = math.hypot(cx0, cy0)
            for rec in meta["frames"]:
                if rec.get("status") != "accepted":
                    continue
                e = rec["ellipse"]
                rho = math.hypot(e["cx"] - cx0, e["cy"] - cy0) / corner
                out.append({"pos": pos, "rho": rho,
                            "x": e["cx"], "y": e["cy"],
                            "d_rad": rec["d_radial_px"],
                            "d_tan": rec["d_tangential_px"]})
    return out


def spatial(L, rows, base):
    """The same ratio, but drawn where it happens.

    Both models are rotationally symmetric, so the map is concentric by
    construction - that is not a finding, it is the assumption made visible.
    What the map adds over the curve is scale: how much of the frame is
    actually within a given distance of the axis value, and where the disks
    sit inside that.
    """
    step = 24
    xs = np.arange(0, L["w"] + step, step)
    ys = np.arange(0, L["h"] + step, step)
    X, Y = np.meshgrid(xs, ys)
    R = np.hypot(X - L["cx0"], Y - L["cy0"])

    r = R / L["unit"]
    ta = np.zeros_like(r)
    for i, c in enumerate(L["poly"]):
        ta = ta + c * r ** i
    sn = np.clip(np.sin(ta) / N_WATER, -1, 1)
    tw = np.arcsin(sn)
    x = np.tan(tw)                                  # ground position at h = 1

    with np.errstate(divide="ignore", invalid="ignore"):
        tang = L["f_fov"] * np.where(R > 0, x / np.maximum(R, 1e-9), 1 / L["f_poly"])
    # the radial scale is the derivative, taken on the grid along R
    dR = 1.0
    r2 = (R + dR) / L["unit"]
    ta2 = np.zeros_like(r2)
    for i, c in enumerate(L["poly"]):
        ta2 = ta2 + c * r2 ** i
    x2 = np.tan(np.arcsin(np.clip(np.sin(ta2) / N_WATER, -1, 1)))
    radl = L["f_fov"] * (x2 - x) / dR
    mean = np.sqrt(np.clip(tang * radl, 1e-9, None))

    panels = [("tangential", tang), ("radial", radl), ("geometric mean", mean)]
    lo = min(float(np.nanmin(p)) for _, p in panels)
    hi = max(float(np.nanmax(p)) for _, p in panels)

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 4.9), facecolor=DARK)
    for ax, (name, Z) in zip(axes, panels):
        ax.set_facecolor(DARK)
        im = ax.pcolormesh(X, Y, Z, cmap="RdYlBu_r", vmin=lo, vmax=hi,
                           shading="auto")
        cs = ax.contour(X, Y, Z, levels=8, colors="#0e1114", linewidths=0.6,
                        alpha=0.55)
        ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.3f")
        ax.contour(X, Y, R / L["r_max"], levels=[0.15], colors=["#ffffff"],
                   linewidths=1.1, linestyles="--")
        ax.plot([r_["x"] for r_ in rows], [r_["y"] for r_ in rows], "o",
                color="#101418", mec="#ffffff", mew=0.9, ms=4.5, zorder=5)
        ax.plot([L["cx0"]], [L["cy0"]], "+", color="#101418", ms=12, mew=1.6)
        ax.set_xlim(0, L["w"])
        ax.set_ylim(L["h"], 0)
        ax.set_aspect("equal")
        ax.set_title(f"{name}   (axis value {base:.5f})", color=FG, fontsize=10)
        ax.tick_params(colors="#5d6d78", labelsize=7)
        for sp in ax.spines.values():
            sp.set_color("#2a3238")
    cb = fig.colorbar(im, ax=axes, fraction=0.016, pad=0.015)
    cb.set_label("POLY scale / FOV scale", color=FG, fontsize=9)
    cb.ax.tick_params(colors="#8fa3b2", labelsize=8)
    cb.outline.set_edgecolor("#3d4a54")
    cb.ax.axhline(base, color=FG, lw=1.5)
    cb.ax.text(1.9, base, f" {base:.4f}", color=FG, fontsize=8, va="center",
               transform=cb.ax.get_yaxis_transform())
    fig.suptitle("POLY over FOV across the frame — dashed ring is ρ = 0.15, "
                 "dots are the accepted disks", color=FG, fontsize=12, y=1.0)
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / MAPNAME
    fig.savefig(path, dpi=118, facecolor=DARK, bbox_inches="tight")
    plt.close(fig)
    return path, (lo, hi)


def main():
    L = lens(CLIP)
    base = L["f_fov"] / L["f_poly"]            # the axis limit of every curve
    rows = disks()
    rows.sort(key=lambda r: r["rho"])

    rr = np.linspace(0.0005, 1.0, 500)
    tan_c, rad_c = [], []
    for rho in rr:
        t, r_ = ratios(L, rho)
        tan_c.append(t)
        rad_c.append(r_)
    tan_c = np.array(tan_c)
    rad_c = np.array(rad_c)
    mean_c = np.sqrt(tan_c * rad_c)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.4), facecolor=DARK,
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    for ax in (a1, a2):
        ax.set_facecolor(DARK)
        ax.axhline(base, color="#8fa3b2", lw=1.3, ls="--", zorder=2)
        ax.grid(color="#232a30", lw=0.7)
        ax.tick_params(colors="#5d6d78", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#2a3238")
        ax.set_xlabel("ρ  =  R / R_max", color="#8fa3b2", fontsize=9)
        ax.set_ylabel("POLY scale / FOV scale", color="#8fa3b2", fontsize=9)

    for ax, hi in ((a1, 1.0), (a2, 0.26)):
        m = rr <= hi
        ax.plot(rr[m], mean_c[m], color="#ffd479", lw=2.1,
                label="geometric mean", zorder=4)
        ax.plot(rr[m], tan_c[m], color="#7ec8e0", lw=1.4, ls="-",
                label="tangential", zorder=3)
        ax.plot(rr[m], rad_c[m], color="#e07e9e", lw=1.4, ls="-",
                label="radial", zorder=3)
        ax.set_xlim(0, hi)

    a1.text(0.016, base, f"  f_FOV / f_POLY = {base:.5f}", color="#8fa3b2",
            fontsize=8.5, va="bottom")
    a1.axvspan(0, 0.15, color="#ffffff", alpha=0.035, zorder=0)
    a1.text(0.075, a1.get_ylim()[0], " every disk lives here ", color="#5d6d78",
            fontsize=8, ha="center", va="bottom")
    a1.set_title("the whole frame", color=FG, fontsize=10)

    # the disks themselves, on the zoomed panel
    xs = [r["rho"] for r in rows]
    tv, rv = [], []
    for r in rows:
        t, rd = ratios(L, r["rho"])
        tv.append(t)
        rv.append(rd)
    a2.plot(xs, np.sqrt(np.array(tv) * np.array(rv)), "o", color="#ffd479",
            ms=6, mec="#0e1114", mew=0.9, zorder=5,
            label=f"{len(rows)} accepted disks")
    a2.set_title("where the disks actually are", color=FG, fontsize=10)

    for ax in (a1, a2):
        lg = ax.legend(facecolor=DARK, edgecolor="#2a3238", fontsize=8.5,
                       labelcolor=FG, loc="upper left")
        lg.get_frame().set_alpha(0.92)

    fig.suptitle("POLY against FOV: the constant part, and the part that is not",
                 color=FG, fontsize=12, y=0.98)
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / FIGNAME
    fig.savefig(path, dpi=125, facecolor=DARK, bbox_inches="tight")
    plt.close(fig)

    print(f"f_POLY {L['f_poly']:.2f}   f_FOV {L['f_fov']:.2f}   "
          f"ratio on the axis {base:.5f}  ({100*(base-1):+.2f}%)")
    print()
    print(f"  {'rho':>6}{'tangential':>12}{'radial':>10}{'mean':>10}"
          f"{'vs axis':>10}")
    for rho in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00):
        if rho == 0:
            t = rd = base
        else:
            t, rd = ratios(L, rho)
        m = math.sqrt(t * rd)
        print(f"  {rho:6.2f}{t:12.5f}{rd:10.5f}{m:10.5f}"
              f"{100*(m/base-1):+9.2f}%")
    print()
    print(f"  {len(rows)} accepted disks span rho "
          f"{min(xs):.4f} .. {max(xs):.4f}")
    mv = [math.sqrt(a * b) for a, b in zip(tv, rv)]
    print(f"  over that span the mean ratio moves from {min(mv):.5f} to "
          f"{max(mv):.5f}  ({100*(max(mv)/min(mv)-1):.2f}%)")
    mpath, (lo, hi) = spatial(L, rows, base)
    print(f"\nwrote {path}")
    print(f"wrote {mpath}   (map spans {lo:.5f} .. {hi:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
