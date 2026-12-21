#!/usr/bin/env python3
"""Right up corner: the disk's measured size across the frame, at a fixed height.

    python ruc_maps.py

Turns the question round. Everywhere else in this project the disk's true
diameter is known and the height is the answer. Here the height is fixed at
H_MM and the *diameter* is the answer, computed four ways for every accepted
disk, and drawn where the disk sat in the frame.

That makes the maps a direct picture of what each model gets wrong. The disk
never changed size, so every map should be flat at 43.6 mm. Whatever structure
appears - a trend outward, a lobe on one side - is the model failing, and where
it fails is visible rather than averaged away.

The four measurements per disk:

    L_POLY_rad, L_POLY_tan   the recorded radial mapping, exactly: each
                             diameter is turned into its two endpoints, each
                             endpoint into a ray, and the chord between them at
                             distance H is the length. Nothing is linearised.
    L_FOV_rad,  L_FOV_tan    the recorded field of view, as a pinhole: one
                             isotropic scale, 2*H*tan(ZFOV_water/2)/Nd mm per
                             pixel, times the chord in pixels.

Writes "RUC lengths.xlsx" - the numbers as live formulas, plus the four maps
embedded - and the same maps as PNGs under figures/.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402
import openpyxl                                              # noqa: E402
from openpyxl.drawing.image import Image as XLImage          # noqa: E402
from openpyxl.styles import Alignment, Font                  # noqa: E402
from openpyxl.utils import get_column_letter                 # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import gpmf                                 # noqa: E402

# =============================================================================
#  SETTINGS
# =============================================================================

POSITION = "right up corner"
OUT, RAW = "output", "raw_videos"
XLSX = "RUC lengths.xlsx"
FIGDIR = Path("figures")

H_MM = 519.435          # the height every length is computed at
D_TRUE = 43.6           # what the disk really is, for reference on the maps
N_WATER = 1.333
MAX_RHO = 0.15

# =============================================================================


def lens_of(meta):
    clip = Path(meta.get("source_path") or "")
    if not clip.is_file():
        clip = next(Path(RAW).rglob(meta.get("video", "")), None)
    g = gpmf.settings(clip) if clip and clip.is_file() else {}
    if not g.get("POLY"):
        raise SystemExit(f"no lens block for {meta.get('video')}")
    w, h = (int(x) for x in g["VRES"])
    poly = [float(c) for c in g["POLY"]]
    r_max = math.hypot((w - 1) / 2, (h - 1) / 2)
    return {"w": w, "h": h, "cx0": (w - 1) / 2, "cy0": (h - 1) / 2,
            "r_max": r_max, "unit": r_max / float(g["ZMPL"]), "poly": poly,
            "zmpl": float(g["ZMPL"]), "zfov": float(g["ZFOV"]),
            "n_diag": math.hypot(w, h)}


def ray(L, x, y):
    dx, dy = x - L["cx0"], y - L["cy0"]
    r = math.hypot(dx, dy) / L["unit"]
    t_air = sum(c * r ** i for i, c in enumerate(L["poly"]))
    s = math.sin(t_air) / N_WATER
    return math.degrees(math.asin(s)), math.degrees(math.atan2(dy, dx))


def ends(cx, cy, L, width, along_radius):
    dx, dy = cx - L["cx0"], cy - L["cy0"]
    n = math.hypot(dx, dy)
    ux, uy = (dx / n, dy / n) if n > 1e-9 else (1.0, 0.0)
    if not along_radius:
        ux, uy = -uy, ux
    return ((cx - width / 2 * ux, cy - width / 2 * uy),
            (cx + width / 2 * ux, cy + width / 2 * uy))


def chord(t1, p1, t2, p2):
    """The distance between two rays where they meet a plane one unit away."""
    return math.sqrt(max(0.0,
                         math.tan(math.radians(t1)) ** 2
                         + math.tan(math.radians(t2)) ** 2
                         - 2 * math.tan(math.radians(t1))
                         * math.tan(math.radians(t2))
                         * math.cos(math.radians(p1 - p2))))


def collect():
    rows, L = [], None
    for f in sorted((Path(OUT) / POSITION).glob("*/measure.json")):
        meta = json.loads(f.read_text(encoding="utf-8"))
        L = lens_of(meta)
        w, h = meta["frame_size"]
        cx0, cy0 = (w - 1) / 2, (h - 1) / 2
        corner = math.hypot(cx0, cy0)
        clip = re.search(r"GX\d{6}", meta.get("video", ""))
        for rec in meta["frames"]:
            if rec.get("status") != "accepted":
                continue
            e = rec["ellipse"]
            rho = math.hypot(e["cx"] - cx0, e["cy"] - cy0) / corner
            if rho > MAX_RHO:
                continue
            d_rad, d_tan = rec["d_radial_px"], rec["d_tangential_px"]
            (a1, a2) = ends(e["cx"], e["cy"], L, d_rad, True)
            (b1, b2) = ends(e["cx"], e["cy"], L, d_tan, False)
            ta1, pa1 = ray(L, *a1)
            ta2, pa2 = ray(L, *a2)
            tb1, pb1 = ray(L, *b1)
            tb2, pb2 = ray(L, *b2)
            mm_px = 2 * math.tan(math.asin(
                math.sin(math.radians(L["zfov"] / 2)) / N_WATER)) / L["n_diag"]
            rows.append({
                "clip": clip.group(0) if clip else "", "frame": rec["name"][-6:],
                "cx": e["cx"], "cy": e["cy"], "rho": rho,
                "az": math.degrees(math.atan2(e["cy"] - cy0, e["cx"] - cx0)),
                "d_rad": d_rad, "d_tan": d_tan,
                "t": (ta1, pa1, ta2, pa2, tb1, pb1, tb2, pb2),
                "Lpr": H_MM * chord(ta1, pa1, ta2, pa2),
                "Lpt": H_MM * chord(tb1, pb1, tb2, pb2),
                "Lfr": d_rad * mm_px * H_MM,
                "Lft": d_tan * mm_px * H_MM,
            })
            rows[-1]["Lpm"] = (rows[-1]["Lpr"] + rows[-1]["Lpt"]) / 2
            rows[-1]["Lfm"] = (rows[-1]["Lfr"] + rows[-1]["Lft"]) / 2
            # the shape, not the size. FOV has one isotropic scale, so its
            # ratio is exactly d_rad/d_tan - the raw measurement. POLY's
            # differs from it by whatever the lens model says the lens does
            # to shape at that place in the frame, which is the only part of
            # this that is a prediction rather than an observation.
            rows[-1]["Rp"] = rows[-1]["Lpr"] / rows[-1]["Lpt"]
            rows[-1]["Rf"] = rows[-1]["Lfr"] / rows[-1]["Lft"]
            rows[-1]["Rpf"] = rows[-1]["Rp"] / rows[-1]["Rf"]
            # the whole question in one number per disk: how far apart the two
            # models are, right here. h cancels, so it is a property of the
            # place in the frame and of nothing else.
            rows[-1]["PoF"] = rows[-1]["Lpm"] / rows[-1]["Lfm"]
    rows.sort(key=lambda r: (r["clip"], r["frame"]))
    return rows, L


# --------------------------------------------------------------------------- #
#  the maps
# --------------------------------------------------------------------------- #

DARK = "#14171a"
FG = "#dfe4e8"


def _frame(ax, L, rows, title):
    """Zoom to where the disks actually are, with the rho rings for scale.

    The frame is 5312 x 2988 and the disks occupy a few hundred pixels of it,
    so drawing the whole frame leaves eight dots in a corner and nothing
    readable. The full frame goes in the locator inset instead.
    """
    xs = [r["cx"] for r in rows]
    ys = [r["cy"] for r in rows]
    pad = max(260.0, 0.35 * max(max(xs) - min(xs), max(ys) - min(ys)))
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    # keep it square so the picture is not stretched
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2
    for rho in (0.05, 0.10, MAX_RHO):
        ax.add_patch(plt.Circle((L["cx0"], L["cy0"]), rho * L["r_max"],
                                fill=False, ec="#39444d", lw=1.0,
                                ls="-" if rho == MAX_RHO else ":", zorder=1))
        lx = L["cx0"] + rho * L["r_max"] * 0.7071
        ly = L["cy0"] + rho * L["r_max"] * 0.7071
        if cx - half < lx < cx + half and cy - half < ly < cy + half:
            ax.text(lx, ly, f"ρ {rho:.2f}", color="#5d6d78", fontsize=7,
                    ha="left", va="top", zorder=2)
    ax.plot([L["cx0"]], [L["cy0"]], "+", color="#8fa3b2", ms=13, mew=1.5,
            zorder=2)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy + half, cy - half)            # image coordinates: y downward
    ax.set_aspect("equal")
    ax.set_title(title, color=FG, fontsize=10, pad=8)
    ax.tick_params(colors="#5d6d78", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#2a3238")


def _locator(ax, L, rows):
    """A thumbnail of the whole frame, with the zoomed region boxed."""
    ins = ax.inset_axes([0.655, 0.02, 0.335, 0.335])
    ins.set_facecolor("#0e1114")
    ins.add_patch(plt.Rectangle((0, 0), L["w"], L["h"], fill=False,
                                ec="#46525c", lw=1.0))
    ins.add_patch(plt.Circle((L["cx0"], L["cy0"]), MAX_RHO * L["r_max"],
                             fill=False, ec="#39444d", lw=0.8))
    ins.plot([r["cx"] for r in rows], [r["cy"] for r in rows], ".",
             color="#ffd479", ms=3.5)
    ins.set_xlim(-100, L["w"] + 100)
    ins.set_ylim(L["h"] + 100, -100)
    ins.set_aspect("equal")
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(False)
    ins.set_title("whole frame", color="#5d6d78", fontsize=6.5, pad=2)


def _scatter(ax, rows, key, vmin, vmax, cmap="RdYlBu_r"):
    """One dot per disk, labelled without the labels sitting on each other.

    Eight disks within a few hundred pixels means the obvious label placement
    collides. Each label is pushed out along the direction away from the centre
    of the cluster, with a hairline back to its dot.
    """
    xs = [r["cx"] for r in rows]
    ys = [r["cy"] for r in rows]
    vs = [r[key] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sc = ax.scatter(xs, ys, c=vs, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=300, edgecolors="#0e1114", linewidths=1.4, zorder=4)
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    for x, y, v in zip(xs, ys, vs):
        dx, dy = x - mx, y - my
        n = math.hypot(dx, dy) or 1.0
        ox, oy = dx / n * span * 0.42, dy / n * span * 0.42
        fmt = "{:.4f}" if abs(v) < 5 else "{:.2f}"
        ax.annotate(fmt.format(v), (x, y), xytext=(x + ox, y + oy),
                    ha="center", va="center", fontsize=8.5, color=FG,
                    zorder=5,
                    arrowprops=dict(arrowstyle="-", color="#4b5a66", lw=0.7,
                                    shrinkA=0, shrinkB=11))
    return sc


def limits(rows, keys):
    """One colour range for every panel in a figure, so they can be compared.

    The padding has to scale with the quantity. A fixed 0.02 mm floor is right
    for a length near 44 mm and swamps a ratio near 0.97, which is how a map
    of an 0.5% spread came out uniformly pale.
    """
    vs = [r[k] for r in rows for k in keys]
    lo, hi = min(vs), max(vs)
    mid = (lo + hi) / 2
    pad = max((hi - lo) * 0.15, abs(mid) * 0.0006)
    return lo - pad, hi + pad


def fig_pair(rows, L, panels, suptitle, fname, cbar_label, ref=None):
    keys = [k for _, k in panels]
    vmin, vmax = limits(rows, keys)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 6.2),
                             facecolor=DARK)
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, key) in zip(axes, panels):
        ax.set_facecolor(DARK)
        _frame(ax, L, rows, title)
        sc = _scatter(ax, rows, key, vmin, vmax)
        _locator(ax, L, rows)
    fig.suptitle(suptitle, color=FG, fontsize=12, y=0.975)
    cb = fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label(cbar_label, color=FG, fontsize=9)
    cb.ax.tick_params(colors="#8fa3b2", labelsize=8)
    cb.outline.set_edgecolor("#3d4a54")
    # the true diameter, so the eye has the right reference on the bar
    if ref is None:
        ref = 1.0 if cbar_label.startswith("rad") else D_TRUE
    if vmin < ref < vmax:
        cb.ax.axhline(ref, color=FG, lw=1.6)
        cb.ax.text(1.9, ref, f" {ref:.5g}", color=FG, fontsize=8,
                   va="center", transform=cb.ax.get_yaxis_transform())
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / fname
    fig.savefig(path, dpi=125, facecolor=DARK, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_ratio_vs(rows, fname):
    """The shape against the two things that could explain it.

    A radial lens can only make the ratio depend on rho: on the axis there is
    no preferred direction, so it must be 1 there and move outward. A square
    pixel says the ratio cannot depend on azimuth at all; a non-square one puts
    a cos(2*phi) in it. Plotting both is how the two are told apart.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 5.0), facecolor=DARK)
    series = [("POLY", "Rp", "#ffd479", "o"), ("FOV", "Rf", "#7ec8e0", "s")]
    for ax, xk, xlabel in ((a1, "rho", "ρ  =  R / R_max"),
                           (a2, "az", "azimuth,  degrees")):
        ax.set_facecolor(DARK)
        ax.axhline(1.0, color="#5d6d78", lw=1.0, ls="--")
        for lbl, key, col, mk in series:
            xs = [r[xk] for r in rows]
            ys = [r[key] for r in rows]
            ax.plot(xs, ys, mk, color=col, ms=8, mec="#0e1114", mew=1.0,
                    label=lbl, zorder=3)
        ax.set_xlabel(xlabel, color="#8fa3b2", fontsize=9)
        ax.set_ylabel("d_rad / d_tan", color="#8fa3b2", fontsize=9)
        ax.tick_params(colors="#5d6d78", labelsize=8)
        ax.grid(color="#232a30", lw=0.7)
        for sp in ax.spines.values():
            sp.set_color("#2a3238")
    lg = a1.legend(facecolor=DARK, edgecolor="#2a3238", fontsize=9,
                   labelcolor=FG)
    lg.get_frame().set_alpha(0.9)
    fig.suptitle("shape of the disk: radial over tangential, both models",
                 color=FG, fontsize=12, y=0.98)
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / fname
    fig.savefig(path, dpi=125, facecolor=DARK, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #

HEAD = ["clip", "frame", "cx", "cy", "rho", "azimuth",
        "H [mm]", "d_rad_px", "d_tan_px", "Nd_px", "ZFOV_air", "n",
        "T1_rad", "PHI1_rad", "T2_rad", "PHI2_rad", "L_POLY_rad",
        "T1_tan", "PHI1_tan", "T2_tan", "PHI2_tan", "L_POLY_tan",
        "L_FOV_rad", "L_FOV_tan",
        "POLY mean", "FOV mean", "POLY rad/tan", "FOV rad/tan"]

F_PR = ("=$G{r}*SQRT(TAN(RADIANS(M{r}))^2+TAN(RADIANS(O{r}))^2"
        "-2*TAN(RADIANS(M{r}))*TAN(RADIANS(O{r}))*COS(RADIANS(N{r}-P{r})))")
F_PT = ("=$G{r}*SQRT(TAN(RADIANS(R{r}))^2+TAN(RADIANS(T{r}))^2"
        "-2*TAN(RADIANS(R{r}))*TAN(RADIANS(T{r}))*COS(RADIANS(S{r}-U{r})))")
F_FR = "=H{r}*2*$G{r}*TAN(ASIN(SIN(RADIANS($K{r}/2))/$L{r}))/$J{r}"
F_FT = "=I{r}*2*$G{r}*TAN(ASIN(SIN(RADIANS($K{r}/2))/$L{r}))/$J{r}"


def main():
    rows, L = collect()
    if not rows:
        raise SystemExit(f"no accepted disks in '{POSITION}' inside rho <= {MAX_RHO}")

    # what the two models tend to on the optical axis: the part of the gap
    # that no amount of position can remove, and the right reference here
    f_poly = N_WATER * L["unit"] / L["poly"][1]
    f_fov = L["n_diag"] / (2 * math.tan(math.asin(
        math.sin(math.radians(L["zfov"] / 2)) / N_WATER)))
    axis_ratio = f_fov / f_poly

    figs = [
        fig_pair(rows, L, [("(L_POLY_rad + L_POLY_tan) / 2", "Lpm")],
                 f"POLY — disk size across the frame, at H = {H_MM} mm",
                 "ruc_map_poly_mean.png", "mm"),
        fig_pair(rows, L, [("(L_FOV_rad + L_FOV_tan) / 2", "Lfm")],
                 f"FOV — disk size across the frame, at H = {H_MM} mm",
                 "ruc_map_fov_mean.png", "mm"),
        fig_pair(rows, L, [("POLY, radial", "Lpr"), ("FOV, radial", "Lfr")],
                 f"radial diameter, both models, at H = {H_MM} mm",
                 "ruc_map_radial.png", "mm"),
        fig_pair(rows, L, [("POLY, tangential", "Lpt"), ("FOV, tangential", "Lft")],
                 f"tangential diameter, both models, at H = {H_MM} mm",
                 "ruc_map_tangential.png", "mm"),
        fig_pair(rows, L, [("POLY, rad / tan", "Rp"), ("FOV, rad / tan", "Rf")],
                 "shape across the frame — radial over tangential",
                 "ruc_map_ratio.png", "rad / tan"),
        fig_ratio_vs(rows, "ruc_ratio_vs_rho_azimuth.png"),
        fig_pair(rows, L, [("POLY mean / FOV mean", "PoF")],
                 f"how far apart the two models are, disk by disk"
                 f"   —   on the axis they differ by {100*(1-axis_ratio):.2f}%",
                 "ruc_map_poly_over_fov.png", "POLY / FOV", ref=axis_ratio),
    ]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "disks"
    ws.append(HEAD)
    mm_px_note = 2 * math.tan(math.asin(
        math.sin(math.radians(L["zfov"] / 2)) / N_WATER)) / L["n_diag"]
    for i, r in enumerate(rows, 2):
        t = r["t"]
        ws.append([r["clip"], r["frame"], round(r["cx"], 1), round(r["cy"], 1),
                   round(r["rho"], 4), round(r["az"], 2),
                   H_MM, round(r["d_rad"], 2), round(r["d_tan"], 2),
                   round(L["n_diag"], 2), round(L["zfov"], 4), N_WATER,
                   round(t[0], 4), round(t[1], 2), round(t[2], 4), round(t[3], 2),
                   F_PR.format(r=i),
                   round(t[4], 4), round(t[5], 2), round(t[6], 4), round(t[7], 2),
                   F_PT.format(r=i),
                   F_FR.format(r=i), F_FT.format(r=i),
                   f"=AVERAGE(Q{i},V{i})", f"=AVERAGE(W{i},X{i})",
                   f"=Q{i}/V{i}", f"=W{i}/X{i}"])
    for c in ws[1]:
        c.font = Font(bold=True, size=9)
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.freeze_panes = "C2"
    for i, w in enumerate([10, 8, 8, 8, 8, 9, 9, 9, 9, 9, 10, 7,
                           9, 9, 9, 9, 11, 9, 9, 9, 9, 11, 11, 11,
                           11, 11, 12, 12], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    mp = wb.create_sheet("maps")
    mp["A1"] = (f"{POSITION} — the disk measured at a fixed H = {H_MM} mm. "
                f"It is really {D_TRUE} mm, so every map should be flat; "
                f"the structure that is left is the model's error, "
                f"and where it sits in the frame is the point.")
    mp["A1"].font = Font(bold=True, size=10)
    mp["A2"] = (f"one pixel = {mm_px_note:.9f} * H mm under the FOV model; "
                f"POLY uses no single scale, each ray is traced")
    mp["A2"].font = Font(size=9, italic=True)
    row = 4
    for p in figs:
        img = XLImage(str(p))
        img.width, img.height = img.width * 0.62, img.height * 0.62
        mp.add_image(img, f"A{row}")
        row += 34
    mp.column_dimensions["A"].width = 14

    try:
        wb.save(XLSX)
    except PermissionError:
        raise SystemExit(f"{XLSX} is open in Excel - close it and run again")

    print(f"{len(rows)} disk(s) from '{POSITION}', H = {H_MM} mm")
    print(f"  {'frame':>8}{'rho':>8}{'POLY rad':>10}{'POLY tan':>10}"
          f"{'FOV rad':>10}{'FOV tan':>10}")
    for r in rows:
        print(f"  {r['frame']:>8}{r['rho']:8.4f}{r['Lpr']:10.3f}{r['Lpt']:10.3f}"
              f"{r['Lfr']:10.3f}{r['Lft']:10.3f}")
    for k, lbl in (("Lpr", "POLY rad"), ("Lpt", "POLY tan"),
                   ("Lfr", "FOV rad"), ("Lft", "FOV tan")):
        v = [r[k] for r in rows]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
        print(f"  {lbl:>18} mean {m:7.3f}  sd {sd:5.3f}  "
              f"vs {D_TRUE}: {m - D_TRUE:+.3f} mm ({100*(m/D_TRUE-1):+.2f}%)")
    print(f"\nwrote {XLSX} and {len(figs)} map(s) under {FIGDIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
