#!/usr/bin/env python3
"""Every accepted disk, its height by both models, along both of its axes.

    python compare_heights.py

Writes "H comparison.xlsx": one row per accepted disk inside rho <= 0.15, with
four heights and the ratios between them.

WHAT THE FOUR HEIGHTS ARE

A fitted disk gives two widths, not one: the diameter along the line to the
optical centre and the diameter across it. Under an ideal lens the two would be
equal; they are not, and the gap between them is the lens. Each is put through
both models, so every disk answers four times:

    h_POLY_rad   h_POLY_tan       the recorded radial mapping, exactly
    h_FOV_rad    h_FOV_tan        the recorded field of view, as a pinhole

POLY is the exact two-point form, not the paraxial one: each diameter is turned
into its two endpoints, each endpoint into a ray, and the law of cosines on the
floor gives the height. Nothing is linearised, so the answer does not depend on
how far from the axis the disk sat.

    h = D / sqrt(tan^2 T1 + tan^2 T2 - 2 tan T1 tan T2 cos(PHI1 - PHI2))

FOV treats the camera as a pinhole and needs only the chord in pixels:

    h = D * Nd / (2 * d_px * tan(ZFOV_water / 2))

Every height in the sheet is a live Excel formula over columns that are all
visible, so any input can be changed and the whole thing recomputes.

Rows carry their own mode constants, because the sessions were not all shot in
one: a row from the 4:3 pond clip has its own ZFOV and its own frame diagonal,
and the formulas read them from the row rather than from anywhere global.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import gpmf                                     # noqa: E402

# =============================================================================
#  SETTINGS
# =============================================================================

OUT, RAW = "output", "raw_videos"
XLSX = "H comparison.xlsx"

D_MM = 43.6             # the disk, across its face
N_WATER = 1.333         # water to air, at the flat port
MAX_RHO = 0.15          # the inner region the heights are taken in

# The calibration itself: the tank centre and its four corners, in the order
# every other artefact in this project uses. The trial runs and the other-day
# sessions are left out - set this to None to take every folder under OUT.
POSITIONS = ("center", "left up corner", "right up corner",
             "left down corner", "right down corner")

# =============================================================================

HEAD = [
    "position", "clip", "frame", "cx", "cy", "rho",           # A-F
    "d [mm]", "d_rad_px", "d_tan_px", "Nd_px", "ZFOV_air", "n",   # G-L
    "T1_rad", "PHI1_rad", "T2_rad", "PHI2_rad", "h_POLY_rad",     # M-Q
    "T1_tan", "PHI1_tan", "T2_tan", "PHI2_tan", "h_POLY_tan",     # R-V
    "h_FOV_rad", "h_FOV_tan",                                     # W-X
    "POLY/FOV rad", "POLY/FOV tan", "rad/tan POLY", "rad/tan FOV",  # Y-AB
]

# the law of cosines on the floor, once per axis
F_POLY_RAD = ("=$G{r}/SQRT(TAN(RADIANS(M{r}))^2+TAN(RADIANS(O{r}))^2"
              "-2*TAN(RADIANS(M{r}))*TAN(RADIANS(O{r}))"
              "*COS(RADIANS(N{r}-P{r})))")
F_POLY_TAN = ("=$G{r}/SQRT(TAN(RADIANS(R{r}))^2+TAN(RADIANS(T{r}))^2"
              "-2*TAN(RADIANS(R{r}))*TAN(RADIANS(T{r}))"
              "*COS(RADIANS(S{r}-U{r})))")
F_FOV_RAD = "=$G{r}*$J{r}/(2*H{r}*TAN(ASIN(SIN(RADIANS($K{r}/2))/$L{r})))"
F_FOV_TAN = "=$G{r}*$J{r}/(2*I{r}*TAN(ASIN(SIN(RADIANS($K{r}/2))/$L{r})))"


def lens_of(meta):
    """The clip's own lens block, or the one already stored beside the frames."""
    clip = Path(meta.get("source_path") or "")
    if not clip.is_file():
        clip = next(Path(RAW).rglob(meta.get("video", "")), None)
    g = gpmf.settings(clip) if clip and clip.is_file() else {}
    if not g.get("POLY"):
        g = meta.get("lens") or {}
        if not g.get("POLY"):
            return None
        w, h = meta["frame_size"]
    else:
        w, h = (int(x) for x in g["VRES"])
    poly = [float(c) for c in g["POLY"]]
    zmpl = float(g["ZMPL"])
    r_max = math.hypot((w - 1) / 2, (h - 1) / 2)
    return {"w": w, "h": h, "cx0": (w - 1) / 2, "cy0": (h - 1) / 2,
            "r_max": r_max, "unit": r_max / zmpl, "poly": poly, "zmpl": zmpl,
            "zfov": float(g["ZFOV"]), "n_diag": math.hypot(w, h)}


def ray(L, x, y):
    """The ray through one pixel: angle in water and azimuth, both in degrees."""
    dx, dy = x - L["cx0"], y - L["cy0"]
    r = math.hypot(dx, dy) / L["unit"]
    t_air = sum(c * r ** i for i, c in enumerate(L["poly"]))
    s = math.sin(t_air) / N_WATER
    t_w = math.asin(s) if abs(s) <= 1 else float("nan")
    return math.degrees(t_w), math.degrees(math.atan2(dy, dx))


def ends(cx, cy, L, width, along_radius):
    """The two ends of one diameter, in frame pixels.

    The fitted ellipse has its axes locked to the radius, so the radial
    diameter runs along the line to the optical centre and the tangential one
    across it. At the exact centre the direction is undefined; nothing sits
    there, but the fallback keeps the arithmetic finite.
    """
    dx, dy = cx - L["cx0"], cy - L["cy0"]
    n = math.hypot(dx, dy)
    ux, uy = (dx / n, dy / n) if n > 1e-9 else (1.0, 0.0)
    if not along_radius:
        ux, uy = -uy, ux
    return ((cx - width / 2 * ux, cy - width / 2 * uy),
            (cx + width / 2 * ux, cy + width / 2 * uy))


def collect():
    """Every accepted disk inside MAX_RHO, with its session's lens block."""
    rows, skipped = [], []
    for f in sorted(Path(OUT).glob("*/*/measure.json")):
        if POSITIONS is not None and f.parts[1] not in POSITIONS:
            continue
        meta = json.loads(f.read_text(encoding="utf-8"))
        L = lens_of(meta)
        if L is None:
            skipped.append(f.parts[1])
            continue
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
            (a1x, a1y), (a2x, a2y) = ends(e["cx"], e["cy"], L, d_rad, True)
            (b1x, b1y), (b2x, b2y) = ends(e["cx"], e["cy"], L, d_tan, False)
            ta1, pa1 = ray(L, a1x, a1y)
            ta2, pa2 = ray(L, a2x, a2y)
            tb1, pb1 = ray(L, b1x, b1y)
            tb2, pb2 = ray(L, b2x, b2y)
            rows.append([
                f.parts[1], clip.group(0) if clip else meta.get("video", ""),
                rec["name"].replace("frame_", ""),
                round(e["cx"], 1), round(e["cy"], 1), round(rho, 4),
                D_MM, round(d_rad, 2), round(d_tan, 2),
                round(L["n_diag"], 2), round(L["zfov"], 4), N_WATER,
                round(ta1, 4), round(pa1, 2), round(ta2, 4), round(pa2, 2), None,
                round(tb1, 4), round(pb1, 2), round(tb2, 4), round(pb2, 2), None,
                None, None, None, None, None, None,
            ])
    return rows, sorted(set(skipped))


def write(rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "disks"
    ws.append(HEAD)
    for i, r in enumerate(rows, 2):
        r[16] = F_POLY_RAD.format(r=i)
        r[21] = F_POLY_TAN.format(r=i)
        r[22] = F_FOV_RAD.format(r=i)
        r[23] = F_FOV_TAN.format(r=i)
        r[24] = f"=Q{i}/W{i}"
        r[25] = f"=V{i}/X{i}"
        r[26] = f"=Q{i}/V{i}"
        r[27] = f"=W{i}/X{i}"
        ws.append(r)
    for c in ws[1]:
        c.font = Font(bold=True, size=9)
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.freeze_panes = "D2"
    for i, wdt in enumerate([20, 10, 9, 8, 8, 8, 8, 10, 10, 9, 10, 7,
                             9, 9, 9, 9, 12, 9, 9, 9, 9, 12, 11, 11,
                             12, 12, 12, 12], 1):
        ws.column_dimensions[get_column_letter(i)].width = wdt

    # a second sheet that averages the four heights per position, so the
    # comparison can be read without scrolling 50 rows
    sm = wb.create_sheet("summary")
    sm.append(["position", "n", "h_POLY_rad", "h_POLY_tan",
               "h_FOV_rad", "h_FOV_tan", "POLY/FOV", "rad/tan POLY"])
    seen, at = [], {}
    for i, r in enumerate(rows, 2):
        at.setdefault(r[0], []).append(i)
        if r[0] not in seen:
            seen.append(r[0])
    for j, posn in enumerate(seen, 2):
        lines = at[posn]
        rng = lambda col: ",".join(f"disks!{col}{i}" for i in lines)  # noqa: E731
        sm.append([posn, len(lines),
                   f"=AVERAGE({rng('Q')})", f"=AVERAGE({rng('V')})",
                   f"=AVERAGE({rng('W')})", f"=AVERAGE({rng('X')})",
                   f"=AVERAGE(C{j}:D{j})/AVERAGE(E{j}:F{j})",
                   f"=C{j}/D{j}"])
    for c in sm[1]:
        c.font = Font(bold=True, size=9)
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    sm.column_dimensions["A"].width = 22
    for col in "CDEFGH":
        sm.column_dimensions[col].width = 12
    sm.freeze_panes = "A2"

    try:
        wb.save(XLSX)
    except PermissionError:
        raise SystemExit(f"{XLSX} is open in Excel - close it and run again")
    return len(rows)


def main():
    rows, skipped = collect()
    if POSITIONS is not None:
        order = {p: i for i, p in enumerate(POSITIONS)}
        rows.sort(key=lambda r: (order.get(r[0], 99), r[1], r[2]))
    if not rows:
        raise SystemExit(f"no accepted disks inside rho <= {MAX_RHO}")
    n = write(rows)
    by = {}
    for r in rows:
        by[r[0]] = by.get(r[0], 0) + 1
    print(f"{n} accepted disk(s) inside rho <= {MAX_RHO}")
    for k in sorted(by):
        print(f"   {k:24} {by[k]:3d}")
    if skipped:
        print(f"\nno lens block, skipped: {', '.join(skipped)}")
    print(f"\nwrote {XLSX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
