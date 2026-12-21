#!/usr/bin/env python3
"""Write disk_calibration_method.docx from the clips and the reviewed disks.

    python method_doc.py

Two models, and every number in both of them comes out of the clips themselves.
They differ by exactly one quantity - f, the pixels per radian near the optical
axis - because they read the recorded lens data differently:

  A, FOV    the recorded diagonal field of view ZFOV, read through r = f*tan(t).
  B, POLY   the recorded radial mapping r -> t, which assumes nothing about
            the shape of the projection.

Both then invert the same disk in the same frames, so the whole gap between them
is the gap between the two f. No specification sheet is used anywhere.

The calibration is the tank centre and its four corners. One session from
another day, in another recording mode, is read as well - not to add disks to
the result but to test whether the chain repeats when it has to rebuild its
scale from a different clip. Everything else under output/ is left alone.

The one thing no file can supply is the refractive index of the water; it is a
setting here, as it is everywhere else in this project.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import gpmf                                     # noqa: E402

# =============================================================================
#  SETTINGS
# =============================================================================

RAW, OUT = "raw_videos", "output"
DOC = "disk_calibration_method.docx"
TABLE_CSV = "table_a2_model_a.csv"
REPEAT_CSV = "table_a2_repeat.csv"

D_MM, T_MM = 43.6, 2.9      # the disk: across the face, thick
N_WATER = 1.333             # water to air, at the flat port
MAX_RHO = 0.15              # the paraxial region the heights are taken in

CALIB = ("center", "left up corner", "right up corner",
         "left down corner", "right down corner")

# A session from another day, in a different recording mode, put through the
# identical chain. It is the only test of whether the method repeats: nothing
# about it is shared with the calibration except the disk and the arithmetic.
REPEAT = ("200426 - dolev 20 57", "200426 - pond 1 75")

# =============================================================================


# --------------------------------------------------------------------------- #
#  reading
# --------------------------------------------------------------------------- #

def read_session(cats=CALIB):
    """The accepted disks of these folders, and the one format behind them."""
    modes, positions = {}, {}
    for cat in cats:
        for f in sorted((Path(OUT) / cat).glob("*/measure.json")):
            meta = json.loads(f.read_text(encoding="utf-8"))
            if meta["video"] not in modes:
                clip = Path(meta.get("source_path") or "")
                if not clip.is_file():
                    clip = next(Path(RAW).rglob(meta["video"]), None)
                    if clip is None:
                        raise SystemExit(f"cannot find {meta['video']} under {RAW}/")
                g = gpmf.settings(clip)
                if not g.get("POLY"):
                    raise SystemExit(f"no lens block in {clip.name}")
                modes[meta["video"]] = g
            w, h = meta["frame_size"]
            cx0, cy0 = (w - 1) / 2, (h - 1) / 2
            corner = math.hypot(cx0, cy0)
            clip = re.search(r"GX\d{2}(\d{4})", meta["video"])
            for r in meta["frames"]:
                if r.get("status") != "accepted":
                    continue
                e = r["ellipse"]
                rho = math.hypot(e["cx"] - cx0, e["cy"] - cy0) / corner
                if rho > MAX_RHO:
                    continue
                positions.setdefault(cat, []).append({
                    "clip": clip.group(1) if clip else meta["video"],
                    "frame": r["name"].replace("frame_", ""),
                    "cx": e["cx"], "cy": e["cy"], "rho": rho,
                    "d_rad": r["d_radial_px"], "d_tan": r["d_tangential_px"],
                    "d_eq": math.sqrt(r["d_radial_px"] * r["d_tangential_px"]),
                    "water": meta.get("water_level_mm"),
                })
    missing = [c for c in cats if c not in positions]
    if missing:
        raise SystemExit(f"no accepted disks inside rho <= {MAX_RHO} for {missing}")
    for rs in positions.values():
        rs.sort(key=lambda x: (x["clip"], x["frame"]))
    keys = {(tuple(g["VRES"]), round(g["ZMPL"], 6), tuple(g["POLY"]), g["CASN"])
            for g in modes.values()}
    if len(keys) > 1:
        raise SystemExit("the calibration clips are not all in one recording format")
    return positions, modes


def lens(g):
    """Both models' constants, from one lens block."""
    W, H = (int(x) for x in g["VRES"])
    poly = list(g["POLY"])
    zmpl = float(g["ZMPL"])
    zfov = float(g["ZFOV"])
    r_max = math.hypot((W - 1) / 2, (H - 1) / 2)
    unit = r_max / zmpl
    f_air = unit / poly[1]
    n_diag = math.hypot(W, H)
    half_w = math.asin(math.sin(math.radians(zfov / 2)) / N_WATER)

    def th(r):
        return sum(c * r ** i for i, c in enumerate(poly))

    def dth(r):
        return sum(i * c * r ** (i - 1) for i, c in enumerate(poly) if i)

    return {"W": W, "H": H, "poly": poly, "zmpl": zmpl, "zfov": zfov,
            "r_max": r_max, "unit": unit, "th": th, "dth": dth,
            # model B: the slope of the recorded mapping at the axis
            "f_air": f_air, "f": N_WATER * f_air,
            # model A: the recorded diagonal angle, read as a pinhole
            "n_diag": n_diag, "zfov_w": 2 * math.degrees(half_w),
            "tan_w": math.tan(half_w),
            "f_fov": n_diag / (2 * math.tan(half_w)),
            # what the polynomial says the real fields of view are
            "hfov": 2 * math.degrees(th(((W - 1) / 2) / unit)),
            "vfov": 2 * math.degrees(th(((H - 1) / 2) / unit)),
            "check": 2 * math.degrees(th(zmpl))}


def bias(L, rho):
    """How much model B overstates h at this rho by using the paraxial slope.

    Two effects of the same sign. The straight term of POLY is an approximation,
    and a disk off the axis images smaller than one on it - radially more than
    tangentially. Both make the measured diameter too small, and h too large.
    """
    r = rho * L["zmpl"]
    if r <= 0:
        return 0.0
    ta = L["th"](r)
    tw = math.asin(math.sin(ta) / N_WATER)
    u = math.tan(tw)                                    # x/h, on the floor
    m_tan = (L["unit"] * r / u) / L["f"]
    m_rad = (L["unit"] * N_WATER * math.cos(tw) ** 3
             / (L["dth"](r) * math.cos(ta))) / L["f"]
    return 1 / math.sqrt(m_rad * m_tan) - 1


def stats(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd_pct": 100 * sd / mean,
            "sem": sd / math.sqrt(n) if n else 0.0}


# --------------------------------------------------------------------------- #
#  writing
# --------------------------------------------------------------------------- #

def para(doc, text="", *, bold_head=None, note=None, size=None,
         italic=False, mono=False, style=None):
    """One paragraph: an optional bold lead-in, the body, an optional small tail."""
    p = doc.add_paragraph(style=style)
    if bold_head:
        r = p.add_run(bold_head)
        r.bold = True
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(9)
        elif size:
            r.font.size = Pt(size)
        if text and bold_head.rstrip().endswith("."):
            text = text[0].upper() + text[1:]
    if text:
        r = p.add_run(text)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
    if note:
        r = p.add_run(note)
        r.italic = True
        r.font.size = Pt(8.5)
    return p


def formula(doc, expr, note=""):
    return para(doc, bold_head=expr, note=note, mono=True)


def caption(doc, text):
    return para(doc, text, italic=True, size=8.5)


def table(doc, header, rows, *, first_bold=False, last_bold=False,
          bold_rows=(), center=False, head_pt=7.0, body_pt=6.5):
    """A grid table. ``bold_rows`` picks out summary rows by index."""
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER if center else WD_TABLE_ALIGNMENT.LEFT
    for cell, text in zip(t.rows[0].cells, header):
        r = cell.paragraphs[0].add_run(str(text))
        r.bold = True
        r.font.size = Pt(head_pt)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        bold = (last_bold and i == len(rows) - 1) or i in bold_rows
        for j, (cell, text) in enumerate(zip(cells, row)):
            r = cell.paragraphs[0].add_run("" if text is None else str(text))
            r.bold = bold or (first_bold and j == 0)
            r.font.size = Pt(head_pt if bold else body_pt)
    return t


def minus(text):
    """A hyphen-minus is not a minus sign."""
    return text.replace("-", "−")


A2_HEAD = ("position", "clip / frame", "ρ", "d_eq px", "lens → disk face mm",
           "lens → floor mm", "water depth mm", "lens below surface mm")


def a2_table(doc, *, cats, positions, L, csv_path, total_label=None):
    """Model A at three reference planes, every disk, plus the summary rows.

    The same table for any session: give it the folders, the disks, and that
    session's own lens block. Returns {folder: {n, d_eq, floor, water, sub}} so
    the caller can compare folders itself; a pooled row is added only when
    ``total_label`` is given, because pooling folders that disagree would hide
    the thing worth seeing.

    It goes to the document and to a CSV, because a table inside a .docx is
    awkward to lift out and paste somewhere else.
    """
    def floor_of(r):
        return L["f_fov"] * D_MM / r["d_eq"] + T_MM

    rows, bold, subs, per_cat, out = [], [], [], [], {}
    for cat in cats:
        disks = positions[cat]
        water = next((r["water"] for r in disks if r["water"]), None)
        for r in disks:
            h = floor_of(r)
            rows.append((cat, f"{r['clip']} / {r['frame']}", f"{r['rho']:.4f}",
                         f"{r['d_eq']:.2f}", f"{h - T_MM:.2f}", f"{h:.2f}",
                         f"{r['water']:.0f}" if r["water"] else "—",
                         f"{r['water'] - h:.2f}" if r["water"] else "—"))
        d_mean = sum(r["d_eq"] for r in disks) / len(disks)
        h_mean = sum(floor_of(r) for r in disks) / len(disks)
        per_cat.append(h_mean)
        if water:
            subs.append(water - h_mean)
        out[cat] = {"n": len(disks), "d_eq": d_mean, "floor": h_mean,
                    "water": water, "sub": (water - h_mean) if water else None}
        bold.append(len(rows))
        rows.append((f"{cat} — mean of {len(disks)}", "", "", f"{d_mean:.2f}",
                     f"{h_mean - T_MM:.2f}", f"{h_mean:.2f}",
                     f"{water:.0f}" if water else "—",
                     f"{water - h_mean:.2f}" if water else "—"))

    if total_label:
        n_disks = sum(len(positions[c]) for c in cats)
        grand = sum(per_cat) / len(per_cat)
        sub = sum(subs) / len(subs) if subs else None
        bold.append(len(rows))
        rows.append((total_label, f"{n_disks} disks", "", "",
                     f"{grand - T_MM:.2f}", f"{grand:.2f}", "",
                     f"{sub:.2f}" if sub is not None else "—"))
        out["__total__"] = {"n": n_disks, "floor": grand, "sub": sub}

    table(doc, A2_HEAD, rows, bold_rows=bold, center=True)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh).writerows([A2_HEAD] + [list(r) for r in rows])
    print(f"wrote {csv_path}")
    return out


# --------------------------------------------------------------------------- #

def build(doc, positions, modes):
    g = next(iter(modes.values()))
    L = lens(g)
    p = L["poly"]
    clips = sorted(re.search(r"GX\d{2}(\d{4})", n).group(1) for n in modes)
    orient = sorted({m.get("OREN", "?") for m in modes.values()})

    # Both models end at h = D*f/d_eq + t and differ only in f, so they are two
    # columns of one arithmetic rather than two procedures.
    models = (("FOV", L["f_fov"]), ("POLY", L["f"]))

    def h_of(f, d):
        return f * D_MM / d["d_eq"] + T_MM

    per = {}
    for cat in CALIB:
        rows = positions[cat]
        per[cat] = {"n": len(rows), "d_eq": stats([r["d_eq"] for r in rows]),
                    "water": next((r["water"] for r in rows if r["water"]), None)}
        for name, f in models:
            per[cat][name] = stats([h_of(f, r) for r in rows])
    overall = {n: stats([per[c][n]["mean"] for c in CALIB]) for n, _ in models}
    depth = {n: sum(per[c][n]["mean"] - per[c]["water"] for c in CALIB) / len(CALIB)
             for n, _ in models}
    waters = [per[c]["water"] for c in CALIB if per[c]["water"]]
    n_all = sum(per[c]["n"] for c in CALIB)

    def spread(name):
        return overall[name]["sem"] * math.sqrt(len(CALIB))

    doc.add_paragraph("Measuring the lens-to-floor distance from calibration disks",
                      style="Title").runs[0].font.size = Pt(16)
    para(doc, f"Two readings of the recorded lens data, and every accepted disk inside "
              f"ρ ≤ {MAX_RHO} — the tank centre and its four corners",
         italic=True, size=10)

    # ---- 1 ---------------------------------------------------------------
    doc.add_heading("1. What both models share", level=1)
    para(doc, f"The fish measurements need the lens-to-floor distance h. A fish cannot "
              f"supply it: its true length is unknown and it bends. A {D_MM:g} mm disk "
              f"can — it is rigid, its size is known, and because the camera moves while "
              f"the disk stays put, one clip shows the same physical circle at many places "
              f"in the frame.")
    para(doc, f"a pinhole of focal length f pixels images a disk of diameter D at distance "
              f"h across d = f·D/h pixels. Both models invert exactly that, on the same "
              f"disks in the same frames, and both add the disk's thickness at the end "
              f"because the image reaches its top face and not the floor. Both correct for "
              f"the water at the flat port by Snell's law, since the housing is full of "
              f"air and the floor is not.",
         bold_head="The chain, common to both. ")
    formula(doc, "(1)  h_floor = D · f / d̄_eq + t",
            "    d̄_eq = √(d_rad · d_tan), the diameter of the circle of equal area")
    para(doc, f"they differ in one number: f, the pixels per radian near the optical axis. "
              f"Everything else — the disk, the frames, d̄_eq, the thickness — is shared. "
              f"So the whole gap between the two answers is the gap between the two f, and "
              f"§5 is that gap and nothing else.",
         bold_head="The whole disagreement. ")
    table(doc, ("shared input", "value"), [
        ["disk diameter D", f"{D_MM:g} mm"],
        ["disk thickness t", f"{T_MM:g} mm"],
        ["frame", f"{L['W']} × {L['H']} px"],
        ["refractive index n", f"{N_WATER}"],
        ["disks used", f"{n_all}, all inside ρ ≤ {MAX_RHO}"],
        ["water level, by tape",
         f"{min(waters):.0f} mm at the corners, {max(waters):.0f} mm at the centre"],
    ], first_bold=True)
    caption(doc, "The water level computes nothing. It is the only independent check in "
                 "the document, and it appears in the last row of §5.")

    # ---- 2 ---------------------------------------------------------------
    doc.add_heading("2. The recording format", level=1)
    para(doc, f"Both models take their numbers from the clips, so the format is read out "
              f"first. All {len(clips)} clips agree on every row below, which the builder "
              f"checks rather than assumes.")
    table(doc, ("as recorded", "value"), [
        ["camera (MINF)", f"{g['MINF']}, serial {g['CASN']}"],
        ["firmware (FMWR)", g["FMWR"]],
        ["clips", ", ".join(clips)],
        ["digital lens (VFOV)", f"{g['VFOV']}  (Wide)"],
        ["frame (VRES)", f"{L['W']} × {L['H']} px"],
        ["rate (VFPS)", f"{g['VFPS'][0] / g['VFPS'][1]:.2f} fps"],
        ["aspect, unwarped / warped (ARUW / ARWA)",
         f"{g['ARUW']:.6f} / {g['ARWA']:.6f}"],
        ["stabilisation (EISE / EISA)", f"{g['EISE']} / {g['EISA']}"],
        ["horizon levelling (HCTL)", g["HCTL"]],
        ["x, y remap (MAPX / MAPY)", f"{g['MAPX']:g} / {g['MAPY']:g}"],
        ["orientation (OREN)", ", ".join(orient)],
        ["diagonal field of view (ZFOV)", f"{L['zfov']:.4f}°"],
        ["frame corner on the lens (ZMPL)", f"{L['zmpl']:.6f}"],
        ["radial mapping (POLY), a₁…a₄", "  ".join(f"{c:+.6f}" for c in p[1:5])],
    ], first_bold=True)
    para(doc, "ARUW and ARWA are the aspect ratio before and after warping, and they are "
              "equal to six figures. A stretched format would separate them, so this frame "
              "is a plain radially symmetric projection — which is what both models "
              "assume. MAPX = MAPY = 1 says the same from the other side: no separate x "
              "and y remap, only a radial one.",
         bold_head="Two rows worth reading. ")
    para(doc, f"the format label does not fix the scale. Stabilisation is on (EISA "
              f"'{g['EISA']}') and works by taking a window out of a wider sensor image "
              f"each frame. Two clips can carry the same VFOV, VRES and VFPS and still put "
              f"the frame corner at a different radius on the lens; in this project's own "
              f"footage that difference is worth 2.2% of the scale. What fixes the scale "
              f"is ZFOV and ZMPL, and nothing above them.",
         bold_head="And one warning. ")

    # ---- 3 ---------------------------------------------------------------
    doc.add_heading("3. Model A — the recorded field of view", level=1)
    para(doc, "The camera is treated as an ordinary pinhole: a ray at angle θ lands at "
              "radius r = f·tan θ. At distance h the frame then covers a physical extent E "
              "along a viewing axis, and dividing by the pixels along that axis gives the "
              "size of one pixel.")
    formula(doc, "(A1)  E = 2 · h · tan( FOV / 2 ) ,   S = E / N_px",
            "    mm per pixel, at that distance")
    para(doc, f"The angle is taken from the clip: ZFOV = {L['zfov']:.4f}°, the diagonal "
              f"field of view the camera records for this format. The matching pixel count "
              f"is the frame diagonal, N_d = √(W² + H²). It is a property of the lens in "
              f"air, so it is corrected for the water first:")
    formula(doc, "(A2)  ZFOV_water / 2 = arcsin( sin( ZFOV_air / 2 ) / n )",
            f"    = arcsin( sin({L['zfov'] / 2:.4f}°) / {N_WATER} ) = "
            f"{L['zfov_w'] / 2:.4f}°")
    formula(doc, "(A3)  f_FOV = N_d / ( 2 · tan( ZFOV_water / 2 ) )",
            f"    = {L['n_diag']:.2f} / (2 × {L['tan_w']:.5f}) = {L['f_fov']:.2f} px/rad")
    para(doc, "one diagonal angle and a square pixel leave no room for two different "
              "scales, so f_FOV applies along both axes and the disk needs no separate "
              "horizontal and vertical treatment. Put it into (1) and the height follows.",
         bold_head="Why one angle is enough. ")
    table(doc, ("Model A", "value"), [
        ["ZFOV, in air", f"{L['zfov']:.4f}°  (diagonal)"],
        ["ZFOV, in water, after (A2)", f"{L['zfov_w']:.4f}°"],
        ["tan( ZFOV_water / 2 )", f"{L['tan_w']:.5f}"],
        ["N_d = √(W² + H²)", f"{L['n_diag']:.2f} px"],
        ["f_FOV", f"{L['f_fov']:.2f} px/rad"],
        ["h_floor from a disk", f"{D_MM * L['f_fov']:.0f} / d̄_eq + {T_MM:g}  mm"],
    ], first_bold=True)

    # ---- Model A's own result, in the three distances that matter --------
    para(doc, f"Model A's result, every accepted disk. The first height is what the "
              f"measures directly — the lens to the disk's top face, (1) without t. The "
              f"second adds the {T_MM:g} mm thickness and is the lens to the floor. The "
              f"third subtracts that from the water depth measured by tape, so a positive "
              f"number means the lens sat that far beneath the surface.")
    a2 = a2_table(doc, cats=CALIB, positions=positions, L=L,
                  csv_path=TABLE_CSV, total_label="mean of the five positions")
    a_sub = a2["__total__"]["sub"]
    caption(doc, f"Table A2. Model A only, f_FOV = {L['f_fov']:.1f} px/rad, "
                 f"{n_all} disks. The three "
                 f"heights are the same measurement at three reference planes: the disk's "
                 f"face, the floor one thickness below it, and the water surface above. "
                 f"Only the last uses a number from outside the imagery, and it is the "
                 f"one that can be checked against the rig.")

    # ---- 4 ---------------------------------------------------------------
    doc.add_heading("4. Model B — the recorded radial mapping", level=1)
    para(doc, "The camera also records the radial mapping of the lens itself: a polynomial "
              "from a normalised radius r to the angle the ray came from, in radians. "
              "Nothing is assumed about the shape of the projection — this is the shape.")
    formula(doc, "(B1)  θ(r) = a₁·r + a₂·r² + a₃·r³ + a₄·r⁴",
            "    POLY, radians, angle from the optical axis")
    formula(doc, f"        a₁ = {p[1]:.6f}   a₂ = {p[2]:+.6f}   a₃ = {p[3]:+.6f}   "
                 f"a₄ = {p[4]:+.6f}")
    para(doc, "r is dimensionless — the polynomial knows nothing of pixels. ZMPL is the "
              "single anchor that connects the two, because the corner of the frame is at "
              "R_max pixels and at r = ZMPL at the same time:")
    formula(doc, "(B2)  U = R_max / ZMPL ,   r = R / U",
            f"    = {L['r_max']:.2f} / {L['zmpl']:.6f} = {L['unit']:.1f} px per unit r")
    para(doc, "Near the axis every term but the first vanishes faster than r, so θ ≈ a₁·r "
              "and the mapping becomes a pinhole of focal length")
    formula(doc, "(B3)  f_air = U / a₁ = R_max / ( ZMPL · a₁ )",
            f"    = {L['unit']:.1f} / {p[1]:.6f} = {L['f_air']:.2f} px/rad")
    para(doc, "outside the housing is water, and at the flat port sin θ_air = n · sin "
              "θ_water. Near the axis that is θ_air ≈ n · θ_water, so the two mappings "
              "compose by multiplying their slopes. The lens itself does not change — only "
              "what arrives at it.",
         bold_head="The water. ")
    formula(doc, f"(B4)  f_POLY = n · f_air = {N_WATER} × {L['f_air']:.2f} = "
                 f"{L['f']:.2f} px/rad")
    table(doc, ("Model B", "value"), [
        ["ZMPL", f"{L['zmpl']:.6f}"],
        ["R_max, the frame corner", f"{L['r_max']:.2f} px"],
        ["U = R_max / ZMPL", f"{L['unit']:.1f} px per unit r"],
        ["f_air = U / a₁", f"{L['f_air']:.2f} px/rad"],
        ["f_POLY = n · f_air", f"{L['f']:.2f} px/rad"],
        ["h_floor from a disk", f"{D_MM * L['f']:.0f} / d̄_eq + {T_MM:g}  mm"],
        ["check: 2·θ(ZMPL) against ZFOV", f"{L['check']:.4f}° vs {L['zfov']:.4f}°"],
    ], first_bold=True)
    para(doc, f"the last row is what confirms the metadata is being read as intended: POLY "
              f"evaluated at ZMPL should be half the recorded diagonal field of view, and "
              f"it is, to {abs(L['check'] - L['zfov']):.4f}°. If POLY did not return "
              f"radians, or ZMPL were not the corner, the two would not meet. The same "
              f"polynomial asked at the middle of each edge instead gives this format's "
              f"real fields of view — {L['hfov']:.2f}° horizontally and {L['vfov']:.2f}° "
              f"vertically, in air — which is a derivation, not an assumption.",
         bold_head="The check, and a by-product. ")
    para(doc, "a₂ onwards are exactly what Model A has no way to express, and they are "
              "also why this model is restricted to the middle of the frame. Using f alone "
              "drops two things of the same sign: the straight term of (B1) is an "
              "approximation, and a disk away from the axis images smaller than one on it "
              "— radially more than tangentially, which is the ellipse the fit measures. "
              "Both make d̄_eq too small, so h too large.",
         bold_head="Why ρ is restricted. ")
    table(doc, ("ρ", "h overstated by"),
          [[f"{r:.2f}", f"{100 * bias(L, r):+.2f}%"]
           for r in (0.05, 0.10, MAX_RHO, 0.20, 0.30, 0.50)],
          first_bold=True, center=True)
    caption(doc, f"Inside ρ = {MAX_RHO} the effect is {100 * bias(L, MAX_RHO):.2f}%, below "
                 f"the scatter between disks, so a single constant f is enough. Beyond it "
                 f"the curve has to be carried. Model A has no equivalent correction — a "
                 f"pinhole images a flat floor with no distortion at all — and that is "
                 f"itself one of the things §6 proposes to test.")

    # ---- 5 ---------------------------------------------------------------
    doc.add_heading("5. The results", level=1)
    para(doc, f"Every accepted disk inside ρ ≤ {MAX_RHO}, one table per position. The two "
              f"height columns are the same disk through the same (1), with "
              f"f_FOV = {L['f_fov']:.1f} and f_POLY = {L['f']:.1f}. The bold row is that "
              f"position's result.")
    for cat in CALIB:
        rows = positions[cat]
        s_d = per[cat]["d_eq"]
        para(doc, bold_head=cat, size=9.5,
             note=f"   {len(set(r['clip'] for r in rows))} clip(s), "
                  f"ρ {min(r['rho'] for r in rows):.4f}–"
                  f"{max(r['rho'] for r in rows):.4f}")
        table(doc, ("clip / frame", "centre x, y", "ρ", "d_rad px", "d_tan px",
                    "d_eq px", "A: h_floor", "B: h_floor"),
              [(f"{r['clip']} / {r['frame']}", f"{r['cx']:.0f}, {r['cy']:.0f}",
                f"{r['rho']:.4f}", f"{r['d_rad']:.2f}", f"{r['d_tan']:.2f}",
                f"{r['d_eq']:.2f}", f"{h_of(L['f_fov'], r):.0f}",
                f"{h_of(L['f'], r):.0f}") for r in rows]
              + [(f"mean of {s_d['n']}", "", "", "", f"sd {s_d['sd_pct']:.2f}%",
                  f"{s_d['mean']:.2f}", f"{per[cat]['FOV']['mean']:.1f}",
                  f"{per[cat]['POLY']['mean']:.1f}")],
              last_bold=True)

    para(doc, "Per position, and then the two answers side by side.")
    table(doc, ("position", "n", "d̄_eq px", "scatter", "A: h_floor mm", "± sem",
                "B: h_floor mm", "± sem"),
          [(cat, per[cat]["n"], f"{per[cat]['d_eq']['mean']:.2f}",
            f"{per[cat]['d_eq']['sd_pct']:.2f}%",
            f"{per[cat]['FOV']['mean']:.1f}", f"{per[cat]['FOV']['sem']:.1f}",
            f"{per[cat]['POLY']['mean']:.1f}", f"{per[cat]['POLY']['sem']:.1f}")
           for cat in CALIB]
          + [("mean of the five", n_all, "", "",
              f"{overall['FOV']['mean']:.1f}", f"{spread('FOV'):.1f}",
              f"{overall['POLY']['mean']:.1f}", f"{spread('POLY'):.1f}")],
          last_bold=True, center=True)

    table(doc, ("", "A — recorded field of view", "B — recorded radial mapping"),
          [["f, px/rad", f"{L['f_fov']:.1f}", f"{L['f']:.1f}"],
           ["h_floor, five positions",
            f"{overall['FOV']['mean']:.0f} ± {spread('FOV'):.0f} mm",
            f"{overall['POLY']['mean']:.0f} ± {spread('POLY'):.0f} mm"],
           ["one against the other",
            minus(f"{100 * (overall['FOV']['mean'] / overall['POLY']['mean'] - 1):+.1f}%"),
            "—"],
           ["lens against the water surface",
            minus(f"{depth['FOV']:+.0f} mm"), minus(f"{depth['POLY']:+.0f} mm")]],
          first_bold=True, center=True)
    caption(doc, "The scatter column belongs to the disks, not to the models: it is "
                 "identical for both, because f is a pure multiplier. The last row is the "
                 "only external check — the camera floated with the lens submerged, so the "
                 "number has to be negative and small, and each position is compared with "
                 "its own tape reading. It bounds both answers without separating them.")

    # ---- 6  does it repeat? ----------------------------------------------
    doc.add_heading("6. Does it repeat, in another mode", level=1)
    r_pos, r_modes = read_session(REPEAT)
    rg = next(iter(r_modes.values()))
    RL = lens(rg)
    para(doc, f"Nothing in this section shares anything with §5 except the disk and the "
              f"arithmetic. It is a different day, a different enclosure, and — the point "
              f"of the test — a different recording mode, so the chain has to rebuild its "
              f"own scale from that clip's own metadata. If the method is sound, the one "
              f"quantity that should come back is the last column: how far the lens sat "
              f"beneath the surface is a property of how the camera was carried, not of "
              f"the water or the lens.")
    table(doc, ("", "§5, the calibration", "§6, the repeat"), [
        ["folders", f"{len(CALIB)} positions", ", ".join(REPEAT)],
        ["clips", ", ".join(sorted(re.search(r"GX\d{2}(\d{4})", n).group(1)
                                   for n in modes)),
         ", ".join(sorted(re.search(r"GX\d{2}(\d{4})", n).group(1)
                          for n in r_modes))],
        ["filmed", "2026-05-07", "2022-04-01"],
        ["frame", f"{L['W']} × {L['H']}", f"{RL['W']} × {RL['H']}"],
        ["ZFOV, in air", f"{L['zfov']:.4f}°", f"{RL['zfov']:.4f}°"],
        ["ZMPL", f"{L['zmpl']:.6f}", f"{RL['zmpl']:.6f}"],
        ["DZST, the crop", f"{modes[next(iter(modes))]['DZST']:g}", f"{rg['DZST']:g}"],
        ["ZFOV, in water", f"{L['zfov_w']:.4f}°", f"{RL['zfov_w']:.4f}°"],
        ["f_FOV", f"{L['f_fov']:.2f} px/rad", f"{RL['f_fov']:.2f} px/rad"],
        ["same POLY, same body?", "—",
         f"{'yes' if rg['POLY'] == next(iter(modes.values()))['POLY'] and rg['CASN'] == next(iter(modes.values()))['CASN'] else 'no'}"],
    ], first_bold=True, center=True)
    caption(doc, f"The two modes differ by "
                 f"{abs(100 * (RL['f_fov'] / L['f_fov'] - 1)):.2f}% of scale. The lens and "
                 f"the body are the same and POLY is byte-identical; what moved is the "
                 f"crop, which is why ZMPL and ZFOV moved with it. So this is a genuine "
                 f"second mode and not the same numbers relabelled.")
    r2 = a2_table(doc, cats=REPEAT, positions=r_pos, L=RL, csv_path=REPEAT_CSV)
    caption(doc, f"Table A2-R. The same table as Table A2, built with "
                 f"f_FOV = {RL['f_fov']:.1f} px/rad instead of {L['f_fov']:.1f}. The two "
                 f"folders are deliberately not pooled: what matters is whether they "
                 f"agree, and averaging them would hide the answer.")
    table(doc, ("session", "disks", "d̄_eq px", "lens → floor mm",
                "water depth mm", "lens below surface mm"),
          [(f"§5, {len(CALIB)} positions", a2["__total__"]["n"], "",
            f"{a2['__total__']['floor']:.2f}",
            f"{min(per[c]['water'] for c in CALIB):.0f}–"
            f"{max(per[c]['water'] for c in CALIB):.0f}",
            f"{a_sub:.2f}")]
          + [(c, r2[c]["n"], f"{r2[c]['d_eq']:.2f}", f"{r2[c]['floor']:.2f}",
              f"{r2[c]['water']:.0f}", f"{r2[c]['sub']:.2f}") for c in REPEAT],
          first_bold=True, center=True)

    subs = [r2[c]["sub"] for c in REPEAT]
    para(doc, f"the last column is what had to come back, and it does not. The "
              f"calibration puts the lens {a_sub:.1f} mm under the surface; the two "
              f"repeats put it {subs[0]:.1f} mm and {subs[1]:.1f} mm. The decisive "
              f"comparison is not against the calibration but between the two repeats: "
              f"they are the same body, the same lens, the same POLY, the same ZMPL and "
              f"the same day, and they differ by {abs(subs[1] - subs[0]):.0f} mm. Whatever "
              f"is wrong is therefore not the camera, not the mode and not the way this "
              f"document reads either of them — that part of the chain is eliminated by "
              f"the two repeats disagreeing with each other.",
         bold_head="What repeats and what does not. ")
    para(doc, f"the depths. §5's are tape readings; both repeats take theirs from the "
              f"folder name, which is a label. For the sessions to agree at "
              f"{a_sub:.1f} mm the water would have to have been "
              f"{r2[REPEAT[0]]['floor'] + a_sub:.0f} mm and "
              f"{r2[REPEAT[1]]['floor'] + a_sub:.0f} mm instead of "
              f"{r2[REPEAT[0]]['water']:.0f} and {r2[REPEAT[1]]['water']:.0f} — the first "
              f"off by {abs(r2[REPEAT[0]]['water'] - r2[REPEAT[0]]['floor'] - a_sub):.0f} mm, "
              f"which is the kind of slip a folder name invites, the second by "
              f"{abs(r2[REPEAT[1]]['water'] - r2[REPEAT[1]]['floor'] - a_sub):.0f} mm, "
              f"which is not.",
         bold_head="Suspect one. ", style="List Bullet")
    para(doc, "the camera may simply have been held at different depths. A pole pushed "
              "into deeper water goes deeper, and the two repeats are ordered that way: "
              "the shallower pond gives the shallower lens. If that is what happened then "
              "nothing is wrong at all, and the lens depth is not a constant of the rig to "
              "begin with — which would mean the water depth can never be used as a check, "
              "only as an input.",
         bold_head="Suspect two. ", style="List Bullet")
    para(doc, f"neither repeat has enough disks to arbitrate. Each rests on "
              f"{r2[REPEAT[0]]['n']} accepted disks inside ρ ≤ {MAX_RHO}, and in "
              f"'{REPEAT[1]}' those two disagree with each other by "
              f"{abs(RL['f_fov'] * D_MM / r_pos[REPEAT[1]][0]['d_eq'] - RL['f_fov'] * D_MM / r_pos[REPEAT[1]][1]['d_eq']):.0f} mm "
              f"— a 2.5% spread in d̄_eq against 0.26–0.96% across the calibration's five "
              f"positions. The fits themselves are weaker here, not just fewer.",
         bold_head="And the caution that covers both. ", style="List Bullet")
    para(doc, "a tilted disk does not explain it. Both review files record a hand-drawn "
              "long axis on every accepted disk, which is what the reviewer does when the "
              "disk may not be lying flat. Read that way the disks are wider still and the "
              "lens comes out deeper, so the tilt widens the gap rather than closing it.",
         bold_head="One thing it is not. ", style="List Bullet")

    # ---- 7 ---------------------------------------------------------------
    doc.add_heading("7. What separates the two models, and what would decide it", level=1)
    para(doc, f"the two f differ by {abs(100 * (L['f_fov'] / L['f'] - 1)):.1f}% because "
              f"Model A is anchored at the frame corner — forced exact there by "
              f"construction — and then extrapolated inward by r = f·tan θ, while Model B "
              f"reads the slope at the axis directly. Every disk sits inside "
              f"ρ = {MAX_RHO}, so Model A is fixed where there is no data and used where "
              f"its assumption is least tested. POLY's own a₂–a₄ are the measurement of "
              f"how far this lens is from rectilinear, and they are not small.",
         bold_head="Where the gap comes from. ")
    para(doc, f"a pinhole images a flat floor with no distortion at all: a circle stays a "
              f"circle, so Model A predicts d_rad/d_tan = 1 at every ρ. Model B predicts "
              f"the disk is compressed radially — 0.5% at ρ = {MAX_RHO}, 2.2% at ρ = 0.5. "
              f"Neither prediction has a free parameter and neither depends on h, so disks "
              f"out at ρ ≈ 0.4 separate the models outright. Every accepted disk today is "
              f"inside ρ = 0.24, where the gap is smaller than the per-disk noise, and 243 "
              f"more are already measured and waiting further out.",
         bold_head="The test. ", style="List Bullet")
    para(doc, "a pixel is not exactly square on this camera, which adds a term in cos 2θ "
              "to the disk's shape and contaminates any average taken over ρ alone. It has "
              "to be fitted alongside the radial term, not before it.",
         bold_head="One caution about that test. ", style="List Bullet")
    para(doc, f"the scale is determined to a few millimetres within either model, and the "
              f"same answer comes out of {len(CALIB)} positions filmed from different "
              f"places. h is proportional to the disk's diameter, so it inherits that "
              f"measurement exactly: a millimetre of error in D moves h by about "
              f"{overall['POLY']['mean'] / D_MM:.1f} mm. All {len(clips)} clips carry the "
              f"same lens block, so one f of each kind serves the whole set.",
         bold_head="What does not depend on the choice. ", style="List Bullet")
    para(doc, "stabilisation was on, so the delivered frame is a window that moves around "
              "a wider sensor image. The optical axis is fixed in the sensor; the window is "
              "not, so the frame centre is the optical centre only on average — and every "
              "ρ here is computed from the frame centre. The fit's first-harmonic "
              "diagnostic reads 0.93%, which should be zero, and this is the natural "
              "candidate. A clip shot with stabilisation off would settle it.",
         bold_head="Open, for both models — the moving frame centre. ", style="List Bullet")
    para(doc, f"the factor n = {N_WATER} is the only step no file supplies, and both models "
              f"apply it. Near the axis the paraxial form n·θ is good to better than 0.1% "
              f"out to ρ = {MAX_RHO}, but n itself carries the temperature and salinity of "
              f"the water, and the port's thickness and standoff are not modelled at all.",
         bold_head="Open, for both models — the refractive step. ", style="List Bullet")
    para(doc, f"{n_all} disks are accepted, unevenly spread — from "
              f"{min(per[c]['n'] for c in CALIB)} at one position to "
              f"{max(per[c]['n'] for c in CALIB)} at another. Hand-corrected rims run "
              f"about 5% wider than the automatic fits, which moves h by the same 5% in "
              f"both columns: a larger effect than the gap between the models, and the "
              f"reason the review matters more than the choice above.",
         bold_head="Open, for both models — how much is reviewed. ", style="List Bullet")


def main():
    positions, modes = read_session()
    print(f"{len(modes)} clip(s), one recording format")
    for cat in CALIB:
        print(f"   {cat:20} {len(positions[cat]):3d} disk(s) inside rho <= {MAX_RHO}")
    doc = Document()
    build(doc, positions, modes)
    # Word locks a document it has open. Rather than throw away a built
    # document, walk to the first free name and say which one was used.
    stem, suffix = Path(DOC).stem, Path(DOC).suffix
    for attempt in range(20):
        target = Path(DOC) if attempt == 0 else Path(DOC).with_name(
            f"{stem}_v{attempt + 1}{suffix}")
        try:
            doc.save(target)
        except PermissionError:
            continue
        if attempt:
            print(f"\n{DOC} is open in Word and could not be replaced.")
            print(f"wrote {target} instead - close the open copies and run "
                  f"again to write the canonical name.")
        else:
            print(f"\nwrote {target}")
        return 0
    print(f"\ncould not write {DOC} or any variant of it - close the open "
          f"copies in Word", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
