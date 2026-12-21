#!/usr/bin/env python3
"""Local web app to check and correct the fitted disks.

Run:
    python review.py --out output       # then open http://127.0.0.1:5055

Browse by position, step through the frames of a clip, and drag the four
handles to correct the ellipse. Everything the analysis uses - the radius from
the optical centre, the width along that radius and across it - is recomputed
from the corrected ellipse on save, so what you see is what gets fitted.

The correction is not a formality. A rim fit can be pulled off by a ripple, a
shadow, or the disk leaving the frame, and the resulting ellipse still looks
like a plausible number in a table. At the frame edge the two cases - a real
lens stretch and a botched fit - produce the same shape, and only a person
looking at the picture can tell them apart.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from flask import (Flask, abort, jsonify, request, send_file,
                   send_from_directory)

from diskmeasure import field as fieldmod
from diskmeasure import gpmf, height, store
from diskmeasure.geometry import (constrain_to_radial, disk_geometry,
                                  semi_diameter)

app = Flask(__name__)
STARTED = __import__("time").strftime("%Y-%m-%d %H:%M:%S")
OUT_ROOT = Path("output")
RAW_ROOT = Path("raw_videos")
DATA_FILE = Path("disk data.txt")
WEB_DIR = Path(__file__).parent / "web"

# Full frames are served at reviewing size, not native size. 1600 px wide is
# enough to see where the disk sits and to zoom into its rim, at a tenth of the
# bytes of the original 5312 px.
FULL_WIDTH = 1600


def _meta_path(position: str, clip: str) -> Path:
    p = OUT_ROOT / position / clip / "measure.json"
    if not p.exists():
        abort(404)
    return p


def _load(position: str, clip: str) -> dict:
    path = _meta_path(position, clip)
    meta = json.loads(path.read_text(encoding="utf-8"))
    changed = store.ensure_fields(meta)
    changed = store.sort_frames(meta) or changed
    if changed:
        store.save_meta(path, meta)
    return meta


def _mark_suspect(meta: dict) -> dict:
    """Score each frame by how far its disk is from the rest of the clip's.

    The disk never changed size, so within one clip every frame should read
    nearly the same number of pixels - the few percent of drift the lens
    accounts for, and no more. A frame that is 40% off is not a distorted
    disk, it is a rim fit that caught a shadow or a tank seam, and it costs the
    fit more than a hundred good frames earn it.

    The reference is the median, not the mean, so the bad frames cannot hide
    themselves by dragging the thing they are compared against. The score is
    not stored: it is a view of the data, recomputed on every read, so
    correcting one frame immediately re-scores the rest.
    """
    vals = [(r.get("d_radial_px", 0) + r.get("d_tangential_px", 0)) / 2
            for r in meta.get("frames", [])]
    good = sorted(v for v in vals if v and math.isfinite(v))
    if not good:
        return meta
    med = good[len(good) // 2]
    for r, v in zip(meta["frames"], vals):
        r["off_pct"] = round(100 * (v / med - 1), 2) if med and v else None
        r["suspect"] = bool(r["off_pct"] is not None and abs(r["off_pct"]) > 4.0)
    return meta


@app.route("/")
def index():
    """The page, deliberately never cached.

    index.html is edited while the app is running and reloaded by hand. A
    browser holding an older copy shows an interface that looks current and
    quietly lacks whatever was just added, which is a very expensive kind of
    confusion to debug. It is one small file on localhost; re-sending it costs
    nothing worth having.
    """
    resp = send_from_directory(WEB_DIR, "index.html")
    resp.headers["Cache-Control"] = "no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    return resp


# Bumped whenever the page starts relying on a route this file has just
# gained. The page compares it with its own and refuses to pretend.
API_LEVEL = 2


@app.route("/api/level")
def api_level():
    return jsonify({"level": API_LEVEL, "started": STARTED})


@app.route("/api/config")
def api_config():
    root = Path(OUT_ROOT)
    data = store.read_disk_data(DATA_FILE) if DATA_FILE.exists() else {}
    return jsonify({"out_root": str(root.resolve()) if root.exists() else str(root),
                    "exists": root.exists(), "disk": data})


@app.route("/api/positions")
def api_positions():
    """The five categories, each with its clips and how far the review has got."""
    by: dict = {}
    for pos, clip, _, meta in store.iter_sets(OUT_ROOT):
        by.setdefault(pos, []).append({"clip": clip, **store.counts(meta),
                                       "water_level_mm": meta.get("water_level_mm")})
    order = {p: i for i, p in enumerate(store.POSITIONS)}
    return jsonify([{"position": p, "clips": c}
                    for p, c in sorted(by.items(),
                                       key=lambda kv: order.get(kv[0], 99))])


# The lens block is read from the clip's own GPMF box and cached, because
# reading it walks the MP4 box tree and the answer never changes for a file.
_LENS_CACHE: dict = {}

# Water to air at the flat port. The one number no file supplies; it has to
# match the value the rest of the project uses.
N_WATER = 1.333


def _lens(meta: dict):
    """POLY, ZMPL and what they imply, for the clip this review file came from.

    Returned to the browser so it can put an angle on the pixel under the
    cursor. None when the clip cannot be reached or carries no lens block - a
    review file seeded from loose stills, or a re-encoded clip - and the readout
    simply does not appear.
    """
    name = meta.get("video") or ""
    if name in _LENS_CACHE:
        return _LENS_CACHE[name]
    clip = Path(meta.get("source_path") or "")
    if not clip.is_file():
        clip = next(RAW_ROOT.rglob(name), None) if name else None
    out = None
    if clip is not None and clip.is_file():
        try:
            g = gpmf.settings(clip)
        except Exception:
            g = {}
        if g.get("POLY") and g.get("ZMPL") and g.get("VRES"):
            w, h = (int(x) for x in g["VRES"])
            poly = [float(c) for c in g["POLY"]]
            zmpl = float(g["ZMPL"])
            r_max = math.hypot((w - 1) / 2, (h - 1) / 2)
            unit = r_max / zmpl
            out = {"clip": clip.name, "w": w, "h": h,
                   "cx0": (w - 1) / 2, "cy0": (h - 1) / 2,
                   "r_max": r_max, "unit": unit, "zmpl": zmpl,
                   "zfov": float(g["ZFOV"]), "poly": poly, "n": N_WATER,
                   "f_air": unit / poly[1], "f": N_WATER * unit / poly[1]}
    _LENS_CACHE[name] = out
    return out


MEASURES_XLSX = Path("mesures.xlsx")

# A-F are the columns the sheet already had and are left exactly as they were.
# G-L are the same two clicks put through the other model, and M onwards is
# provenance. Both heights stay live Excel formulas rather than baked numbers,
# so every input is visible and can be changed in the sheet.
MEAS_HEAD = ("d [mm]", "T1", "PHI1", "T2", "PHI2", "H",
             "d_px", "Nd_px", "ZFOV_air", "n", "H_FOV", "H / H_FOV",
             "position", "clip", "frame", "x1", "y1", "x2", "y2", "when")

# The law of cosines on the floor, with the angles taken through the whole
# polynomial. Exact at any distance from the axis.
MEAS_FORMULA = ("=A{r}/SQRT(TAN(RADIANS(B{r}))^2+TAN(RADIANS(D{r}))^2"
                "-2*TAN(RADIANS(B{r}))*TAN(RADIANS(D{r}))"
                "*COS(RADIANS(C{r}-E{r})))")

# The same two points read as a pinhole: the recorded diagonal field of view,
# refracted at the port, with the frame diagonal as the pixel count. It needs
# only the chord in pixels, so it cannot see where in the frame the disk sat.
MEAS_FOV_FORMULA = ("=A{r}*H{r}/(2*G{r}"
                    "*TAN(ASIN(SIN(RADIANS(I{r}/2))/J{r})))")
MEAS_RATIO_FORMULA = "=F{r}/K{r}"

# The same two clicks read the other way round: the height is given and the
# length between the points is the answer. Column A is the assumed height, and
# it is meant to be edited - every length in the row follows it.
LENGTHS_XLSX = Path("D mesures.xlsx")
DEFAULT_H_MM = 500.0

LEN_HEAD = ("h [mm]", "T1", "PHI1", "T2", "PHI2", "L_POLY",
            "d_px", "Nd_px", "ZFOV_air", "n", "L_FOV", "L_POLY / L_FOV",
            "position", "clip", "frame", "x1", "y1", "x2", "y2", "when")

# the chord between two rays that meet a plane h away, exactly
LEN_POLY_FORMULA = ("=A{r}*SQRT(TAN(RADIANS(B{r}))^2+TAN(RADIANS(D{r}))^2"
                    "-2*TAN(RADIANS(B{r}))*TAN(RADIANS(D{r}))"
                    "*COS(RADIANS(C{r}-E{r})))")

# one pixel covers 2*h*tan(ZFOV_water/2)/Nd mm at that plane, so a chord of
# d_px pixels is that many times longer
LEN_FOV_FORMULA = ("=G{r}*2*A{r}"
                   "*TAN(ASIN(SIN(RADIANS(I{r}/2))/J{r}))/H{r}")
LEN_RATIO_FORMULA = "=F{r}/K{r}"


def _append_row(path: Path, head, values):
    """Add one row to a sheet, creating it and repairing its header first."""
    import openpyxl

    if path.exists():
        wb = openpyxl.load_workbook(path)
        ws = wb.worksheets[0]
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
    for i, name in enumerate(head, 1):
        if ws.cell(row=1, column=i).value != name:
            ws.cell(row=1, column=i, value=name)
    row = max(ws.max_row + 1, 2)
    for i, v in enumerate(values(row), 1):
        ws.cell(row=row, column=i, value=v)
    try:
        wb.save(path)
    except PermissionError:
        abort(423, f"{path} is open in Excel - close it and click again")
    return row


def _ray(lens, x, y):
    """The angle and azimuth of the ray through one pixel, in degrees.

    theta is taken through the whole polynomial, not its linear term, and then
    refracted at the flat port. Azimuth is preserved exactly by a rotationally
    symmetric lens, so it is read straight off the pixel offset.
    """
    dx, dy = x - lens["cx0"], y - lens["cy0"]
    r = math.hypot(dx, dy) / lens["unit"]
    t_air = sum(c * r ** i for i, c in enumerate(lens["poly"]))
    s = math.sin(t_air) / lens["n"]
    t_water = math.asin(s) if abs(s) <= 1 else float("nan")
    return math.degrees(t_water), math.degrees(math.atan2(dy, dx))


@app.route("/api/measure", methods=["POST"])
def api_measure():
    """Two clicked points -> one row in each spreadsheet.

    The same pair of rays is read both ways round, and each way is read by both
    models, so one click gives four numbers that can be set against each other.

    Given the disk's true diameter, the height follows from the law of cosines
    on the floor: two points at angles T1, T2 and azimuths PHI1, PHI2 sit
    h*tan(T) from the axis, so the chord between them is h*sqrt(tan^2 T1 +
    tan^2 T2 - 2 tan T1 tan T2 cos(PHI1-PHI2)). Given a height instead, the same
    expression run forwards gives the length. Neither is paraxial: the whole
    polynomial and the exact tangent are used, so a disk far off the axis is
    worth as much as one on it.

    The pinhole reading of the recorded field of view is written beside each,
    as a live formula rather than a baked number, so every input stays visible.
    """
    b = request.get_json(force=True) or {}
    meta = _load(b["position"], b["clip"])
    lens = _lens(meta)
    if not lens or not lens.get("poly"):
        abort(400, "no lens block for this clip - cannot turn pixels into angles")

    t1, p1 = _ray(lens, float(b["x1"]), float(b["y1"]))
    t2, p2 = _ray(lens, float(b["x2"]), float(b["y2"]))
    d_mm = float(b.get("d_mm") or meta.get("diameter_mm") or 43.6)
    h_mm = float(b.get("h_mm") or DEFAULT_H_MM)

    d_px = math.hypot(float(b["x2"]) - float(b["x1"]),
                      float(b["y2"]) - float(b["y1"]))
    n_diag = math.hypot(lens["w"], lens["h"])
    half_w = math.asin(math.sin(math.radians(lens["zfov"] / 2)) / lens["n"])

    # the geometric factor both sheets turn on: chord = h * k
    k = math.sqrt(max(0.0,
                      math.tan(math.radians(t1)) ** 2
                      + math.tan(math.radians(t2)) ** 2
                      - 2 * math.tan(math.radians(t1))
                      * math.tan(math.radians(t2))
                      * math.cos(math.radians(p1 - p2))))
    mm_per_px = 2 * math.tan(half_w) / n_diag        # per unit of h

    h_poly = d_mm / k if k else None                 # known length -> height
    h_fov = d_mm / (d_px * mm_per_px) if d_px else None
    l_poly = h_mm * k                                # known height -> length
    l_fov = d_px * mm_per_px * h_mm

    common = [round(t1, 4), round(p1, 2), round(t2, 4), round(p2, 2)]
    tail = [b["position"], b["clip"], b.get("frame", ""),
            round(float(b["x1"]), 1), round(float(b["y1"]), 1),
            round(float(b["x2"]), 1), round(float(b["y2"]), 1),
            __import__("time").strftime("%Y-%m-%d %H:%M:%S")]
    lensvals = [round(d_px, 2), round(n_diag, 2), round(lens["zfov"], 4),
                lens["n"]]

    row_h = _append_row(
        MEASURES_XLSX, MEAS_HEAD,
        lambda r: [d_mm] + common + [MEAS_FORMULA.format(r=r)] + lensvals
                  + [MEAS_FOV_FORMULA.format(r=r),
                     MEAS_RATIO_FORMULA.format(r=r)] + tail)
    row_l = _append_row(
        LENGTHS_XLSX, LEN_HEAD,
        lambda r: [h_mm] + common + [LEN_POLY_FORMULA.format(r=r)] + lensvals
                  + [LEN_FOV_FORMULA.format(r=r),
                     LEN_RATIO_FORMULA.format(r=r)] + tail)

    return jsonify({"t1": t1, "phi1": p1, "t2": t2, "phi2": p2, "d_px": d_px,
                    "d_mm": d_mm, "h": h_poly, "h_fov": h_fov, "row": row_h,
                    "h_mm": h_mm, "l_poly": l_poly, "l_fov": l_fov,
                    "row_len": row_l,
                    "files": [str(MEASURES_XLSX), str(LENGTHS_XLSX)]})


@app.route("/api/clip/<position>/<clip>")
def api_clip(position, clip):
    meta = _mark_suspect(_load(position, clip))
    meta["lens"] = _lens(meta) or meta.get("lens")
    return jsonify(meta)


@app.route("/api/coverage/<position>")
def api_coverage(position):
    """Every disk ever measured at one position, in one picture's worth of data.

    A calibration clip is a camera wandering over a stationary disk, so the
    frames of one position are really one experiment: the same 50 mm circle
    photographed at a few hundred places in the frame. Read one frame at a time
    that is invisible. Read together it shows what the fit is actually standing
    on - which parts of the frame were sampled at all, where the coverage runs
    out, and whether the disks that disagree with their neighbours are
    scattered at random or bunched in one corner.

    That last question is the one that matters. Distortion is smooth: nearby
    disks must read nearly the same size. A lone outlier surrounded by
    agreeing neighbours is a broken fit; a whole region reading low together is
    the lens.
    """
    frames = []
    med_by_clip = {}
    for pos, clip, _, meta in store.iter_sets(OUT_ROOT):
        if pos != position:
            continue
        _mark_suspect(meta)
        vals = sorted(r["d_mean_px"] for r in meta.get("frames", [])
                      if r.get("d_mean_px"))
        med_by_clip[clip] = vals[len(vals) // 2] if vals else None
        for r in meta.get("frames", []):
            e = r["ellipse"]
            ell = ((e["cx"], e["cy"]), (e["d1"], e["d2"]), e["angle"])
            # The ellipse is stored on the radial axes, but the frame axes are
            # what a non-square pixel grid acts on, so both projections are
            # reported and the table can show them side by side.
            frames.append({
                "clip": clip, "name": r["name"], "ellipse": e,
                "rho": r.get("rho"), "d_mean_px": r.get("d_mean_px"),
                "d_radial_px": r.get("d_radial_px"),
                "d_tangential_px": r.get("d_tangential_px"),
                "d_x_px": 2 * semi_diameter(ell, (1.0, 0.0)),
                "d_y_px": 2 * semi_diameter(ell, (0.0, 1.0)),
                "axis_ratio": r.get("axis_ratio"), "status": r.get("status"),
                "off_pct": r.get("off_pct"), "suspect": r.get("suspect"),
                "frame_size": meta.get("frame_size"),
            })
    if not frames:
        abort(404, f"no measured clips at position {position!r}")
    fs = next((f["frame_size"] for f in frames if f["frame_size"]), [5312, 2988])
    return jsonify({"position": position, "frame_size": fs,
                    "inscribed_rho": height.inscribed_rho(fs),
                    "median_px": med_by_clip, "frames": frames})


@app.route("/api/field")
def api_field():
    """The magnification field: every disk normalised against its own clip's centre.

    This is the plot the whole calibration reduces to. Everything before it -
    detection, review, the ellipse constraint - exists to put honest points on
    these two curves.
    """
    positions = request.args.getlist("position") or None
    accepted = request.args.get("accepted", "1") != "0"
    try:
        max_rho = float(request.args.get("max_rho", 0.7))
        base_rho = float(request.args.get("baseline_rho", fieldmod.BASELINE_RHO))
    except ValueError:
        abort(400, "max_rho and baseline_rho must be numbers")

    group_by = "clip" if request.args.get("group_by") == "clip" else "position"

    # What the picker offers, and how much of it is usable - reported whether or
    # not a fit comes out, so an empty plot can always explain itself.
    avail = []
    for pos, clip, _, meta in store.iter_sets(OUT_ROOT):
        row = next((a for a in avail if a["position"] == pos), None)
        if row is None:
            row = {"position": pos, "accepted": 0, "total": 0,
                   "experiment": bool(meta.get("experiment"))}
            avail.append(row)
        c = store.counts(meta)
        row["accepted"] += c[store.ACCEPTED]
        row["total"] += c["total"]

    disks = fieldmod.collect(OUT_ROOT, positions=positions,
                             accepted_only=accepted, max_rho=max_rho)
    if len(disks) < fieldmod.MIN_FIT:
        return jsonify({"n": len(disks), "fit": None, "available": avail,
                        "note": f"only {len(disks)} disk(s) pass this filter; "
                                f"{fieldmod.MIN_FIT} are needed"})
    f = fieldmod.fit(disks, baseline_rho=base_rho, group_by=group_by)
    if f is None:
        return jsonify({"n": len(disks), "fit": None, "available": avail,
                        "note": f"no group has {fieldmod.MIN_BASELINE} usable "
                                "disks to form a baseline"})
    held = fieldmod.leave_one_clip_out(disks, baseline_rho=base_rho,
                                       group_by=group_by)
    de = request.args.get("deanisotropy") == "1"
    return jsonify({
        "n": f.n,
        "points": fieldmod.points(disks, f.baselines, f.eps if de else 0.0,
                                  group_by),
        "fit": {
            "k1": f.k1, "k1_se": f.k1_se,
            "eps": f.eps, "eps_se": f.eps_se,
            "eta": f.eta, "eta_se": f.eta_se,
            "k1_size": f.k1_size, "k1_size_se": f.k1_size_se,
            "k1_shape": f.k1_shape, "k1_shape_se": f.k1_shape_se,
            "rms_pct": f.rms_pct, "first_harmonic": f.first_harmonic,
            "held_out": (sum(held.values()) / len(held)) if held else None,
            "held_out_by_clip": held,
            "baselines": f.baselines, "baseline_n": f.baseline_n,
            "baseline_rho_used": f.baseline_rho_used,
            "clip_spread_pct": f.clip_spread_pct, "group_by": f.group_by,
        },
        "baseline_rho": base_rho, "max_rho": max_rho, "available": avail,
        "positions": positions,
    })


@app.route("/api/height/<position>", methods=["POST"])
def api_height(position):
    """The lens-to-floor distance from the disks in a chosen part of the frame.

    The region is the whole point. Near the optical centre the lens does
    nothing and a 50 mm disk reads its true size; out at the edge it is a
    couple of percent off, and a height averaged over everything inherits that
    error without ever mentioning it. Letting the region be drawn by hand makes
    the choice visible and reversible.
    """
    payload = request.get_json(force=True) or {}
    records, frame_size, depth, diam, thick = [], None, None, 50.0, 5.0
    for pos, clip, _, meta in store.iter_sets(OUT_ROOT):
        if pos != position:
            continue
        frame_size = frame_size or meta.get("frame_size")
        depth = depth or meta.get("water_level_mm")
        diam = meta.get("diameter_mm") or diam
        thick = meta.get("thickness_mm") if meta.get("thickness_mm") is not None else thick
        for r in meta.get("frames", []):
            records.append({**r, "clip": clip})
    if frame_size is None:
        abort(404, f"no measured clips at position {position!r}")

    def _f(key, default=None):
        v = payload.get(key)
        try:
            return float(v) if v not in (None, "") else default
        except (TypeError, ValueError):
            return default

    region = payload.get("region")
    if region and len(region) == 4:
        try:
            region = [float(v) for v in region]
        except (TypeError, ValueError):
            abort(400, "region must be four numbers: x0, y0, x1, y1")
    else:
        region = None

    return jsonify(height.measure(
        records, frame_size=frame_size, diameter_mm=diam, thickness_mm=thick,
        hfov_deg=_f("hfov_deg"), vfov_deg=_f("vfov_deg"), region=region,
        max_rho=_f("max_rho"),
        kind=payload.get("kind") or "equivalent", n_medium=_f("n_medium", 1.0),
        water_level_mm=depth,
        include_rejected=bool(payload.get("include_rejected")),
        accepted_only=bool(payload.get("accepted_only"))))


@app.route("/api/fov_presets")
def api_fov_presets():
    return jsonify({"presets": height.FOV_PRESETS, "water_n": height.WATER_N,
                    "default": height.DEFAULT_PRESET,
                    "inner_rho": height.INNER_RHO})


@app.route("/api/clip/<position>/<clip>/crop/<frame>")
def api_crop(position, clip, frame):
    p = OUT_ROOT / position / clip / "crops" / f"{frame}.jpg"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/jpeg")


@app.route("/api/clip/<position>/<clip>/full/<frame>")
def api_full(position, clip, frame):
    """The whole frame behind a crop, so the disk can be seen in its place.

    A crop answers "is this rim right"; it cannot answer "where in the picture
    was this, and is that even the disk". The second question is the one that
    matters for a distortion measurement, because the frames that decide the
    answer are the ones at the edge - which are also the ones where the disk is
    half out of shot and something else is standing in for it.

    Full frames are not kept on disk: 670 of them at 5312x2988 would be several
    gigabytes for pictures that mostly never get looked at. They are decoded
    from the source clip when first asked for and cached at reviewing size, so
    the cost is paid once and only for the frames someone actually opens.
    """
    import cv2

    meta = _load(position, clip)
    rec = next((r for r in meta.get("frames", []) if r["name"] == frame), None)
    if rec is None:
        abort(404, "frame not in measure.json")

    cache = OUT_ROOT / position / clip / "full" / f"{frame}.jpg"
    if cache.exists():
        return send_file(cache, mimetype="image/jpeg")

    # Processing writes these, so reaching here means the clip predates that or
    # its images were cleared. Decoding on demand keeps such folders usable.
    src = RAW_ROOT / position / (meta.get("video") or "")
    if not src.exists() and meta.get("source_path"):
        src = Path(meta["source_path"])      # folders whose name is not a raw folder
    if not src.exists():
        abort(404, f"source clip not found: {src}")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        abort(500, f"cannot open {src}")
    # the same orientation handling as when the frame was measured, or the
    # coordinates drawn on top of it would refer to a differently shaped image
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec.get("frame_index") or 0))
    ok, img = cap.read()
    cap.release()
    if not ok:
        abort(500, f"could not decode frame {rec.get('frame_index')} of {src.name}")

    h, w = img.shape[:2]
    if w > FULL_WIDTH:
        img = cv2.resize(img, (FULL_WIDTH, round(h * FULL_WIDTH / w)),
                         interpolation=cv2.INTER_AREA)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cache), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return send_file(cache, mimetype="image/jpeg")


@app.route("/api/clip/<position>/<clip>/frame/<frame>", methods=["POST"])
def api_save(position, clip, frame):
    """Store a corrected ellipse and recompute everything derived from it."""
    meta = _load(position, clip)
    payload = request.get_json(force=True)
    e = payload.get("ellipse") or {}
    try:
        cx, cy = float(e["cx"]), float(e["cy"])
        d1, d2 = float(e["d1"]), float(e["d2"])
        ang = float(e["angle"])
    except (KeyError, TypeError, ValueError):
        abort(400, "ellipse must give cx, cy, d1, d2, angle")
    if d1 <= 0 or d2 <= 0:
        abort(400, "both diameters must be positive")

    rec = next((r for r in meta["frames"] if r["name"] == frame), None)
    if rec is None:
        abort(404, "frame not in measure.json")

    shape = meta.get("frame_size")
    shape = (int(shape[1]), int(shape[0]), 3) if shape else None
    # what a person can judge is the centre and the two widths; the angle is
    # fixed by the optics, so it is imposed rather than taken from the drag
    (cx, cy), (d1, d2), ang = constrain_to_radial(((cx, cy), (d1, d2), ang), shape)
    g = disk_geometry(((cx, cy), (d1, d2), ang), shape)

    rec["ellipse"] = {"cx": round(cx, 3), "cy": round(cy, 3),
                      "d1": round(d1, 3), "d2": round(d2, 3),
                      "angle": round(ang, 3)}
    rec["rho"] = round(g["rho"], 5)
    rec["azimuth_deg"] = round(g["azimuth_deg"], 2)
    rec["d_radial_px"] = round(g["r_radial"] * 2, 3)
    rec["d_tangential_px"] = round(g["r_tangential"] * 2, 3)
    rec["d_mean_px"] = round(g["r_mean"] * 2, 3)
    rec["axis_ratio"] = round(g["axis_ratio"], 4)

    # A hand-drawn length, kept beside the ellipse and never instead of it.
    # On a disk lying at a tilt this is the honest number: a tilt foreshortens
    # only across its own rotation axis, so a length measured along that axis
    # is the true diameter, while the radial/tangential pair is defined against
    # the optical centre and has no reason to line up with the tilt.
    ln = payload.get("line")
    if ln:
        try:
            (x1, y1), (x2, y2) = ln
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        except (TypeError, ValueError):
            abort(400, "line must be [[x1,y1],[x2,y2]]")
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1:
            abort(400, "the line has no length")
        rec["line"] = [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]
        rec["line_px"] = round(length, 3)
        rec["line_angle_deg"] = round(math.degrees(math.atan2(y2 - y1, x2 - x1)), 2)
        Dmm = meta.get("diameter_mm")
        rec["line_mm_per_px"] = round(Dmm / length, 6) if Dmm else None
    elif "line" in payload:
        for k in ("line", "line_px", "line_angle_deg", "line_mm_per_px"):
            rec.pop(k, None)

    rec["edited"] = True
    if payload.get("status"):
        store.set_status(rec, payload["status"], payload.get("note"))

    store.save_meta(_meta_path(position, clip), meta)
    _mark_suspect(meta)
    return jsonify({"record": rec, "counts": store.counts(meta)})


@app.errorhandler(400)
@app.errorhandler(404)
def _json_error(e):
    """Errors as JSON, so the page can show what actually went wrong.

    Flask's default is an HTML page, which a fetch caller can only render as
    "something failed" - and a message the user cannot read is a message that
    costs an hour of guessing.
    """
    return jsonify({"error": getattr(e, "description", str(e)),
                    "status": getattr(e, "code", 500)}), getattr(e, "code", 500)


@app.route("/api/clip/<position>/<clip>/frame/<frame>/line", methods=["POST"])
def api_line(position, clip, frame):
    """Store just the hand-drawn length, leaving the fitted ellipse alone.

    Separate from the ellipse save because the two answer different questions:
    the ellipse is the automatic fit being corrected, the line is a person
    measuring one distance because the fit cannot be trusted on a tilted disk.
    Keeping them apart means a line can be laid on a frame whose ellipse is
    still the placeholder, without that placeholder being marked as reviewed.
    """
    meta = _load(position, clip)
    rec = next((r for r in meta["frames"] if r["name"] == frame), None)
    if rec is None:
        abort(404, "frame not in measure.json")
    ln = (request.get_json(force=True) or {}).get("line")
    if not ln:
        for k in ("line", "line_px", "line_angle_deg", "line_mm_per_px"):
            rec.pop(k, None)
    else:
        try:
            (x1, y1), (x2, y2) = ln
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        except (TypeError, ValueError):
            abort(400, "line must be [[x1,y1],[x2,y2]]")
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1:
            abort(400, "the line has no length")
        rec["line"] = [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]
        rec["line_px"] = round(length, 3)
        rec["line_angle_deg"] = round(math.degrees(math.atan2(y2 - y1, x2 - x1)), 2)
        D = meta.get("diameter_mm")
        rec["line_mm_per_px"] = round(D / length, 6) if D else None
    store.save_meta(_meta_path(position, clip), meta)
    return jsonify({"record": rec, "counts": store.counts(meta)})


@app.route("/api/clip/<position>/<clip>/frame/<frame>/status", methods=["POST"])
def api_status(position, clip, frame):
    """A verdict on its own, which must not mark the frame as edited."""
    meta = _load(position, clip)
    payload = request.get_json(force=True)
    status = payload.get("status")
    if status not in store.STATUSES:
        abort(400, f"status must be one of {store.STATUSES}")
    rec = next((r for r in meta["frames"] if r["name"] == frame), None)
    if rec is None:
        abort(404, "frame not in measure.json")
    store.set_status(rec, status, payload.get("note"))
    store.save_meta(_meta_path(position, clip), meta)
    _mark_suspect(meta)
    return jsonify({"record": rec, "counts": store.counts(meta)})


def main(argv=None):
    global OUT_ROOT, RAW_ROOT, DATA_FILE
    ap = argparse.ArgumentParser(description="Disk measurement review app.")
    ap.add_argument("--out", default="output")
    ap.add_argument("--raw", default="raw_videos",
                    help="Where the source clips live, for the full-frame view.")
    ap.add_argument("--data", default="disk data.txt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5055)
    args = ap.parse_args(argv)
    OUT_ROOT = Path(args.out)
    RAW_ROOT = Path(args.raw)
    DATA_FILE = Path(args.data)
    # Windows lets a second process bind a port that is already listening, and
    # then answers from whichever bound first. An older copy of this app left
    # running therefore serves stale code while the new one prints that it
    # started - which is invisible and wastes a great deal of time. Refuse.
    import socket
    probe = socket.socket()
    probe.settimeout(0.4)
    busy = probe.connect_ex((args.host, args.port)) == 0
    probe.close()
    if busy:
        print(f"\n  http://{args.host}:{args.port} is already serving something.",
              file=sys.stderr)
        print("  Close that one first, or start this on another port:", file=sys.stderr)
        print(f"      python review.py --port {args.port + 1}\n", file=sys.stderr)
        return 1

    print(f"Serving disk review for '{OUT_ROOT}' at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    raise SystemExit(main())
