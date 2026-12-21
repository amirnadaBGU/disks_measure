#!/usr/bin/env python3
"""Rewrite the dolev / pond 1 table in disk_cal_nadav.docx.

    python edit_nadav_table.py

The table there held only the disks inside rho <= 0.15, two per session. This
puts in every disk the review marks accepted, recomputes the two mean rows, and
colours in red exactly what changed - the added rows and the means that moved.
Rows that were already there and did not change stay black.

Model A, with the mode of those two clips (ZFOV 112.4377 deg, not the
calibration's 110.2899), so the scale is that footage's own.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import gpmf                                     # noqa: E402

DOC = "disk_cal_nadav.docx"
OUT, RAW = "output", "raw_videos"
D_MM, T_MM, N_WATER = 43.6, 2.9, 1.333
MAX_RHO = 0.15                      # only to decide what counts as "added"
RED = RGBColor(0xC0, 0x00, 0x00)

SESSIONS = ("200426 - dolev 20 57", "200426 - pond 1 75")


def scale_of(clip: Path) -> float:
    """K, so that the height to the disk face is K / d_eq."""
    g = gpmf.settings(clip)
    w, h = (int(x) for x in g["VRES"])
    half = math.asin(math.sin(math.radians(float(g["ZFOV"]) / 2)) / N_WATER)
    return D_MM * math.hypot(w, h) / (2 * math.tan(half))


def read(folder: str):
    """Every accepted disk of one session, with the session's own scale."""
    out, k, water = [], None, None
    for f in sorted((Path(OUT) / folder).glob("*/measure.json")):
        meta = json.loads(f.read_text(encoding="utf-8"))
        clip = Path(meta.get("source_path") or "")
        if not clip.is_file():
            clip = next(Path(RAW).rglob(meta["video"]), None)
        k = scale_of(clip)
        water = meta.get("water_level_mm")
        w, h = meta["frame_size"]
        cx0, cy0 = (w - 1) / 2, (h - 1) / 2
        corner = math.hypot(cx0, cy0)
        stem = meta["video"][2:8]
        for r in meta["frames"]:
            if r.get("status") != "accepted":
                continue
            e = r["ellipse"]
            out.append({
                "clip": stem,
                "frame": r["name"].replace("frame_", ""),
                "rho": math.hypot(e["cx"] - cx0, e["cy"] - cy0) / corner,
                "d_eq": math.sqrt(r["d_radial_px"] * r["d_tangential_px"]),
            })
    out.sort(key=lambda x: (x["clip"], x["frame"]))
    return out, k, water


def rows_for(folder: str):
    """The table rows for one session: its disks, then its mean. (row, is_new)."""
    disks, k, water = read(folder)
    rows = []
    for d in disks:
        face = k / d["d_eq"]
        rows.append(([folder, f"{d['clip'][-4:]} / {d['frame']}",
                      f"{d['rho']:.4f}", f"{d['d_eq']:.2f}", f"{face:.2f}",
                      f"{face + T_MM:.2f}", f"{water:.0f}",
                      f"{water - face - T_MM:.2f}"],
                     d["rho"] > MAX_RHO))
    # diameters averaged first and inverted once, as everywhere else
    d_mean = sum(d["d_eq"] for d in disks) / len(disks)
    face = k / d_mean
    rows.append(([f"{folder} — mean of {len(disks)}", "", "",
                  f"{d_mean:.2f}", f"{face:.2f}", f"{face + T_MM:.2f}",
                  f"{water:.0f}", f"{water - face - T_MM:.2f}"], True))
    return rows


def main():
    doc_path = Path(DOC)
    if not doc_path.is_file():
        raise SystemExit(f"{DOC} not found")
    shutil.copy(doc_path, doc_path.with_suffix(".before.docx"))

    doc = Document(str(doc_path))
    target = None
    for t in doc.tables:
        head = [c.text.strip() for c in t.rows[0].cells]
        if head and head[0] == "position" and "lens below surface mm" in head[-1]:
            # the repeat table is the one whose first body row names a session
            if any(s in t.rows[1].cells[0].text for s in SESSIONS):
                target = t
                break
    if target is None:
        raise SystemExit("could not find the dolev / pond table in the document")

    n_before = len(target.rows) - 1
    body = target._tbl.findall(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr")[1:]
    for tr in body:
        target._tbl.remove(tr)

    added = 0
    for folder in SESSIONS:
        for values, is_new in rows_for(folder):
            cells = target.add_row().cells
            added += is_new
            for cell, text in zip(cells, values):
                run = cell.paragraphs[0].add_run(text)
                run.bold = "mean of" in values[0]
                run.font.size = Pt(7 if run.bold else 6.5)
                if is_new:
                    run.font.color.rgb = RED

    doc.save(str(doc_path))
    print(f"{DOC}: {n_before} body rows -> {len(target.rows) - 1}")
    print(f"   {added} row(s) marked red (added disks and the recomputed means)")
    print(f"   the version before this edit is {doc_path.with_suffix('.before.docx')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
