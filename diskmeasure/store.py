"""The set on disk: one folder per video, one JSON that owns the truth.

Layout under an output root::

    out/<position>/<video stem>/
        crops/  frame_000120.jpg ...   the disk, cropped and zoomable
        measure.json                   ellipses, verdicts, corrections

Only a crop around the disk is kept, not the frame. A full 5312 x 2988 PNG is
23 MB and the disk occupies about 300 px of it; storing the crop turns tens of
gigabytes into hundreds of megabytes and loses nothing, because every number
is computed at full resolution before the crop is written and the ellipse is
stored in full-frame coordinates.

As with the fish, a measurement becomes usable only once a person has looked at
it, so every record carries a verdict. Water is not a cooperative medium: a
ripple or a passing shadow will occasionally pull the rim fit off, and no
automatic check catches all of it.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

PENDING = "pending"
ACCEPTED = "accepted"
REJECTED = "rejected"
STATUSES = (PENDING, ACCEPTED, REJECTED)

# the five places a disk was put, as the raw_videos folders name them
POSITIONS = ("center", "left up corner", "right up corner",
             "left down corner", "right down corner")


def ensure_fields(meta: dict) -> bool:
    """Add the review fields to an older file, in place. True if changed."""
    changed = False
    for rec in meta.get("frames", []):
        if rec.get("status") not in STATUSES:
            rec["status"] = PENDING
            changed = True
        if "note" not in rec:
            rec["note"] = ""
            changed = True
        if "edited" not in rec:
            rec["edited"] = False
            changed = True
    return changed


def sort_frames(meta: dict) -> bool:
    """Name order, so a run that fills a gap does not append to the end."""
    frames = meta.get("frames") or []
    ordered = sorted(frames, key=lambda r: str(r.get("name", "")))
    if ordered == frames:
        return False
    meta["frames"] = ordered
    return True


def set_status(rec: dict, status: str, note: Optional[str] = None) -> dict:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    rec["status"] = status
    rec["time"] = datetime.now().isoformat(timespec="seconds")
    if note is not None:
        rec["note"] = note
    return rec


def counts(meta: dict) -> dict:
    out = {s: 0 for s in STATUSES}
    for rec in meta.get("frames", []):
        out[rec.get("status", PENDING)] = out.get(rec.get("status", PENDING), 0) + 1
    out["total"] = len(meta.get("frames", []))
    out["reviewed"] = out[ACCEPTED] + out[REJECTED]
    return out


def save_meta(path, meta: dict) -> None:
    Path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def iter_sets(out_root) -> Iterator[Tuple[str, str, Path, dict]]:
    """Yield (position, video stem, measure.json path, meta) for every clip."""
    root = Path(out_root)
    if not root.exists():
        return
    for pos in sorted(p for p in root.iterdir() if p.is_dir()):
        for clip in sorted(p for p in pos.iterdir() if p.is_dir()):
            mj = clip / "measure.json"
            if mj.exists():
                yield pos.name, clip.name, mj, json.loads(mj.read_text(encoding="utf-8"))


def progress(out_root) -> List[dict]:
    rows = []
    for pos, clip, _, meta in iter_sets(out_root):
        rows.append({"position": pos, "clip": clip,
                     "water_level_mm": meta.get("water_level_mm"), **counts(meta)})
    return rows


def read_disk_data(path) -> dict:
    """Parse ``disk data.txt``: the disk's size and the depth at each position.

    The file is written by hand, so the parsing is forgiving about spacing and
    case but strict about what it will claim to have found - a missing depth is
    reported as missing rather than defaulted, because a wrong depth turns
    straight into a wrong scale for every measurement made from that clip.
    """
    out: dict = {"diameter_mm": None, "thickness_mm": None, "water_level_mm": {}}
    section = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("diameter"):
            out["diameter_mm"] = _num(line)
            continue
        if low.startswith("height") or low.startswith("thickness"):
            out["thickness_mm"] = _num(line)
            continue
        if low.startswith("water level"):
            section = "water"
            continue
        if section == "water":
            v = _num(line)
            if v is None:
                continue
            mm = v * 10.0 if "cm" in low else v      # the file uses cm
            key = low.split(str(int(v)))[0].strip() if str(int(v)) in low else low
            for token in ("all corners", "corners", "center", "centre"):
                if token in low:
                    key = token
                    break
            out["water_level_mm"][key] = mm
    return out


def depth_for(position: str, disk_data: dict) -> Optional[float]:
    """The measured depth at one disk position, in mm."""
    levels = disk_data.get("water_level_mm") or {}
    p = position.lower()
    if "center" in p or "centre" in p:
        for k in ("center", "centre"):
            if k in levels:
                return levels[k]
    for k in ("all corners", "corners"):
        if k in levels:
            return levels[k]
    return levels.get(p)


def _num(text: str):
    import re
    m = re.search(r"[-+]?\d*\.?\d+", text)
    return float(m.group()) if m else None
