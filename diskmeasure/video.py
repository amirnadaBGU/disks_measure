"""Turn one calibration clip into fitted disks plus crops to review.

Two things about the source footage are handled here rather than left to bite
later:

* ``.LRV`` files are GoPro's low-resolution proxies - 768 x 432 beside the real
  5312 x 2988. Measuring one would report a disk seven times too small and a
  tank seven times too deep, so they are excluded by extension, not by size.
* One clip (``GX010974``) carries a rotation hint of 270 degrees. OpenCV
  applies such hints by default and would hand back a portrait frame, putting
  that clip alone in swapped axes. The hint is recorded and not applied.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .detect import detect_disk, refine_subpixel
from .geometry import constrain_to_radial, disk_geometry, radial_direction

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
CROP_MARGIN = 1.9          # crop half-width as a multiple of the disk radius
CHECKPOINT_EVERY = 20

# Two pictures are kept per measurement, because they answer different
# questions and neither can answer the other's.
#
# The whole frame says *where* the disk was and whether it is the disk at all -
# the question that decides every frame near the edge, where the rim fit
# happily returns a shadow, a pipe fitting or a barrel standing outside the
# tank. It is the default view, so it is stored rather than decoded on demand.
#
# The crop says whether the *rim* is right, and that needs native resolution:
# the disk is about 320 px across in the original and only 90 px in a 1600 px
# frame, so an edge dragged in the downscaled view would carry a 1% error
# straight into the calibration. Together they are about 270 KB a frame.
FULL_WIDTH = 1600

# Contrast-limited adaptive histogram equalisation, applied to the lightness
# channel only. It is a per-pixel remap of intensity, so it moves no edge and
# changes no coordinate - a disk measured on a CLAHE frame and on the raw frame
# occupies exactly the same pixels. What it changes is whether a person can
# *see* the boundary: the tank floor is bright and the disk is nearly black, and
# in that range an ordinary exposure leaves the rim, the disk's side wall and
# its shadow indistinguishable. Since it is the same frame that gets detected
# and displayed, what the tagger judges is what was measured.
CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)


def apply_clahe(frame, clip: float = CLAHE_CLIP, tiles=CLAHE_TILES):
    """Local contrast on the L channel of LAB, leaving colour and geometry alone."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def is_video(p: Path) -> bool:
    """A real clip, not a proxy. ``.LRV`` is deliberately not in the list."""
    return p.is_file() and p.suffix.lower() in VIDEO_EXTS


def find_clips(raw_root) -> dict:
    """{position: [clip paths]} from the raw_videos folder layout."""
    root = Path(raw_root)
    out = {}
    for pos in sorted(p for p in root.iterdir() if p.is_dir()):
        clips = sorted(c for c in pos.iterdir() if is_video(c))
        if clips:
            out[pos.name] = clips
    return out


def process_clip(clip_path, out_root, position: str, every: int = 5,
                 water_level_mm: Optional[float] = None,
                 diameter_mm: float = 43.6, thickness_mm: float = 2.9,
                 refine: bool = True, start_frame: int = 0, end_frame=None,
                 frame_list=None,
                 append: bool = False, clahe: bool = False,
                 name: Optional[str] = None, note: str = "",
                 progress=print) -> Path:
    """Measure the disk in every ``every``-th frame; return the output folder."""
    clip_path = Path(clip_path)
    out_dir = Path(out_root) / (name or position) / clip_path.stem
    crops_dir = out_dir / "crops"
    full_dir = out_dir / "full"
    crops_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {clip_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    rotation_meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)

    records = []
    n_missed = 0
    every_recorded = every
    if append and (out_dir / "measure.json").exists():
        prev = json.loads((out_dir / "measure.json").read_text(encoding="utf-8"))
        records = prev.get("frames", [])
        n_missed = int(prev.get("frames_without_disk") or 0)
        # Adding one frame by hand must not rewrite how the set was built. The
        # step stays what the sweep used, or a later reader would think this
        # folder was sampled at every frame.
        if prev.get("every"):
            every_recorded = prev["every"]
    already = {r.get("name") for r in records}
    frame_wh = None

    def _meta():
        return {
            "video": clip_path.name,
            "source_path": str(clip_path.resolve()),
            "position": position,
            "clahe": clahe,
            "tagging_note": note,
            "created": datetime.now().isoformat(timespec="seconds"),
            "fps": fps,
            "every": every_recorded,
            "frame_size": frame_wh,
            "rotation_meta_deg": rotation_meta,
            "water_level_mm": water_level_mm,
            "diameter_mm": diameter_mm,
            "thickness_mm": thickness_mm,
            "frames_without_disk": n_missed,
            "frames": sorted(records, key=lambda r: str(r.get("name", ""))),
        }

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_wh is None:
            frame_wh = [int(frame.shape[1]), int(frame.shape[0])]
        if clahe:
            # once, before anything looks at the frame, so the detector, the
            # saved crop and the saved full frame are all the same picture
            frame = apply_clahe(frame)
        if frame_list is not None:
            # named frames win over the sweep: a person asking for frame 2005
            # means that frame, not the nearest multiple of the step
            take = idx in frame_list
        else:
            take = (idx >= start_frame
                    and (end_frame is None or idx <= end_frame)
                    and idx % every == 0)
        if take:
            name = f"frame_{idx:06d}"
            if name in already:
                idx += 1
                continue
            ell, info = detect_disk(frame)
            if ell is None:
                n_missed += 1
                idx += 1
                continue
            # the lens is rotationally symmetric, so the disk's image is an
            # ellipse aligned with the radius. Fitting that angle instead of
            # imposing it estimates a parameter known to be zero - and one that
            # is not identifiable at all on a shape this close to a circle.
            u_r, _ = radial_direction(ell[0][0], ell[0][1], frame.shape)
            if refine:
                ell = refine_subpixel(frame, ell, radial_dir=u_r)
            ell = constrain_to_radial(ell, frame.shape)
            g = disk_geometry(ell, frame.shape)
            crop = _write_crop(frame, ell, crops_dir / f"{name}.jpg")
            _write_full(frame, full_dir / f"{name}.jpg")
            rec = _record(name, idx, fps, ell, g, info, crop)
            records.append(rec)
            if len(records) % CHECKPOINT_EVERY == 0:
                (out_dir / "measure.json").write_text(
                    json.dumps(_meta(), indent=2), encoding="utf-8")
            progress(f"  {name}: {g['r_radial']*2:.1f} x {g['r_tangential']*2:.1f} px "
                     f"at rho {g['rho']:.3f}")
        idx += 1
        if frame_list is not None and idx > max(frame_list):
            break          # no reason to decode the rest of the clip
    cap.release()

    meta = _meta()
    (out_dir / "measure.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    keep = {r["name"] for r in records}
    _drop_orphans(crops_dir, keep, progress)
    _drop_orphans(full_dir, keep, progress)
    progress(f"Measured {len(records)} frame(s) -> {out_dir}"
             + (f"  ({n_missed} with no disk found)" if n_missed else ""))
    return out_dir


def _record(name, idx, fps, ellipse, g, info, crop) -> dict:
    (cx, cy), (d1, d2), ang = ellipse
    return {
        "name": name,
        "frame_index": idx,
        "timestamp_s": round(idx / fps, 3) if fps else None,
        # the ellipse in full-frame coordinates, exactly as fitted
        "ellipse": {"cx": round(cx, 3), "cy": round(cy, 3),
                    "d1": round(d1, 3), "d2": round(d2, 3), "angle": round(ang, 3)},
        "rho": round(g["rho"], 5),
        "azimuth_deg": round(g["azimuth_deg"], 2),
        "d_radial_px": round(g["r_radial"] * 2, 3),
        "d_tangential_px": round(g["r_tangential"] * 2, 3),
        "d_mean_px": round(g["r_mean"] * 2, 3),
        "axis_ratio": round(g["axis_ratio"], 4),
        "fit_fill": round(info.get("fill", float("nan")), 4),
        # the annulus test: near 0 means whatever was found has no hole and so
        # is not the disk, however round and dark it looked
        "hole_contrast": round(info.get("hole", float("nan")), 1),
        # where the crop sits in the frame, so the UI can place the ellipse on it
        "crop": crop,
        "status": "pending",
        "note": "",
        "edited": False,
    }


def _write_crop(frame, ellipse, path: Path, margin: float = CROP_MARGIN):
    """A square crop centred on the disk, big enough to judge the rim by eye.

    The window is defined by integer bounds first and everything else derived
    from them, so the saved image is exactly ``size`` square however the centre
    rounds - a crop one pixel off would misplace the ellipse the UI draws on it.
    """
    (cx, cy), (d1, d2), _ = ellipse
    size = int(round(max(d1, d2) * margin))
    x0 = int(round(cx)) - size // 2
    y0 = int(round(cy)) - size // 2
    h, w = frame.shape[:2]

    out = np.zeros((size, size, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + size), min(h, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    # the UI maps crop pixels to frame pixels by adding this origin
    return {"x0": x0, "y0": y0, "size": size}


def _write_full(frame, path: Path, width: int = FULL_WIDTH) -> None:
    """The whole frame at reviewing size, for judging context rather than edges."""
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, round(h * width / w)),
                           interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])


def _drop_orphans(crops_dir: Path, keep: set, progress=print) -> int:
    n = 0
    for p in crops_dir.glob("*.jpg"):
        if p.stem not in keep:
            p.unlink()
            n += 1
    if n:
        progress(f"  removed {n} crop(s) left over from a previous run")
    return n
