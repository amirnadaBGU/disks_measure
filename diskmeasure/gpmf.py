"""The camera's own account of how a clip was shot, read out of the file.

Everything that turns pixels into millimetres is a property of the *recording
mode*, not of the camera: two clips off the same HERO11, both 5312 x 2988 at
29.97, can put the frame corner at different radii on the lens and so have
focal lengths 2% apart. Guessing the mode from the resolution is therefore not
enough, and a published field of view is worse than nothing - the conversion
f = W/(2 tan(FOV/2)) assumes r = f tan(theta), which this lens does not obey,
and understates the real scale by 15-25%.

GoPro writes the true mapping into every file, in a GPMF box inside ``udta``:

``POLY``   normalised sensor radius r -> angle theta, in radians
``ZMPL``   the radius r at which the frame *corner* falls
``ZFOV``   the diagonal field of view that follows, in degrees
``ARUW``   the aspect ratio of the delivered frame

Those four are the lens. The rest of the box is the mode - resolution, rate,
digital lens, stabilisation, exposure - and is read out with them because a
number that came from one mode has no meaning in another.

The box sits near the end of the file, so it is found by walking the MP4 box
tree rather than by scanning: a search for the ``FOVL`` marker also hits the
per-frame metadata stream, and picks up whichever copy comes first.
"""
from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path
from typing import Dict, Optional

# GPMF type characters, as (struct code, size). 'c' is ASCII and handled apart;
# a type of 0 marks a nested container.
_FMT = {b"f": ("f", 4), b"d": ("d", 8),
        b"b": ("b", 1), b"B": ("B", 1),
        b"s": ("h", 2), b"S": ("H", 2),
        b"l": ("i", 4), b"L": ("I", 4),
        b"j": ("q", 8), b"J": ("Q", 8)}

_CONTAINERS = {b"moov", b"udta", b"trak", b"mdia", b"minf", b"stbl"}
WATER_N = 1.333


def _boxes(fh, start: int, end: int, depth: int = 0):
    """Walk the MP4 box tree, yielding (type, body_start, box_end, depth)."""
    off = start
    while off + 8 <= end:
        fh.seek(off)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return
        size = struct.unpack(">I", hdr[:4])[0]
        typ, body = hdr[4:8], off + 8
        if size == 1:                      # 64-bit size follows the header
            size = struct.unpack(">Q", fh.read(8))[0]
            body = off + 16
        elif size == 0:                    # runs to the end of its parent
            size = end - off
        if size <= 0:
            return
        yield typ, body, off + size, depth
        if typ in _CONTAINERS:
            yield from _boxes(fh, body, off + size, depth + 1)
        off += size


def _klv(buf: bytes, off: int, end: int) -> list:
    """Flatten a GPMF key-length-value run, descending into containers."""
    out = []
    while off + 8 <= end:
        key = buf[off:off + 4]
        if not re.match(rb"^[A-Za-z0-9_ ]{4}$", key):
            off += 4                       # not a key: step to the next word
            continue
        typ, esz = buf[off + 4:off + 5], buf[off + 5]
        n = esz * struct.unpack(">H", buf[off + 6:off + 8])[0]
        pay = buf[off + 8:off + 8 + n]
        if typ == b"\x00":
            out += _klv(buf, off + 8, off + 8 + n)
        elif typ == b"c":
            out.append((key.decode(),
                        pay.decode("ascii", "replace").replace("\x00", " ").strip()))
        elif typ in _FMT and n:
            code, sz = _FMT[typ]
            if n % sz == 0:
                v = list(struct.unpack(">" + code * (n // sz), pay[:n]))
                out.append((key.decode(), v[0] if len(v) == 1 else v))
        off += 8 + n + (4 - n % 4) % 4     # payloads are padded to 4 bytes
    return out


def settings(clip) -> Dict:
    """Every key in the clip's ``udta`` GPMF box, first occurrence winning."""
    clip = Path(clip)
    with open(clip, "rb") as fh:
        for typ, body, stop, depth in _boxes(fh, 0, os.path.getsize(clip)):
            if typ == b"GPMF" and depth >= 1:
                fh.seek(body)
                d: Dict = {}
                for k, v in _klv(fh.read(stop - body), 0, stop - body):
                    d.setdefault(k, v)
                return d
    return {}


def lens_scale(gpmf: Dict, width: int, height: int, n_medium: float = 1.0) -> Dict:
    """The pixels-per-radian this mode implies, near the optical axis.

    ``POLY`` starts at r = 0 with no constant term, so close to the axis only
    the linear coefficient survives: one unit of r is ``POLY[1]`` radians, and
    one unit of r is ``R_max / ZMPL`` pixels. Their ratio is the scale.
    """
    poly = list(gpmf["POLY"])
    zmpl = float(gpmf["ZMPL"])
    r_max = math.hypot((width - 1) / 2.0, (height - 1) / 2.0)
    f_air = r_max / (zmpl * poly[1])
    return {"r_max_px": r_max, "px_per_r": r_max / zmpl, "zmpl": zmpl,
            "poly": poly, "theta1": poly[1], "zfov_deg": float(gpmf.get("ZFOV", 0.0)),
            "f_air_px": f_air, "f_px": n_medium * f_air, "n_medium": n_medium}


def theta(poly, r: float) -> float:
    """The full polynomial, in radians."""
    return sum(c * r ** i for i, c in enumerate(poly))


def paraxial_error(poly, zmpl: float, rho: float) -> float:
    """How far the straight term is from the whole curve at this rho, as a fraction."""
    r = rho * zmpl
    lin = poly[1] * r
    return theta(poly, r) / lin - 1.0 if lin else 0.0


def crop_factor(gpmf: Dict) -> float:
    """How much the delivered frame is zoomed in on the sensor, from DZST.

    ``DZST`` is a digital-zoom percentage between 1.0 and ``DZMX``::

        z = 1 + (DZST / 100) * (DZMX - 1)

    This is not documented; it is read off the footage. Two sets of clips from
    the same body in the same 5312 x 2988 Wide format carry DZST 34 and 28, and
    ``ZMPL * z`` comes to 0.631445 for both - agreeing to 1.7e-8, which is an
    identity rather than a coincidence. So ``ZMPL = ZMPL_uncropped / z``, and
    undoing the crop recovers the lens as the manufacturer publishes it.

    Whether the crop came from HyperSmooth or from a zoom set by hand, the file
    does not say - and it does not matter, because ZMPL already describes the
    frame as delivered either way. This exists only to check the reading of the
    lens block against the published field of view.
    """
    dzst, dzmx = gpmf.get("DZST"), gpmf.get("DZMX")
    if dzst is None or dzmx is None:
        return 1.0
    return 1.0 + (float(dzst) / 100.0) * (float(dzmx) - 1.0)


def fov_from_poly(gpmf: Dict, width: int, height: int) -> Dict:
    """The real horizontal, vertical and diagonal fields of view, in degrees.

    Also what a rectilinear reading of them would give for the focal length -
    the number a specification sheet invites, and the size of the mistake.
    """
    sc = lens_scale(gpmf, width, height)
    unit, poly = sc["px_per_r"], sc["poly"]
    out = {}
    for tag, px in (("h", (width - 1) / 2.0), ("v", (height - 1) / 2.0),
                    ("d", sc["r_max_px"])):
        half = theta(poly, px / unit)
        out[f"{tag}fov_deg"] = 2 * math.degrees(half)
        out[f"f_{tag}_rect_px"] = px / math.tan(half) if half else None
    # the geometric mean is the constant an equal-area diameter is measured
    # against, so it is the honest one to compare with f_air
    out["f_rect_px"] = math.sqrt(out["f_h_rect_px"] * out["f_v_rect_px"])
    out["f_rect_error"] = out["f_rect_px"] / sc["f_air_px"] - 1.0
    return out
