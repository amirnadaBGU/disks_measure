"""From a known disk and a known field of view to the lens-to-floor distance.

The disks on their own fix the *ratio* f/h and nothing more: a long lens far
away and a short lens close up produce exactly the same picture of a 50 mm
circle, and no amount of extra frames separates them. Something outside the
picture has to supply one of the two. The field of view is that something -
it is a property of the camera and the recording mode, known before the tank
was ever filled.

For a rectilinear lens the half-frame subtends half the field of view, so

    f_px = (W/2) / tan(HFOV/2)

and the same from the height with VFOV. Both are computed and compared: they
should agree, and if they do not, either the pixels are not square, the mode
is not the one assumed, or the lens is not rectilinear - all things worth
knowing before the number is used.

Then a disk of diameter D at distance h covers

    d_px = f_px * D / h      ->      h = f_px * D / d_px

Two corrections that are easy to forget and both matter:

* **The disk is 5 mm thick.** What is measured is the distance to its top
  face, not to the floor. The floor is one thickness further away.
* **Water.** Looking into water through a flat interface magnifies everything
  by about the refractive index, so a camera whose FOV is quoted in air sees
  underwater objects as if the focal length were n times longer, and h comes
  out n times larger. Whether that applies depends on where the camera was,
  which the software cannot know - so it is an explicit input, not a guess.

The reported height is only as good as the region it is averaged over. Near
the optical centre the lens does nothing and the disk reads its true size;
out at the edge it is distorted by a couple of percent, and h inherits that.
That is why the region is chosen by hand rather than taken over everything.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

# The first entry is this rig's own, supplied by Amir: the field of view the
# camera actually has *in water*, after Snell's law has been applied to the
# in-air specification. Because the refraction is already inside these numbers,
# they are used with n_medium = 1 - correcting twice would inflate every height
# by a third.
#
# The rest are GoPro's published in-air figures, and only a starting point: the
# real one depends on the model and lens setting, and a wrong choice scales
# every height by the same factor.
FOV_PRESETS = {
    "This rig, in water (after Snell)": (75.26, 46.14),
    "GoPro Wide (16:9), in air": (118.2, 69.5),
    "GoPro Linear (16:9), in air": (92.0, 61.0),
    "GoPro Narrow (16:9), in air": (74.0, 45.0),
    "GoPro SuperView, in air": (127.0, 74.0),
}
DEFAULT_PRESET = "This rig, in water (after Snell)"

WATER_N = 1.333

# The inner fifth of the frame: the default region for a height.
#
# The trade is bias against sample size. A disk out at the edge is squeezed by
# the lens, and a smaller disk reads as a greater distance, so a height averaged
# over the whole frame comes out about 1% too large. Pulling in to rho <= 0.2
# keeps the disks in the part of the picture the lens leaves alone, at the cost
# of throwing away most of them.
INNER_RHO = 0.20


def focal_px(fov_deg: float, pixels: float) -> Optional[float]:
    """Focal length in pixels from a field of view across that many pixels."""
    if not fov_deg or not pixels or fov_deg <= 0 or fov_deg >= 180:
        return None
    return (pixels / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def effective_focal(fx: Optional[float], fy: Optional[float],
                    azimuth_rad: Optional[float] = None) -> Optional[float]:
    """The focal length that applies to a length lying along one direction.

    If the pixel grid is not square there is no single focal length. A
    displacement (dx, dy) in the image corresponds to object angles (dx/fx,
    dy/fy), so a segment of length L at angle t subtends

        L * sqrt(cos^2 t / fx^2 + sin^2 t / fy^2)

    and the focal length that applies to it is the reciprocal of that root - the
    same ellipse formula the disk itself is measured with.

    With no direction given, the geometric mean sqrt(fx*fy) comes back. That is
    the right constant for an *equal-area* diameter, and not by convention: for
    any two perpendicular directions the geometric mean of their effective focal
    lengths is sqrt(fx*fy) to second order in (fy/fx - 1). Checked numerically
    across azimuth, it holds to 0.008% on this camera - while picking fx alone,
    as this code used to, is wrong by 0.90%.
    """
    if fx and fy:
        if azimuth_rad is None:
            return math.sqrt(fx * fy)
        c, s2 = math.cos(azimuth_rad), math.sin(azimuth_rad)
        q = (c / fx) ** 2 + (s2 / fy) ** 2
        return 1.0 / math.sqrt(q) if q > 0 else None
    return fx or fy


def fov_deg(f_px: float, pixels: float) -> Optional[float]:
    """The inverse, for reporting what a fitted scale would imply."""
    if not f_px or f_px <= 0 or not pixels:
        return None
    return 2 * math.degrees(math.atan((pixels / 2.0) / f_px))


def disk_diameter(rec: dict, kind: str = "equivalent") -> Optional[float]:
    """One number for "how big the disk read", in pixels.

    The fit gives two: the width along the line to the optical centre and the
    width across it. At the centre they are equal and the choice is empty; off
    centre they are not, and this is how they get collapsed into one.

    ``equivalent`` is the diameter of the circle with the same area,
    sqrt(d_radial * d_tangential), and is the default for two reasons. It is
    symmetric in the two axes, and near the optical centre - which is where a
    height should be taken - the direction *to* the centre is barely defined,
    so which axis counts as "radial" is close to arbitrary. A symmetric measure
    does not care. ``mean`` is the arithmetic version and agrees with it to
    second order; on this footage the two differ by 0.01% in the resulting
    height.

    ``line`` is a length drawn by hand, and it exists for disks that do not lie
    flat. A tilted circle images as an ellipse whose long axis is still the true
    diameter, because a tilt foreshortens only across its own rotation axis; the
    fitted radial/tangential pair cannot know that, being defined against the
    optical centre instead. Records carrying no line are skipped rather than
    quietly falling back, so a run asking for ``line`` reports only what was
    really measured that way.

    ``radial`` and ``tangential`` take one axis alone. They are worth having as
    a diagnostic: the gap between the heights they produce *is* the anisotropy
    of the field in that region. Note that this lens compresses both directions
    (radially more than tangentially), so the symmetric measures fall between
    the two rather than outside them - and that ``radial`` is the noisier of
    the pair, because for a radial distortion r' = r*g(r) the tangential
    magnification is g itself while the radial one is the derivative
    d(r g)/dr, and differentiating amplifies whatever noise is in the rim.
    """
    if kind == "line":
        v = rec.get("line_px")
        return float(v) if v else None
    dr, dt = rec.get("d_radial_px"), rec.get("d_tangential_px")
    if not dr or not dt:
        return None
    if kind == "radial":
        return float(dr)
    if kind == "tangential":
        return float(dt)
    if kind == "mean":
        return (float(dr) + float(dt)) / 2.0
    return math.sqrt(float(dr) * float(dt))


def inscribed_rho(frame_size: Sequence[int]) -> float:
    """Where the largest circle that still fits inside the frame falls on rho.

    rho is measured against the distance to the *corner*, so rho = 1 is a place
    only four pixels of the picture ever reach. The largest circle wholly inside
    the frame stops at the middle of the short edge - half the frame height -
    which on a 16:9 picture is rho = 0.49.

    That circle is the honest boundary of the well-covered part of the frame.
    Inside it every direction is imaged equally, so a disk can sit at any angle
    at any radius; outside it the picture only extends towards the corners, and
    any average taken there is silently weighted towards the diagonal.
    """
    w, h = float(frame_size[0]), float(frame_size[1])
    return (min(w, h) / 2.0) / math.hypot(w / 2.0, h / 2.0)


def in_region(rec: dict, region: Optional[Sequence[float]]) -> bool:
    """Is this disk's centre inside the chosen rectangle of the frame?"""
    if not region:
        return True
    e = rec.get("ellipse") or {}
    x, y = e.get("cx"), e.get("cy")
    if x is None or y is None:
        return False
    x0, y0, x1, y1 = region
    return min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)


def measure(records: List[dict], *, frame_size: Sequence[int],
            diameter_mm: float = 43.6, thickness_mm: float = 2.9,
            hfov_deg: Optional[float] = None, vfov_deg: Optional[float] = None,
            region: Optional[Sequence[float]] = None,
            max_rho: Optional[float] = None,
            kind: str = "equivalent", n_medium: float = 1.0,
            water_level_mm: Optional[float] = None,
            include_rejected: bool = False,
            accepted_only: bool = False) -> Dict:
    """Average the disks in a region and turn that into a distance.

    Everything is reported, not just the answer: how many disks went in, how
    far from the optical centre they sat, and how much they disagreed. A height
    from three disks spread across the frame corner deserves less trust than
    one from forty near the middle, and the numbers should say so rather than
    both arriving as a single confident millimetre figure.
    """
    w, h = int(frame_size[0]), int(frame_size[1])
    cx0, cy0 = (w - 1) / 2.0, (h - 1) / 2.0
    corner = math.hypot(cx0, cy0)

    used = []
    n_acc = n_pend = 0
    for r in records:
        st = r.get("status")
        if not include_rejected and st == "rejected":
            continue
        if accepted_only and st != "accepted":
            continue
        if not in_region(r, region):
            continue
        d = disk_diameter(r, kind)
        if not d or not math.isfinite(d):
            continue
        e = r["ellipse"]
        rho = math.hypot(e["cx"] - cx0, e["cy"] - cy0) / corner if corner else 0.0
        az = math.atan2(e["cy"] - cy0, e["cx"] - cx0)
        # a rho cut is a circular region: the rectangle cannot express one, and
        # a circle centred on the optical axis is the shape the lens actually
        # respects
        if max_rho is not None and rho > max_rho:
            continue
        used.append({"clip": r.get("clip"), "name": r.get("name"), "d": d,
                     "rho": rho, "az": az})
        if st == "accepted":
            n_acc += 1
        elif st != "rejected":
            n_pend += 1

    out: Dict = {"n": len(used), "kind": kind, "region": list(region) if region else None,
                 "max_rho": max_rho, "inscribed_rho": inscribed_rho((w, h)),
                 "diameter_mm": diameter_mm, "thickness_mm": thickness_mm,
                 "n_medium": n_medium, "frame_size": [w, h],
                 # which disks these are matters as much as how many: a height
                 # from unreviewed automatic fits is a different claim from one
                 # a person has checked, and the panel should never blur them
                 "n_accepted": n_acc, "n_pending": n_pend,
                 "accepted_only": accepted_only}
    fh = focal_px(hfov_deg, w) if hfov_deg else None
    fv = focal_px(vfov_deg, h) if vfov_deg else None
    out["f_px_from_hfov"] = fh
    out["f_px_from_vfov"] = fv
    if fh and fv:
        out["f_disagreement_pct"] = 100 * (fv - fh) / fh
    # the reference focal length: neither axis, but the mean the equal-area
    # diameter is actually measured against
    f_px = effective_focal(fh, fv)
    out["f_px"] = f_px

    if not used:
        out["note"] = "no disks in that region"
        return out

    # A radial or tangential width lies along a direction that changes from
    # disk to disk, so each carries its own effective focal length. Rescale each
    # diameter to the common reference before averaging - correcting in d-space
    # and inverting once, rather than averaging heights and inheriting the bias
    # that comes with inverting noisy numbers.
    if f_px and fh and fv and kind in ("radial", "tangential"):
        quarter = math.pi / 2 if kind == "tangential" else 0.0
        for x in used:
            fe = effective_focal(fh, fv, x["az"] + quarter)
            if fe:
                x["d"] *= f_px / fe
        out["direction_corrected"] = True

    ds = sorted(x["d"] for x in used)
    n = len(ds)
    mean = sum(ds) / n
    var = sum((x - mean) ** 2 for x in ds) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    out.update({
        "d_mean_px": mean, "d_median_px": ds[n // 2], "d_sd_px": sd,
        "d_sd_pct": 100 * sd / mean if mean else None,
        "d_sem_px": sd / math.sqrt(n) if n else None,
        "rho_min": min(x["rho"] for x in used),
        "rho_max": max(x["rho"] for x in used),
        "rho_mean": sum(x["rho"] for x in used) / n,
        "clips": sorted({x["clip"] for x in used if x["clip"]}),
        "mm_per_px": diameter_mm / mean if mean else None,
    })

    if f_px and mean:
        h_disk = n_medium * f_px * diameter_mm / mean
        out["h_to_disk_mm"] = h_disk
        out["h_to_floor_mm"] = h_disk + thickness_mm
        if sd and n > 1:
            # h is inversely proportional to d, so the relative spread carries
            # straight across; the mean is better determined than one disk by
            # the usual root-n
            out["h_sd_mm"] = h_disk * sd / mean
            out["h_sem_mm"] = h_disk * (sd / mean) / math.sqrt(n)
        if water_level_mm:
            # the one check the software can make against the tape measure:
            # how far the lens sat above the water surface
            out["water_level_mm"] = water_level_mm
            out["lens_above_water_mm"] = out["h_to_floor_mm"] - water_level_mm
    else:
        out["note"] = "give a horizontal or vertical field of view to get a height"
    return out
