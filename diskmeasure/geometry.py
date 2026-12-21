"""Where a disk sits in the frame, and how its ellipse lies there.

A calibration disk is a circle on the pond floor. Under an ideal pinhole
looking straight down at a flat floor it would project to a circle of the same
pixel size wherever it appeared. It does not: it becomes an ellipse whose size
and shape change with position. That change is the thing being measured.

The two directions that matter are set by the optical centre:

``rho``    distance of the disk from the optical centre, 0 at the centre and
           1 at the image corner.
``phi``    used here for a *direction*, folded into [0, 90 deg]: 0 along the
           line joining the disk to the optical centre, 90 across it.

From one fitted ellipse we read the semi-diameter **along** the radius and the
semi-diameter **across** it. Their ratio to the same disk measured near the
centre gives the radial and tangential magnification directly - which is why a
disk is worth many fish: a fish only ever lies in one direction at a time.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

DEFAULT_FRAME_SIZE = (5312, 2988)


def frame_size(image_shape=None) -> Tuple[int, int]:
    """(width, height) from a numpy shape (h, w[, c]) or a (w, h) pair."""
    if image_shape is None:
        return DEFAULT_FRAME_SIZE
    if len(image_shape) >= 3 or (len(image_shape) == 2 and image_shape[0] < image_shape[1]):
        return int(image_shape[1]), int(image_shape[0])
    return int(image_shape[0]), int(image_shape[1])


def optical_center(image_shape=None, center: Optional[Sequence[float]] = None):
    """The optical centre in pixels: the given principal point, else the middle."""
    if center is not None:
        return float(center[0]), float(center[1])
    w, h = frame_size(image_shape)
    return (w - 1) / 2.0, (h - 1) / 2.0


def corner_radius(image_shape=None, center: Optional[Sequence[float]] = None) -> float:
    """Distance from the optical centre to the farthest corner: the rho unit."""
    w, h = frame_size(image_shape)
    cx, cy = optical_center(image_shape, center)
    return max(math.hypot(x - cx, y - cy)
               for x in (0.0, w - 1.0) for y in (0.0, h - 1.0))


def ellipse_axes(ellipse):
    """Semi-axis lengths and their unit directions, from a cv2.fitEllipse result.

    ``cv2.fitEllipse`` returns ``((cx, cy), (d1, d2), angle_deg)`` where ``d1``
    is the full width along the ellipse's own first axis and ``angle`` rotates
    that axis from the image x axis. The convention is easy to get backwards,
    so this is checked against a synthetic ellipse in the tests rather than
    taken on trust.
    """
    (cx, cy), (d1, d2), ang = ellipse
    t = math.radians(ang)
    e1 = np.array([math.cos(t), math.sin(t)])
    e2 = np.array([-math.sin(t), math.cos(t)])
    return (cx, cy), (d1 / 2.0, d2 / 2.0), (e1, e2)


def semi_diameter(ellipse, direction) -> float:
    """Half the width of the ellipse measured along ``direction``.

    For an ellipse with semi-axes ``a``, ``b`` along ``e1``, ``e2``, the point
    where the ray ``r*u`` meets the boundary satisfies

        (r u.e1)^2 / a^2  +  (r u.e2)^2 / b^2  =  1

    so ``r = 1 / sqrt((u.e1/a)^2 + (u.e2/b)^2)``. Written this way it needs no
    case analysis about which axis is the major one.
    """
    _, (a, b), (e1, e2) = ellipse_axes(ellipse)
    u = np.asarray(direction, dtype=float)
    n = float(np.hypot(u[0], u[1]))
    if n <= 0 or a <= 0 or b <= 0:
        return float("nan")
    u = u / n
    q = (float(u @ e1) / a) ** 2 + (float(u @ e2) / b) ** 2
    return float("nan") if q <= 0 else 1.0 / math.sqrt(q)


def radial_direction(cx, cy, image_shape=None,
                     center: Optional[Sequence[float]] = None):
    """The unit vector from the optical centre out to a point, and its normal."""
    ox, oy = optical_center(image_shape, center)
    dx, dy = cx - ox, cy - oy
    r = math.hypot(dx, dy)
    if r <= 1e-9:
        return (1.0, 0.0), (0.0, 1.0)
    u_r = (dx / r, dy / r)
    return u_r, (-u_r[1], u_r[0])


def constrain_to_radial(ellipse, image_shape=None,
                        center: Optional[Sequence[float]] = None):
    """The same ellipse re-expressed with its axes along the radius and across it.

    A lens that is rotationally symmetric about its axis preserves azimuth
    exactly, so a circle on the floor must image as an ellipse whose axes lie
    along the radius and across it. The orientation is therefore not something
    to be measured - it is known, and a fit that estimates it is estimating a
    parameter whose true value is zero.

    That matters more than it sounds. Near a circle the orientation is not
    merely noisy but *unidentifiable*: the natural coordinates are not
    (a, b, angle) but the vector ((a-b)/(a+b)) * (cos 2*angle, sin 2*angle),
    and a circle sits at its origin, where the angle is as meaningless as the
    phase of zero. A free fit to a noisy circle must therefore report some
    elongation, pointing wherever the rim noise happened to bulge.

    This keeps the two widths the analysis actually uses - the semi-diameters
    along and across the radius, which is already what ``disk_geometry``
    reported - and throws away only the spurious angle. Nothing downstream
    changes shape; the stored ellipse simply stops claiming to know something
    it cannot.
    """
    (cx, cy), _, _ = ellipse_axes(ellipse)
    u_r, u_t = radial_direction(cx, cy, image_shape, center)
    rr = semi_diameter(ellipse, u_r)
    rt = semi_diameter(ellipse, u_t)
    if not (rr == rr and rt == rt) or rr <= 0 or rt <= 0:
        return ellipse
    return ((cx, cy), (2.0 * rr, 2.0 * rt),
            math.degrees(math.atan2(u_r[1], u_r[0])))


def disk_geometry(ellipse, image_shape=None,
                  center: Optional[Sequence[float]] = None) -> dict:
    """Everything one fitted disk contributes to the calibration.

    ``r_radial`` / ``r_tangential`` are the semi-diameters along and across the
    line to the optical centre - the two numbers the magnification model is
    written in. ``r_mean`` is the geometric mean, which is what a single
    "diameter" would be if the ellipse were treated as a circle.
    """
    (cx, cy), (a, b), _ = ellipse_axes(ellipse)
    ox, oy = optical_center(image_shape, center)
    r_max = corner_radius(image_shape, center)

    dx, dy = cx - ox, cy - oy
    r = math.hypot(dx, dy)
    u_r = (dx / r, dy / r) if r > 1e-9 else (1.0, 0.0)
    u_t = (-u_r[1], u_r[0])

    rr = semi_diameter(ellipse, u_r)
    rt = semi_diameter(ellipse, u_t)
    return {
        "cx": cx, "cy": cy,
        "rho": r / r_max,
        "r_px": r,
        "azimuth_deg": math.degrees(math.atan2(dy, dx)),
        "semi_major": max(a, b),
        "semi_minor": min(a, b),
        "r_radial": rr,          # semi-diameter along the line to the centre
        "r_tangential": rt,      # semi-diameter across it
        "r_mean": math.sqrt(rr * rt) if rr == rr and rt == rt else float("nan"),
        "axis_ratio": (max(a, b) / min(a, b)) if min(a, b) > 0 else float("nan"),
        "r_max_px": r_max,
        "center_x": ox, "center_y": oy,
    }
