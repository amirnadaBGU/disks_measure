"""Find the dark calibration disk in a frame and fit an ellipse to its rim.

The target is a near-black annulus, 50 mm across, lying on a mottled blue
floor. Three things could be mistaken for it and are not: the pale disk placed
beside it, which is *lighter* than the floor; the moulded dimples in the tank
bottom, which are an order of magnitude smaller in area; and drifting debris,
which is neither round nor dark enough.

Measured on real footage, the disk covers about 76,000 px and the next darkest
blob about 4,900 - a factor of sixteen. That gap is why this needs a threshold
and a contour rather than a learned model: there is nothing to disambiguate.

The edge taken is the **outer boundary of the dark material**, which is what a
ruler measures against the physical disk. The bright specular highlights that
sit on the rim fall outside that boundary and are deliberately excluded; if
they were included the diameter would read systematically large, and since the
lens-to-floor distance is inversely proportional to the diameter, that error
would pass straight into every length the system ever reports.
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

# The disk is far darker than anything else on the floor, so a low percentile
# of lightness separates it without tuning to a particular frame or lighting.
DARK_PERCENTILE = 1.0

# A 50 mm disk at the working height is about 300 px across. The window is wide
# enough for a different tank depth but far below the next candidate's size.
MIN_DIAMETER_PX = 150.0
MAX_DIAMETER_PX = 700.0

# The disk is a circle seen through a lens; it becomes an ellipse, but never a
# sliver. Anything longer than this is debris or a shadow.
MAX_AXIS_RATIO = 1.6

# A filled contour of an ellipse has an area equal to the ellipse's. Much less
# means the contour is a crescent or an arc, not a closed rim.
MIN_FILL = 0.80

# The disk is an annulus, and nothing else in the tank is. Measured over 670
# real detections the two populations sit at 0 and 70+ grey levels, so any
# threshold in between gives the same answer - this is not a tuned number.
MIN_HOLE_CONTRAST = 15.0


def hole_contrast(gray: np.ndarray, ellipse) -> float:
    """How much brighter the middle of a candidate is than its own ring.

    The calibration disk has a hole: the floor shows through the centre, so a
    real disk reads bright inside and dark around it. A shadow on the sand, a
    pipe fitting and a dark patch of algae are all dark right through - and
    every one of those was being measured as a 50 mm disk and quietly bending
    the calibration.

    The test compares the candidate against itself, so it survives the lighting
    changing across the tank and from clip to clip.
    """
    (cx, cy), (d1, d2), ang = ellipse
    ra, rb = max(d1, 1.0) / 2.0, max(d2, 1.0) / 2.0
    h, w = gray.shape[:2]
    x0, y0 = int(max(0, cx - ra - rb)), int(max(0, cy - ra - rb))
    x1, y1 = int(min(w, cx + ra + rb)), int(min(h, cy + ra + rb))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    patch = gray[y0:y1, x0:x1]
    Y, X = np.mgrid[y0:y1, x0:x1]
    t = math.radians(ang)
    ca, sa = math.cos(t), math.sin(t)
    u = ((X - cx) * ca + (Y - cy) * sa) / ra
    v = (-(X - cx) * sa + (Y - cy) * ca) / rb
    r = np.sqrt(u * u + v * v)
    inner = patch[r < 0.34]
    ring = patch[(r > 0.55) & (r < 0.90)]
    if inner.size < 30 or ring.size < 60:
        return 0.0
    return float(np.median(inner) - np.median(ring))


def _candidates(gray: np.ndarray, percentile: float):
    thr = float(np.percentile(gray, percentile))
    mask = (gray < thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cnts, thr, mask


def detect_disk(image_bgr: np.ndarray, percentile: float = DARK_PERCENTILE,
                min_d: float = MIN_DIAMETER_PX, max_d: float = MAX_DIAMETER_PX,
                max_ratio: float = MAX_AXIS_RATIO, min_fill: float = MIN_FILL,
                min_hole: float = MIN_HOLE_CONTRAST):
    """Return ``(ellipse, info)`` for the dark disk, or ``(None, info)``.

    ``ellipse`` is the ``cv2.fitEllipse`` tuple on the outer rim. ``info``
    carries the numbers the choice was made on, so a rejection can be explained
    rather than merely reported.

    Size, roundness and fill are necessary but nowhere near sufficient. Near
    the frame edge the disk is frequently not in shot at all, and the largest
    dark blob is then a shadow that passes every one of those tests - which is
    exactly where a distortion measurement is most sensitive and least able to
    check itself. ``min_hole`` demands the annulus as well; pass 0 to disable.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    gray = lab[:, :, 0]
    cnts, thr, _ = _candidates(gray, percentile)

    best, best_info = None, None
    rejected = 0
    for c in cnts:
        if len(c) < 20:
            continue
        area = cv2.contourArea(c)
        if area < 1000:
            continue
        try:
            ell = cv2.fitEllipse(c)
        except cv2.error:
            continue
        (_, _), (d1, d2), _ = ell
        major, minor = max(d1, d2), min(d1, d2)
        if minor <= 0:
            continue
        ratio = major / minor
        fill = area / (np.pi * major * minor / 4.0)
        ok = (min_d <= minor and major <= max_d
              and ratio <= max_ratio and fill >= min_fill)
        if not ok:
            rejected += 1
            continue
        hole = hole_contrast(gray, ell)
        if hole < min_hole:
            rejected += 1
            continue
        # the disk is the largest thing that passes; there is no close second
        if best is None or area > best_info["area"]:
            best, best_info = ell, {"area": float(area), "axis_ratio": float(ratio),
                                    "fill": float(fill), "hole": float(hole),
                                    "threshold": thr}

    info = {"n_contours": len(cnts), "n_rejected": rejected, "threshold": thr}
    if best_info:
        info.update(best_info)
    return best, info


def fit_axis_aligned(points: np.ndarray, direction) -> Optional[tuple]:
    """Fit an ellipse whose axes are locked to ``direction`` and its normal.

    Rotate into the frame where the answer is axis-aligned and the conic loses
    its cross term, leaving

        A u^2 + C v^2 + D u + E v + F = 0

    which is linear in the five coefficients and solved by the smallest right
    singular vector. Dropping the cross term is the whole point: it is the term
    that carries the orientation, and the orientation is known.

    Returns a cv2-style ((cx, cy), (d1, d2), angle) with ``d1`` along
    ``direction``, or None when the solution is not a real ellipse.
    """
    ux, uy = float(direction[0]), float(direction[1])
    n = math.hypot(ux, uy)
    if n <= 0 or len(points) < 8:
        return None
    ux, uy = ux / n, uy / n

    p = np.asarray(points, dtype=float)
    # centre the points first, so u^2 and u are on comparable scales and the
    # SVD is not solving a badly conditioned system
    mx, my = p[:, 0].mean(), p[:, 1].mean()
    q = p - (mx, my)
    u = q[:, 0] * ux + q[:, 1] * uy
    v = -q[:, 0] * uy + q[:, 1] * ux
    s = float(np.sqrt((u ** 2 + v ** 2).mean()))
    if s <= 0:
        return None
    u, v = u / s, v / s

    M = np.stack([u * u, v * v, u, v, np.ones_like(u)], axis=1)
    try:
        _, _, vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    A, C, D, E, F = vt[-1]
    if A == 0 or C == 0 or A * C <= 0:
        return None            # a hyperbola or a degenerate conic, not a disk
    u0, v0 = -D / (2 * A), -E / (2 * C)
    K = A * u0 ** 2 + C * v0 ** 2 - F
    if K / A <= 0 or K / C <= 0:
        return None
    a, b = math.sqrt(K / A), math.sqrt(K / C)

    a, b = a * s, b * s
    u0, v0 = u0 * s, v0 * s
    cx = mx + u0 * ux - v0 * uy
    cy = my + u0 * uy + v0 * ux
    return ((cx, cy), (2 * a, 2 * b), math.degrees(math.atan2(uy, ux)))


def refine_subpixel(image_bgr: np.ndarray, ellipse, band: float = 12.0,
                    radial_dir=None):
    """Re-fit the rim on the intensity gradient, for sub-pixel edge placement.

    A threshold puts the boundary wherever the cut happens to fall, which moves
    with lighting. The gradient ridge does not: it sits on the physical edge.
    Since the lens-to-floor distance scales inversely with the measured
    diameter, half a pixel here is 0.15% there, and worth the extra step.

    ``radial_dir`` locks the fitted axes to that direction and its normal. Pass
    it whenever the optical centre is known: the orientation of a disk's image
    is fixed by the lens's rotational symmetry, so fitting it is spending a
    degree of freedom on a parameter whose true value is zero, and near a
    circle - which every one of these disks is, to within a few percent - that
    parameter is not even identifiable.

    Returns a new ellipse, or the original if the refinement is not usable.
    """
    (cx, cy), (d1, d2), ang = ellipse
    r_out = max(d1, d2) / 2.0 + band
    x0, y0 = int(max(0, cx - r_out)), int(max(0, cy - r_out))
    x1 = int(min(image_bgr.shape[1], cx + r_out))
    y1 = int(min(image_bgr.shape[0], cy + r_out))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return ellipse

    crop = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    crop = cv2.GaussianBlur(crop, (5, 5), 0)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    # walk out along many rays from the centre and take the strongest gradient
    ccx, ccy = cx - x0, cy - y0
    pts = []
    for k in range(180):
        t = 2 * np.pi * k / 180
        u = np.array([np.cos(t), np.sin(t)])
        rs = np.arange(max(4.0, min(d1, d2) / 2.0 - band), r_out, 0.5)
        xs = ccx + rs * u[0]
        ys = ccy + rs * u[1]
        inside = (xs >= 1) & (ys >= 1) & (xs < crop.shape[1] - 1) & (ys < crop.shape[0] - 1)
        if inside.sum() < 5:
            continue
        xs, ys, rs = xs[inside], ys[inside], rs[inside]
        vals = cv2.remap(mag, xs.astype(np.float32).reshape(-1, 1),
                         ys.astype(np.float32).reshape(-1, 1),
                         cv2.INTER_LINEAR).ravel()
        i = int(np.argmax(vals))
        if 0 < i < len(vals) - 1:      # parabola through the three samples
            a, b, c = vals[i - 1], vals[i], vals[i + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if abs(denom) > 1e-6 else 0.0
            r = rs[i] + shift * 0.5
        else:
            r = rs[i]
        pts.append([ccx + r * u[0], ccy + r * u[1]])

    if len(pts) < 30:
        return ellipse
    ell = None
    if radial_dir is not None:
        ell = fit_axis_aligned(np.asarray(pts, dtype=float), radial_dir)
    if ell is None:
        try:
            ell = cv2.fitEllipse(np.asarray(pts, dtype=np.float32))
        except cv2.error:
            return ellipse
    (nx, ny), (n1, n2), nang = ell
    # a refinement that moves the rim by more than the search band is not a
    # refinement; keep the threshold result rather than a wild fit
    if abs(max(n1, n2) - max(d1, d2)) > 2 * band:
        return ellipse
    return ((nx + x0, ny + y0), (n1, n2), nang)
