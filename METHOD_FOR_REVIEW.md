# Scale from GoPro GPMF lens metadata — method for review

I am measuring the distance from a submerged GoPro lens to a pond floor, using a
disk of known diameter lying on the floor. The disk's diameter in pixels plus a
focal length in pixels gives the distance. This document sets out how I obtain
that focal length, and asks for the method to be attacked.

Please treat every claim below as a claim to be checked, not as background.

---

## 1. The setup

- Camera: GoPro HERO11 Black, looking straight down, lens slightly submerged,
  attached to a float.
- Calibration target: a rigid disk, **43.6 mm** outer diameter, **2.9 mm**
  thick, a flat annulus (it has a central hole), lying on the pond floor.
- The disk is measured in the image, in pixels, on full-resolution frames.
- Wanted: `h`, the distance from the lens to the disk's face, and from there to
  the floor.

For a pinhole of focal length `f` pixels, an object of size `D` at distance `h`
spans `d = f·D/h` pixels, so

```
h = f · D / d
```

Everything hinges on `f`, in **pixels per radian**. That is the only unknown.

---

## 2. The data available

Every GoPro clip carries a GPMF metadata box inside the MP4 `udta` atom. Inside
it there is a device block named `Large FOV` containing, among others:

| key | mode A | mode B | mode C |
|---|---|---|---|
| `VRES` | 5312 × 2988 | 5312 × 2988 | 5312 × 3984 |
| `ARUW` / `ARWA` | 1.7778 / 1.7778 | 1.7778 / 1.7778 | 1.3333 / 1.3333 |
| `VFOV` | `W` | `W` | `W` |
| `ZFOV` | 110.2899 | 112.4377 | 138.2256 |
| `ZMPL` | 0.555850 | 0.567846 | 0.654883 |
| `POLY` a1..a4 | 1.815129, +0.105895, −0.654684, +0.350233 | *identical* | 1.986052, +0.126777, −0.857593, +0.501984 |
| `MAPX` / `MAPY` | 1 / 1 | 1 / 1 | 1 / 1 |
| `MXCF` / `MYCF` | `x1` / `y1` | | |
| `PYCF` | `r0 r1 r2 r3 r4 r5 r6` | | |
| `DZST` / `DZMX` | 34 / 1.4 | 28 / 1.4 | 0 / 1.4 |
| `EISE` / `EISA` | Y / `HS EIS` | Y / `HS EIS` | Y / `HS EIS` |

`POLY` is a 7-element array; elements 5 and 6 are zero, element 0 is zero.

Modes A and B are the **same camera body and the same lens serial**, and their
`POLY` arrays are byte-identical. Mode C is a different body of the same model.

**There is no public specification for these keys.** GoPro's own maintainer, in
GoPro's Labs discussion #711 on GPMF FourCCs, writes: *"There is no public list
to my knowledge... I don't have time to document them all, plus I only know the
few I use."* So what follows is a reverse-engineered reading, defended by
consistency checks rather than by citation. That is the central weakness and I
would like it probed.

---

## 3. The claim

**`POLY` maps a normalised image radius `r` to the ray's angle from the optical
axis, in radians:**

```
theta(r) = a1·r + a2·r^2 + a3·r^3 + a4·r^4          [radians]
```

**`ZMPL` is the value of `r` at the corner of the delivered frame.**

`r` is dimensionless. `ZMPL` is the only thing that ties it to pixels.

An alternative reading has been proposed to me: that `POLY` is a radial
*distortion* polynomial mapping an ideal radius to a distorted radius,
`r_distorted = k0 + k1·r_ideal + k2·r_ideal^2 + ...`. Section 4 is why I reject
that reading for this key. Note that the same block also contains `MAPX`/`MAPY`
with power labels in `MXCF`/`MYCF`/`PYCF`, which do look like a warp map, and
which are identity (= 1) in all my clips.

---

## 4. Evidence for the claim

### 4.1 `POLY` evaluated at `ZMPL` reproduces `ZFOV`, in three different modes

`ZFOV` is recorded separately in the same block. If `POLY` returns radians and
`ZMPL` is the corner, then `2·theta(ZMPL)` must equal the diagonal field of
view.

| mode | `POLY(ZMPL)` | ×2, read as radians | recorded `ZFOV` | gap |
|---|---|---|---|---|
| A | 0.962656 | **110.3122°** | 110.2899° | +0.022° |
| B | 0.981402 | **112.4604°** | 112.4377° | +0.023° |
| C | 1.206469 | **138.2511°** | 138.2256° | +0.026° |

Three modes, three different `POLY`/`ZMPL` pairs, three matches to 0.03°.

Under the radius-to-radius reading, `POLY(ZMPL)` is a dimensionless radius near
1, and the diagonal field of view would have to be 1.93°, 1.96°, 2.41°. A GoPro
Wide lens is not a 2° lens.

### 4.2 The magnitude of `a1`

`a1` is 1.815 (modes A, B) and 1.986 (mode C). A radius-to-radius distortion map
is a small perturbation of the identity, so its linear coefficient sits near
1.0. A value near 2.0 is what a wide lens subtends **in radians** at the edge of
its image circle (2 rad = 115°).

### 4.3 The reading reproduces a figure the manufacturer publishes

`DZST` appears to be a digital-zoom percentage between 1.0 and `DZMX`:

```
z = 1 + (DZST/100) · (DZMX − 1)
```

Testing that: modes A and B are the same body, same lens, same resolution, same
`POLY`, and differ only in `DZST` (34 vs 28) and `ZMPL`.

```
mode A:  z = 1.136    ZMPL · z = 0.631445
mode B:  z = 1.112    ZMPL · z = 0.631445
```

The two agree to 1.7 × 10⁻⁸. So `ZMPL = ZMPL_uncropped / z`, and the uncropped
16:9 corner sits at `r = 0.631445`.

Now ask `POLY` for the field of view at the middle of each edge of the
**uncropped** frame — that is, sample the same polynomial at two other radii:

```
U = R_max / ZMPL              pixels per unit r
r_x = ((W−1)/2) / U           mid of the long edge
r_y = ((H−1)/2) / U           mid of the short edge
HFOV = 2·theta(r_x)           VFOV = 2·theta(r_y)
```

| | HFOV | VFOV |
|---|---|---|
| as delivered (mode A) | 97.30° | 56.28° |
| crop undone (`ZMPL·z`) | **109.33°** | **63.69°** |
| GoPro publishes for Wide 16:9 | 109° | 63° |

Mode B, undone the same way, gives the same 109.33° × 63.69°, as it must.

This chain does not even start unless `POLY` returns an angle: under the
radius-to-radius reading there is no angle anywhere in the block, and no focal
length can be extracted from it at all.

**What would falsify the claim:** any one of the three `ZFOV` matches failing,
particularly mode C where the angle differs by 28°; or the recovered
109.33 × 63.69 not matching the published pair. Both tests could easily have
failed.

**What the evidence does not establish:** that no third reading also passes both
tests. I have not proved uniqueness.

---

## 5. The derivation

### Step 1 — tie `r` to pixels

The frame corner is simultaneously at `R_max` pixels from the frame centre and
at `r = ZMPL`. Pixel sampling on the sensor is uniform, so `r` is proportional
to pixel radius, and the corner fixes the constant:

```
R_max = hypot((W−1)/2, (H−1)/2)
U     = R_max / ZMPL                     [pixels per unit r]
r     = R / U
```

Mode A: `R_max = 3046.67 px`, `U = 3046.67 / 0.555850 = 5481.11 px`.

Note `U > R_max`: `r = 1` lies outside the delivered frame. The frame is a crop
inside the lens's image circle.

### Step 2 — the paraxial slope

Near the axis `r` is small and `r²`, `r³`, `r⁴` vanish faster than `r`, so
`theta ≈ a1·r` and

```
f_air = U / a1 = R_max / (ZMPL · a1)
```

Mode A: `f_air = 5481.11 / 1.815129 = 3019.68 px/rad`.

How good the linearisation is, mode A, as a fraction of the full polynomial:

| rho = R/R_max | theta / (a1·r) |
|---|---|
| 0.05 | 1.00135 |
| 0.15 | 1.00247 |
| 0.30 | 1.00059 |
| 1.00 | 0.95413 |

### Step 3 — angles to a flat floor

A flat floor perpendicular to the axis at distance `h`: a point at angle
`theta` lies at horizontal distance `x = h·tan(theta)`. Near the axis
`tan(theta) ≈ theta`, so

```
x ≈ h · theta        and        R ≈ f · x / h
```

This is the pinhole relation, but it is *derived* from the measured mapping in
the paraxial limit, not assumed over the whole frame.

### Step 4 — the water

The housing is full of air; outside is water, behind a flat port. Snell's law at
the port:

```
sin(theta_air) = n · sin(theta_water)          n = 1.333
```

Near the axis this is `theta_air ≈ n · theta_water`. The chain is therefore two
linear maps in series — port, then lens — and their slopes multiply:

```
f = n · f_air
```

Mode A: `f = 1.333 × 3019.68 = 4025.23 px/rad`.

The lens itself is unchanged; only what arrives at it changes. That is what
makes the manufacturer's in-air calibration usable under water.

### Step 5 — invert with the disk

```
h_to_disk_face = f · D / d
h_to_floor     = h_to_disk_face + t
```

`d` is the disk's diameter in pixels. For a disk lying flat I use the
equal-area diameter `d_eq = sqrt(d_radial · d_tangential)` from an ellipse fit
with axes locked to the radius, and `t = 2.9 mm`. For a disk tipped on a cord I
use the long axis measured by hand (a tilt foreshortens only *across* its own
rotation axis, so the long axis is still the true diameter) and `t = 1.45 mm`,
half the thickness, because such a disk pivots about its own centre and that
centre stays on the floor.

### Step 6 — self-consistency check

At the resulting `h`, one pixel on the disk's plane covers `h/f` mm, so the disk
must span `d · h / f = D` mm. It does, by construction — but it catches
arithmetic slips.

---

## 6. Worked example

Mode A, a disk measured at `d_eq = 335.00 px`:

```
R_max  = hypot(2655.5, 1493.5)            = 3046.67 px
U      = 3046.67 / 0.555850               = 5481.11 px per unit r
f_air  = 5481.11 / 1.815129               = 3019.68 px/rad
f      = 1.333 × 3019.68                  = 4025.23 px/rad
h_disk = 43.6 × 4025.23 / 335.00          = 523.88 mm
h_floor= 523.88 + 2.9                     = 526.78 mm
check  : 523.88 / 4025.23 = 0.130149 mm/px ; 335.00 × 0.130149 = 43.60 mm
```

The three modes give:

| mode | `f_air` | `f = n·f_air` | `h_disk` |
|---|---|---|---|
| A | 3019.68 | 4025.23 | 175500 / d |
| B | 2955.88 | 3940.19 | 171792 / d |
| C | 2552.07 | 3401.91 | 148323 / d |

---

## 7. The competing model, and the size of the disagreement

The obvious alternative is to treat the camera as rectilinear — `R = f·tan(theta)`
— and take the angle from `ZFOV`, corrected for water, with the frame diagonal
as the pixel count:

```
half   = asin(sin(ZFOV/2) / n)
f_rect = hypot(W, H) / (2 · tan(half))
```

| mode | `f_rect` | `f = n·f_air` | ratio |
|---|---|---|---|
| A | 3901.02 | 4025.23 | 1.03184 |
| B | 3820.85 | 3940.19 | 1.03124 |
| C | 3378.66 | 3401.91 | 1.00688 |

My objection to the rectilinear model: it is anchored at the frame **corner** —
forced exact there by construction — and then extrapolated inward, whereas all
my disks sit at `rho < 0.25`, near the axis. `POLY`'s coefficients `a2..a4` are
the measurement of how far this lens is from rectilinear, and they are not
small. Note also that the gap is not a constant: 3.18% in 16:9, 0.69% in 4:3,
because the corner sits at a different place on the curve in each format.

The two models make one parameter-free, `h`-independent prediction that differs:
a pinhole images a flat floor with no distortion at all, so a circle stays a
circle and `d_radial/d_tangential = 1` at every `rho`; the `POLY` model predicts
radial compression, 0.5% at `rho = 0.15` and 2.2% at `rho = 0.5`. All my
accepted disks are inside `rho = 0.24`, where the difference is below the
per-disk noise, so this test has not yet been run.

---

## 8. Assumptions I am aware of

1. **The reading of `POLY` and `ZMPL` is reverse-engineered**, not documented.
   Verified three ways (§4); not proved unique.
2. **Paraxial only.** Off the axis a disk images smaller than on it, radially
   more than tangentially. Ignoring that biases `h` upward by +0.25% at
   `rho = 0.05`, +0.78% at `rho = 0.15`, +3.1% at the frame corner (mode A).
   This is why I restrict the calibration to `rho <= 0.15`.
3. **The flat port is flat and perpendicular to the axis**, so refraction is
   rotationally symmetric and preserves azimuth. A dome port would break the
   whole radial model.
4. **The port's thickness and its standoff from the entrance pupil are not
   modelled at all.** A flat port forms a virtual image nearer than the object,
   by an amount that depends on angle. The single factor `n` ignores this. I
   believe this is the largest unmodelled term.
5. **`n = 1.333`** carries the water's temperature and salinity, worth a few
   tenths of a percent.
6. **The optical centre is taken as the geometric frame centre.** Stabilisation
   is on (`EISA = HS EIS`), and HyperSmooth works by moving a window around a
   wider sensor image, so the frame centre coincides with the optical axis only
   on average. A first-harmonic diagnostic in my fit reads 0.93%, which should
   be zero.
7. **`f` is per recording mode, not per camera.** Modes A and B are the same
   body and the same lens with `POLY` byte-identical, and their `f` differ by
   2.1% purely because the stabilisation crop differs. Resolution, frame rate
   and the digital-lens label are identical between them.

---

## 9. What I would like checked

1. Is the radius-to-angle reading of `POLY` right, and is there a third reading
   that also passes both tests in §4?
2. Is `f = n · f_air` the correct treatment of a flat port near the axis, and
   how large is the error from ignoring port thickness and standoff?
3. Is the paraxial restriction handled correctly — should the off-axis
   magnification correction in §8.2 be applied rather than the region simply
   restricted?
4. Is the equal-area diameter the right reduction of a fitted ellipse for this
   purpose, and is the `t` vs `t/2` treatment of a tipped disk correct?
5. Is there any independent way to validate `f` that I have not used?

### Sanity figures, for anyone reproducing this

The lens-to-floor distance over 48 accepted disks at five positions in one tank,
`rho <= 0.15`, mode A: **525.2 mm** by the `POLY` model, **508.8 mm** by the
rectilinear model. Measured water depth 560–570 mm by tape, which puts the lens
40 mm or 56 mm below the surface respectively. The camera body is 34 mm tall and
floats, which favours the `POLY` model but does not settle it, because the
camera hangs below the float rather than floating by itself.
