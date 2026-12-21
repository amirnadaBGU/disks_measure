#!/usr/bin/env python3
"""Calibration-disk measurement, from raw clips to the lens-to-floor distance.

The chain::

    python disk.py process            # measure every clip under raw_videos/
    python review.py                  # correct and accept the fits in a browser
    python disk.py status             # how much has been reviewed
    python disk.py fit                # h at each position, and the magnification

Why the disks and not the fish: a disk is rigid, has no posture, and its rim is
where the material ends. Fitting an ellipse to it reads the magnification along
the radius and across it *at the same instant*, which no fish can do - a fish
only ever lies in one direction at a time. And because the camera moves while
the disk stays put, one clip shows the same physical circle at many places in
the frame, so it is its own control: any change in its size with position is
the lens, not the floor.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from diskmeasure import store, video

DEFAULT_RAW = "raw_videos"
DEFAULT_OUT = "output"
DEFAULT_DATA = "disk data.txt"


def cmd_process(args):
    data = store.read_disk_data(args.data)
    if not data["diameter_mm"]:
        print(f"no disk diameter found in {args.data}", file=sys.stderr)
        return 1
    print(f"disk {data['diameter_mm']:.0f} mm across, {data['thickness_mm']:.0f} mm thick")
    print(f"depths: {data['water_level_mm']}\n")

    clips = video.find_clips(args.raw)
    if not clips:
        print(f"no clips under {args.raw}", file=sys.stderr)
        return 1

    only = set(args.only.split(",")) if args.only else None
    wanted = None
    if args.frames:
        try:
            wanted = {int(x) for x in args.frames.split(",") if x.strip()}
        except ValueError:
            print("--frames must be whole numbers: " + repr(args.frames),
                  file=sys.stderr)
            return 1
        print("measuring exactly " + str(sorted(wanted)))
        print()
    done, skipped = 0, []
    for pos, paths in clips.items():
        if only and pos not in only:
            continue
        depth = store.depth_for(pos, data)
        for p in paths:
            out_dir = Path(args.out) / (args.name or pos) / p.stem
            if out_dir.exists() and not (args.force or args.append):
                print(f"[{pos}] {p.name}  already measured, skipping "
                      "(--force to redo)")
                skipped.append(f"{pos}/{p.name}")
                continue
            print(f"[{pos}] {p.name}   depth {depth} mm")
            video.process_clip(p, args.out, pos, every=args.every,
                               water_level_mm=depth,
                               diameter_mm=data["diameter_mm"],
                               thickness_mm=data["thickness_mm"],
                               refine=not args.no_refine,
                               start_frame=args.start_frame,
                               end_frame=args.end_frame, frame_list=wanted,
                               append=args.append, clahe=args.clahe,
                               name=args.name, note=args.note,
                               progress=(print if args.verbose else lambda *_: None))
            done += 1
    print(f"\nmeasured {done} clip(s) into {args.out}")
    return 0


def depth_txt(v):
    return "" if v is None else f"{v:.0f}"


def cmd_status(args):
    rows = store.progress(args.out)
    if not rows:
        print(f"nothing under {args.out}")
        return 1
    w = max(len(r["position"]) for r in rows)
    print(f"{'position':<{w}}  {'clip':<14} {'frames':>7} {'acc':>5} {'rej':>5} "
          f"{'pending':>8} {'depth mm':>9}")
    tot = {"total": 0, store.ACCEPTED: 0, store.REJECTED: 0, store.PENDING: 0}
    for r in rows:
        for k in tot:
            tot[k] += r.get(k, 0)
        print(f"{r['position']:<{w}}  {r['clip']:<14} {r['total']:>7} "
              f"{r[store.ACCEPTED]:>5} {r[store.REJECTED]:>5} {r[store.PENDING]:>8} "
              f"{depth_txt(r['water_level_mm']):>9}")
    print(f"{'ALL':<{w}}  {'':<14} {tot['total']:>7} {tot[store.ACCEPTED]:>5} "
          f"{tot[store.REJECTED]:>5} {tot[store.PENDING]:>8}")
    return 0


def cmd_rescore(args):
    """Apply the annulus test to clips measured before it existed.

    The test needs only the saved crop, not the source video, so a run that
    took ten minutes to produce can be re-judged in seconds. Frames that fail
    are marked rejected with a note saying why, which is a verdict a person can
    see and overturn in the review app - unlike deleting them, which would just
    make the frames quietly reappear on the next reprocess.
    """
    import cv2

    from diskmeasure.detect import MIN_HOLE_CONTRAST, hole_contrast

    thr = args.min_hole if args.min_hole is not None else MIN_HOLE_CONTRAST
    total = failed = missing = restored = 0
    for pos, clip, path, meta in store.iter_sets(args.out):
        crops = Path(args.out) / pos / clip / "crops"
        n_fail = 0
        for r in meta.get("frames", []):
            img = cv2.imread(str(crops / f"{r['name']}.jpg"), cv2.IMREAD_GRAYSCALE)
            if img is None:
                missing += 1
                continue
            total += 1
            e, c = r["ellipse"], r.get("crop") or {"x0": 0, "y0": 0}
            ell = ((e["cx"] - c["x0"], e["cy"] - c["y0"]), (e["d1"], e["d2"]), e["angle"])
            h = hole_contrast(img, ell)
            r["hole_contrast"] = round(h, 1)
            if h < thr:
                n_fail += 1
                failed += 1
                if not args.dry_run and r.get("status") != store.REJECTED:
                    store.set_status(r, store.REJECTED,
                                     f"no hole in the disk (contrast {h:.0f} < {thr:.0f})")
            elif (not args.dry_run and r.get("status") == store.REJECTED
                  and "no hole" in (r.get("note") or "")):
                # the fit was corrected and now shows a hole: undo our own verdict
                store.set_status(r, store.PENDING, "")
                restored += 1
        if not args.dry_run:
            store.save_meta(path, meta)
        print(f"  {pos}/{clip:<14} {len(meta.get('frames', [])):>4} frames, "
              f"{n_fail:>3} without a hole")
    print(f"\n{failed} of {total} detections are not the disk "
          f"({100 * failed / total:.1f}%)" if total else "nothing to score")
    if missing:
        print(f"{missing} frame(s) had no crop on disk and were skipped")
    if restored:
        print(f"{restored} earlier auto-rejection(s) lifted after correction")
    if args.dry_run:
        print("dry run: nothing was written")
    return 0


def cmd_thin(args):
    """Keep about one frame per second and delete the rest, images and all.

    Sampling every 5th frame of 30 fps footage puts the measurements a sixth of
    a second apart, and in a sixth of a second a hand-held camera has barely
    moved. Those neighbours are not independent looks at the disk - they are the
    same look, repeated. That does not make the average better; it makes the
    error bars *lie*, because a standard error over 1320 near-duplicates claims
    a precision that 220 genuinely different views would not support. Thinning
    to one frame a second costs almost no real information and stops the
    arithmetic overstating what the data knows.

    It also unclutters everything a person has to look at: a coverage map of
    300 overlapping rings, and a review list nobody would ever reach the end of.

    A frame that someone has already judged or corrected is never thrown away
    for a neighbour - it is promoted to be its second's representative instead.
    """
    kept_total = dropped_total = files = 0
    for pos, clip, path, meta in store.iter_sets(args.out):
        frames = meta.get("frames", [])
        fps = float(meta.get("fps") or 0)
        if not frames:
            continue
        if fps <= 0:
            print(f"  {pos}/{clip}: no frame rate recorded, skipped")
            continue

        buckets = {}
        for r in frames:
            t = float(r.get("frame_index", 0)) / fps
            b = int(round(t * args.fps))
            centre = b / args.fps
            # closest to the middle of its second wins, unless a neighbour has
            # been looked at by a person, which always wins
            score = (0 if (r.get("edited") or r.get("status") in
                           (store.ACCEPTED, store.REJECTED)) else 1,
                     abs(t - centre))
            if b not in buckets or score < buckets[b][0]:
                buckets[b] = (score, r)

        keep = {r["name"] for _, r in buckets.values()}
        drop = [r for r in frames if r["name"] not in keep]
        kept_total += len(keep)
        dropped_total += len(drop)
        print(f"  {pos}/{clip:<12} {len(frames):>4} -> {len(keep):>3} frames "
              f"({len(drop)} dropped)")
        if args.dry_run:
            continue

        meta["frames"] = [r for r in frames if r["name"] in keep]
        meta["thinned_to_fps"] = args.fps
        store.save_meta(path, meta)
        for sub in ("crops", "full"):
            d = Path(args.out) / pos / clip / sub
            for r in drop:
                f = d / f"{r['name']}.jpg"
                if f.exists():
                    f.unlink()
                    files += 1

    print(f"\nkept {kept_total}, dropped {dropped_total} frame(s)"
          + (f" and {files} image file(s)" if files else ""))
    if args.dry_run:
        print("dry run: nothing was deleted")
    else:
        print("re-run 'disk.py process --force' to get the dropped frames back")
    return 0


def cmd_pair(args):
    """Build two identical copies of one set, to be tagged by two conventions.

    The disk is 5 mm thick, so at an oblique angle its side wall is in view and
    the dark blob is longer along the radius than the disk really is. Whether
    the automatic fit is catching that wall cannot be settled by argument: the
    wall and the lens both stretch the radial direction and both grow with the
    distance from the centre.

    Tagging the same frames twice settles it. One copy gets the top face alone,
    the other the whole silhouette including the wall. Because the frames are
    identical, the paired difference between the two taggings is the wall and
    nothing else - no model of the lens is involved, and the answer comes out in
    millimetres of thickness that can be checked against a ruler.
    """
    import shutil

    src = Path(args.out) / args.source
    if not src.exists():
        print(f"{src} does not exist. Process it first.", file=sys.stderr)
        return 1
    made = []
    for name, note in ((args.first, args.first_note), (args.second, args.second_note)):
        dst = Path(args.out) / name
        if dst.exists():
            if not args.force:
                print(f"{dst} already exists (--force to replace)", file=sys.stderr)
                return 1
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        n = 0
        for clip_dir in sorted(d for d in dst.iterdir() if d.is_dir()):
            mj = clip_dir / "measure.json"
            if not mj.exists():
                continue
            meta = json.loads(mj.read_text(encoding="utf-8"))
            meta["position"] = name
            meta["tagging_note"] = note
            # the same frames as the source set: never pool these into a fit
            meta["experiment"] = True
            # the two copies must start from the same fits but be judged
            # independently, so no verdict carries over
            for r in meta.get("frames", []):
                r["status"] = store.PENDING
                r["note"] = ""
                r["edited"] = False
            store.save_meta(mj, meta)
            n += len(meta.get("frames", []))
        made.append((name, n))
        print(f"  {name:<32} {n:>4} frames   {note}")
    print(f"\ncopied {args.source} into {len(made)} sets. Tag both, then:")
    print(f"  python disk.py compare \"{args.first}\" \"{args.second}\"")
    return 0


def cmd_compare(args):
    """What two taggings of the same frames disagree about, and what it means.

    Only frames present and accepted in both sets are used, and each is compared
    with itself. That removes the lens, the camera height, the disk, and every
    other thing the two have in common - whatever is left is the difference in
    convention.

    If the second convention includes the disk's side wall, the difference must
    appear in the radial direction only, must grow with distance from the
    optical centre, and must have the slope a 5 mm wall implies. The tangential
    direction is the control: the wall cannot touch it, so a difference there
    is tagging noise and sets the scale for judging the radial one.
    """
    import numpy as np

    from diskmeasure import height as H

    def load(name):
        out, fs, depth = {}, None, None
        for pos, clip, _, meta in store.iter_sets(args.out):
            if pos != name:
                continue
            fs = fs or meta.get("frame_size")
            depth = depth or meta.get("water_level_mm")
            for r in meta.get("frames", []):
                out[f"{clip}/{r['name']}"] = r
        return out, fs, depth

    A, fs, depth = load(args.first)
    B, _, _ = load(args.second)
    if not A or not B:
        print(f"need both {args.first!r} and {args.second!r} under {args.out}",
              file=sys.stderr)
        return 1

    want = (store.ACCEPTED,) if not args.include_pending else (store.ACCEPTED, store.PENDING)
    keys = [k for k in A if k in B
            and A[k].get("status") in want and B[k].get("status") in want]
    edited = sum(1 for k in keys if A[k].get("edited") or B[k].get("edited"))
    print(f"{len(A)} vs {len(B)} frames, {len(keys)} usable in both "
          f"({edited} touched by hand)")
    if len(keys) < 5:
        print("not enough tagged frames in both sets yet", file=sys.stderr)
        return 1

    rho = np.array([A[k]["rho"] for k in keys])
    dr = np.array([B[k]["d_radial_px"] / A[k]["d_radial_px"] - 1 for k in keys])
    dt = np.array([B[k]["d_tangential_px"] / A[k]["d_tangential_px"] - 1 for k in keys])

    print(f"\n{args.second} minus {args.first}, per frame")
    print(f"  {'rho band':>12} {'n':>4} {'radial %':>10} {'tangential %':>14}")
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        m = (rho >= lo) & (rho < hi)
        if m.sum() < 2:
            continue
        print(f"  {lo:.1f}-{hi:.1f}".rjust(12) + f" {m.sum():>4} "
              f"{100*np.median(dr[m]):>10.2f} {100*np.median(dt[m]):>14.2f}")

    # the wall adds t*(R - D/2)/(h*D) to the radial width and nothing to the
    # tangential one, so the radial difference should be a straight line in rho
    X = np.stack([rho, np.ones_like(rho)], 1)
    (slope, icept), *_ = np.linalg.lstsq(X, dr, rcond=None)
    res = dr - X @ (slope, icept)
    s2 = float(res @ res) / max(len(dr) - 2, 1)
    se = math.sqrt(s2 * float(np.linalg.inv(X.T @ X)[0, 0]))

    f_px = H.focal_px(args.hfov, fs[0])
    r_max = math.hypot((fs[0] - 1) / 2, (fs[1] - 1) / 2)
    h_mm = args.height_mm
    D = args.diameter_mm
    # rho -> horizontal offset in mm, then the predicted slope per unit rho
    mm_per_rho = r_max * h_mm / f_px
    pred = args.thickness_mm * mm_per_rho / (h_mm * D)

    print(f"\nradial difference fitted as a straight line in rho:")
    print(f"  slope {100*slope:+.2f}% +- {100*se:.2f} per unit rho, "
          f"intercept {100*icept:+.2f}%")
    print(f"  a {args.thickness_mm:.0f} mm wall at h = {h_mm:.0f} mm predicts "
          f"{100*pred:+.2f}% per unit rho")
    if se > 0:
        print(f"  that is {(slope - pred)/se:+.1f} standard errors from the "
              "prediction, and " f"{slope/se:+.1f} from zero")
    if slope > 0 and pred > 0:
        print(f"  -> the difference behaves like a wall of "
              f"{args.thickness_mm*slope/pred:.1f} mm")

    tan_sd = float(np.std(dt))
    print(f"\ncontrol: the tangential difference is "
          f"{100*np.median(dt):+.2f}% with a spread of {100*tan_sd:.2f}%")
    print("  the wall cannot affect the tangential width, so this is pure")
    print("  tagging noise - the radial number has to beat it to mean anything")
    return 0


def cmd_height(args):
    """The lens-to-floor distance at each position, from the field of view.

    The same calculation the review app's panel makes, on the command line so
    the number can be reproduced and diffed rather than only clicked at.
    """
    from diskmeasure import height as H

    hfov, vfov = args.hfov, args.vfov
    if args.preset:
        if args.preset not in H.FOV_PRESETS:
            print(f"unknown preset. Known: {', '.join(H.FOV_PRESETS)}", file=sys.stderr)
            return 1
        hfov, vfov = H.FOV_PRESETS[args.preset]
    elif hfov is None and vfov is None:
        hfov, vfov = H.FOV_PRESETS[H.DEFAULT_PRESET]
        print(f"using the default field of view: {H.DEFAULT_PRESET}")
    n = H.WATER_N if args.through_water else 1.0
    max_rho = args.max_rho if args.max_rho is not None else H.INNER_RHO

    by_pos = {}
    for pos, clip, _, meta in store.iter_sets(args.out):
        d = by_pos.setdefault(pos, {"records": [], "meta": meta})
        for r in meta.get("frames", []):
            d["records"].append({**r, "clip": clip})

    if not by_pos:
        print(f"nothing measured under {args.out}", file=sys.stderr)
        return 1

    print(f"HFOV {hfov} deg, VFOV {vfov} deg, refractive index {n}")
    print(f"averaging the disks inside rho <= {max_rho}"
          + (" (rejected included)" if args.include_rejected else "") + "\n")
    w = max(len(p) for p in by_pos)
    print(f"{'position':<{w}}  {'n':>4} {'disk px':>8} {'sd %':>6} {'mm/px':>8} "
          f"{'floor mm':>9} {'+-':>5} {'vs water':>9}")
    for pos in sorted(by_pos, key=lambda p: store.POSITIONS.index(p)
                      if p in store.POSITIONS else 99):
        d = by_pos[pos]
        m = d["meta"]
        fs = m.get("frame_size") or [5312, 2988]
        # a rho cut is a centred region, expressed the way the fit talks
        cx, cy = (fs[0] - 1) / 2, (fs[1] - 1) / 2
        corner = math.hypot(cx, cy)
        recs = [r for r in d["records"]
                if r.get("rho") is not None and r["rho"] <= max_rho]
        r = H.measure(recs, frame_size=fs,
                      diameter_mm=m.get("diameter_mm") or 43.6,
                      thickness_mm=m.get("thickness_mm") if m.get("thickness_mm")
                      is not None else 2.9,
                      hfov_deg=hfov, vfov_deg=vfov, kind=args.kind, n_medium=n,
                      water_level_mm=m.get("water_level_mm"),
                      include_rejected=args.include_rejected)
        if not r["n"]:
            print(f"{pos:<{w}}  {'-':>4}  no disks inside that radius")
            continue
        print(f"{pos:<{w}}  {r['n']:>4} {r['d_mean_px']:>8.2f} {r['d_sd_pct'] or 0:>6.2f} "
              f"{r['mm_per_px']:>8.4f} {r.get('h_to_floor_mm') or float('nan'):>9.1f} "
              f"{r.get('h_sem_mm') or float('nan'):>5.1f} "
              f"{r.get('lens_above_water_mm') or float('nan'):>+9.1f}")
    if vfov and hfov:
        fh, fv = H.focal_px(hfov, 5312), H.focal_px(vfov, 2988)
        print(f"\nfocal length {fh:.0f} px from HFOV, {fv:.0f} px from VFOV "
              f"({100*(fv-fh)/fh:+.2f}%). Every height scales with whichever is right.")
    print("'vs water' is the lens height above the measured surface: negative "
          "means it was under water.")
    return 0


def cmd_fit(args):
    from diskmeasure import fit as F

    statuses = (store.PENDING, store.ACCEPTED) if args.include_pending else (store.ACCEPTED,)
    samples = F.collect(args.out, statuses=statuses,
                        max_ratio=args.max_ratio, min_fill=args.min_fill)
    if args.max_rho:
        samples = [s for s in samples if s.rho <= args.max_rho]
    if len(samples) < 6:
        print(f"only {len(samples)} usable frame(s) under {args.out}. "
              "Accept some in review.py, or pass --include-pending.", file=sys.stderr)
        return 1

    by_clip = {}
    for s in samples:
        by_clip.setdefault(s.key, []).append(s)
    print(f"{len(samples)} disk measurements from {len(by_clip)} clip(s)"
          f"{' (pending included)' if args.include_pending else ''}\n")

    robust = not args.plain
    results = F.compare(samples, robust)
    label = "robust rms %" if robust else "rms %"
    print(f"{'model':<9} {'params':>6} {label:>13} {'all %':>7}   coefficients")
    print(f"{'flat':<9} {0:>6} {F.flat_rms(samples, robust):>13.3f} {'':>7}   "
          "(no field: every disk the same size in its clip)")
    for name, r in results.items():
        coef = "  ".join(f"{n}={b:+.4f}+-{e:.4f}" for n, b, e in
                         zip(r.names, r.beta, r.se))
        print(f"{name:<9} {len(r.beta):>6} {r.rms_pct:>13.3f} "
              f"{r.plain_rms_pct:>7.3f}   {coef}")
    if robust:
        print("  'robust rms' ignores the frames the fit judged broken, 'all' "
              "includes them;\n  a large gap between the two is how many crops "
              "still need a human.")

    res = results[args.model]
    lo, hi = res.rho_range
    print(f"\nfitted over rho {lo:.2f}..{hi:.2f}; outside that range the curve "
          "is an extrapolation.\n")

    print("magnification (1.000 = the same size as at the optical centre)")
    print(f"  {'rho':>5} {'M_radial':>10} {'M_tangential':>13} {'mean':>8}")
    for rho in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        mr, mt = res.m(rho)
        flag = "" if lo - 0.05 <= rho <= hi + 0.05 else "   <- extrapolated"
        print(f"  {rho:>5.1f} {float(mr):>10.4f} {float(mt):>13.4f} "
              f"{float(mr + mt) / 2:>8.4f}{flag}")

    print("\nper clip, at the optical centre")
    print(f"  {'clip':<28} {'n':>4} {'px/disk':>9} {'mm/px':>8} {'depth':>7} {'h mm':>8}")
    depths = {}
    mmpp = F.scale_mm_per_px(res)
    heights = F.height_from_focal(res, args.focal_px)
    for k in sorted(by_clip):
        d = by_clip[k][0].water_level_mm
        if d:
            depths[k] = float(d)
        print(f"  {k:<28} {len(by_clip[k]):>4} {res.scale[k]:>9.2f} "
              f"{mmpp[k]:>8.4f} {depth_txt(d):>7} {heights[k]:>8.0f}")
    print(f"  h assumes f = {args.focal_px:.0f} px. The disk fixes f/h only; "
          "change --focal-px and every h scales with it.")

    step = F.height_from_depth_step(res, depths)
    if step:
        print(f"\nh from the {step['step_mm']:.0f} mm floor step, with no focal length:")
        print(f"  scales differ by {step['effect_pct']:+.2f}%, and the clips within "
              f"a depth group differ by {step['within_group_spread_pct']:.2f}%")
        if step["within_group_spread_pct"] > abs(step["effect_pct"]) / 2:
            print("  -> the spread between clips is comparable to the effect, so "
                  "this route does NOT resolve h. Use --focal-px.")
        else:
            print(f"  -> h = {step['h_shallow_mm']:.0f} mm to the shallow floor, "
                  f"{step['h_deep_mm']:.0f} mm to the deep one")

    if args.cv:
        print("\nleave-one-clip-out (the shape fitted on the others, held-out rms %)")
        held = F.leave_one_clip_out(samples, args.model, robust)
        for k, v in sorted(held.items()):
            print(f"  {k:<28} {v:>7.3f}")
        if held:
            print(f"  {'mean':<28} {sum(held.values()) / len(held):>7.3f}   "
                  f"(in-sample {res.rms_pct:.3f}, flat "
                  f"{F.flat_rms(samples, robust):.3f})")

    if args.json:
        out = {"model": res.model,
               "coefficients": dict(zip(res.names, res.beta.tolist())),
               "se": dict(zip(res.names, res.se.tolist())),
               "rho_range": list(res.rho_range), "n": res.n, "n_clips": res.n_clips,
               "rms_pct": res.rms_pct, "plain_rms_pct": res.plain_rms_pct,
               "flat_rms_pct": F.flat_rms(samples, robust), "robust": robust,
               "scale_px_per_disk": res.scale, "mm_per_px": mmpp,
               "focal_px": args.focal_px, "h_mm": heights,
               "h_from_depth_step": step}
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="Measure the disk in every clip.")
    p.add_argument("--raw", default=DEFAULT_RAW)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--every", type=int, default=5,
                   help="Sample every Nth frame (default 5). Detection is cheap, "
                        "but neighbouring frames are nearly the same measurement.")
    p.add_argument("--only", help="Comma-separated position folders.")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--end-frame", type=int)
    p.add_argument("--frames", help="Measure exactly these frame indices, "
                                    "comma separated (e.g. 2005,2015). Overrides "
                                    "--every and the start/end range.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--append", action="store_true")
    p.add_argument("--no-refine", action="store_true",
                   help="Skip the sub-pixel rim refinement.")
    p.add_argument("--clahe", action="store_true",
                   help="Local contrast on the lightness channel before "
                        "detecting and before saving. Moves no edge; makes the "
                        "rim and the side wall visible to a person.")
    p.add_argument("--name", help="Write into this folder instead of the "
                                  "position's own, for side-by-side sets.")
    p.add_argument("--note", default="", help="A line shown in the review app, "
                                              "for saying how to tag this set.")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("status", help="Review progress per clip.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("rescore", help="Re-judge existing fits with the annulus "
                                       "test, without reprocessing the video.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--min-hole", type=float,
                   help="Grey levels the centre must exceed the ring by "
                        "(default 15; the two populations are 0 and 70+).")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be rejected and write nothing.")
    p.set_defaults(func=cmd_rescore)

    p = sub.add_parser("thin", help="Keep ~one frame per second, delete the rest.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--fps", type=float, default=1.0,
                   help="Frames to keep per second of footage (default 1).")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would go and delete nothing.")
    p.set_defaults(func=cmd_thin)

    p = sub.add_parser("pair", help="Copy a set twice, for two tagging conventions.")
    p.add_argument("source", help="The folder under output/ to copy.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--first", required=True)
    p.add_argument("--second", required=True)
    p.add_argument("--first-note", default="Tag the TOP FACE only.")
    p.add_argument("--second-note", default="Tag the WHOLE silhouette, wall included.")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_pair)

    p = sub.add_parser("compare", help="What two taggings of the same frames say.")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--include-pending", action="store_true",
                   help="Use frames neither set has accepted yet.")
    p.add_argument("--thickness-mm", type=float, default=2.9)
    p.add_argument("--diameter-mm", type=float, default=43.6)
    p.add_argument("--height-mm", type=float, default=548.0,
                   help="Lens to floor, for turning the slope into millimetres.")
    p.add_argument("--hfov", type=float, default=75.26)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("height", help="Lens-to-floor distance from the field of view.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--preset", help="A named field of view (see height.FOV_PRESETS).")
    p.add_argument("--hfov", type=float, help="Horizontal field of view, degrees.")
    p.add_argument("--vfov", type=float, help="Vertical field of view, degrees.")
    p.add_argument("--through-water", action="store_true",
                   help="The FOV given is the in-air one and the lens looks "
                        "through a flat water surface. Leave off if the FOV "
                        "already describes what the camera sees in water.")
    p.add_argument("--max-rho", type=float, default=None,
                   help="Only average disks this close to the optical centre, "
                        "where the lens does not change their size "
                        "(default: the inner fifth of the frame, rho 0.20).")
    p.add_argument("--kind", default="equivalent",
                   choices=["equivalent", "mean", "radial", "tangential", "line"])
    p.add_argument("--include-rejected", action="store_true")
    p.set_defaults(func=cmd_height)

    p = sub.add_parser("fit", help="The magnification field, and h per clip.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--model", default="physical", choices=["physical", "free"],
                   help="physical: one radial distortion sets both curves. "
                        "free: each curve on its own (default physical).")
    p.add_argument("--include-pending", action="store_true",
                   help="Use un-reviewed frames too. Fine for a first look; a "
                        "single bad rim fit at high rho can bend the curve.")
    p.add_argument("--max-ratio", type=float,
                   help="Drop frames whose ellipse is more elongated than this.")
    p.add_argument("--min-fill", type=float,
                   help="Drop frames whose fit filled less of the blob than this.")
    p.add_argument("--focal-px", type=float, default=3444.0,
                   help="Focal length in pixels, used only to turn mm/px into h "
                        "(default 3444, GoPro linear at 5312 wide).")
    p.add_argument("--plain", action="store_true",
                   help="Plain least squares. Only sensible once every frame "
                        "has been reviewed; before that a few broken rim fits "
                        "set the answer.")
    p.add_argument("--max-rho", type=float,
                   help="Drop frames beyond this rho. Near the frame edge the "
                        "disk starts leaving the picture and the rim fit is "
                        "measuring the crop, not the disk.")
    p.add_argument("--cv", action="store_true",
                   help="Leave-one-clip-out: does the field hold on a clip it "
                        "never saw?")
    p.add_argument("--json", help="Also write the fit to this file.")
    p.set_defaults(func=cmd_fit)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
