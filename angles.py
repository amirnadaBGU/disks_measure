#!/usr/bin/env python3
"""Hover a frame and read the lens angle under the cursor. Press Run.

    python angles.py                 the folder set in SETTINGS
    python angles.py "extracted/0310 pond 1 74"

Opens a browser at http://127.0.0.1:5056. Move the mouse over the image and the
box in the top right shows, for the pixel under the cursor:

    x, y        the pixel, in full-resolution frame coordinates
    R, rho      distance from the optical centre, in px and as a fraction of
                the distance to the corner
    r           R / U, the normalised radius POLY takes as its input
    theta       POLY(r), the ray's angle from the optical axis, in air
    theta_water the same ray outside the flat port, by Snell

Nothing is written. This is a reading tool, for checking the geometry by hand.

The lens block comes from the clip the frames were extracted from, because POLY
and ZMPL are per recording mode: the same camera in a different mode puts the
frame corner at a different radius, and every number above moves with it. The
clip is found by matching the images folder name under RAW, or given explicitly.

Scroll to zoom, drag to pan, arrow keys to change frame, click to pin a reading.
"""
from __future__ import annotations

import json
import math
import re
import sys
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, send_file

sys.path.insert(0, str(Path(__file__).parent))
from diskmeasure import gpmf                                     # noqa: E402

# =============================================================================
#  SETTINGS - change a value here and press Run.
# =============================================================================

IMAGES = "extracted/0310 pond 1 74"    # a folder of frames, or one image
CLIP = None                            # None: find it under RAW by folder name
RAW = "raw_videos"

N_WATER = 1.333                        # water to air, at the flat port
PORT = 5056                            # review.py uses 5055
OPEN_BROWSER = True

# =============================================================================

app = Flask(__name__)
STATE: dict = {}


EXTS = (".jpg", ".jpeg", ".png")


def find_images(root):
    """Every frame under the folder, one level of nesting allowed.

    The contact sheet extract_frames.py leaves alongside the frames is a grid of
    thumbnails, not a frame, so it is dropped before deciding whether the folder
    holds frames at all - otherwise a folder containing only the sheet and a
    subfolder looks full and the subfolder is never read.
    """
    p = Path(root)
    if p.is_file():
        return [p]

    def frames_in(d):
        return [f for f in sorted(d.iterdir())
                if f.suffix.lower() in EXTS and "contact_sheet" not in f.name]

    out = frames_in(p)
    if not out:
        for sub in sorted(d for d in p.iterdir() if d.is_dir()):
            out += frames_in(sub)
    return out


def find_clip(images_root, raw=RAW):
    """The clip these frames came from, by folder name under the raw tree."""
    stem = Path(images_root).name
    folder = Path(raw) / stem
    if folder.is_dir():
        for c in sorted(folder.iterdir()):
            if c.suffix.lower() in (".mp4", ".mov"):
                return c
    # fall back to matching the GXnnnnnn number in the image path
    m = re.search(r"GX\d{6}", str(images_root))
    if m:
        return next(Path(raw).rglob(f"{m.group(0)}*.MP4"), None)
    return None


def lens_block(clip: Path):
    """The constants the page needs, from one clip's GPMF box."""
    g = gpmf.settings(clip)
    if not g.get("POLY"):
        raise SystemExit(f"no lens block in {clip.name} - was the clip re-encoded?")
    w, h = (int(x) for x in g["VRES"])
    poly = [float(c) for c in g["POLY"]]
    zmpl = float(g["ZMPL"])
    cx0, cy0 = (w - 1) / 2, (h - 1) / 2
    r_max = math.hypot(cx0, cy0)
    unit = r_max / zmpl
    return {"clip": clip.name, "w": w, "h": h, "cx0": cx0, "cy0": cy0,
            "r_max": r_max, "zmpl": zmpl, "zfov": float(g["ZFOV"]),
            "poly": poly, "unit": unit, "n": N_WATER,
            "f_air": unit / poly[1], "f": N_WATER * unit / poly[1],
            "aspect": float(g["ARUW"]), "dzst": g.get("DZST"),
            "eisa": g.get("EISA"), "vfov_label": g.get("VFOV")}


@app.route("/")
def index():
    return PAGE


@app.route("/api/setup")
def setup():
    return jsonify({"lens": STATE["lens"],
                    "frames": [f.name for f in STATE["images"]],
                    "images_root": str(STATE["root"])})


@app.route("/api/frame/<int:i>")
def frame(i):
    if not 0 <= i < len(STATE["images"]):
        abort(404)
    return send_file(STATE["images"][i], mimetype="image/jpeg")


PAGE = r"""<!doctype html>
<meta charset="utf-8"><title>lens angles</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; background:#14171a; color:#dfe4e8;
         font:13px/1.45 ui-sans-serif,system-ui,Segoe UI,sans-serif; }
  #bar { position:fixed; top:0; left:0; right:0; height:38px; z-index:5;
         background:#1c2126; border-bottom:1px solid #2a3238; display:flex;
         align-items:center; gap:14px; padding:0 12px; }
  #bar b { color:#9fb4c4; font-weight:600; }
  #bar .sep { color:#3c464e; }
  button { background:#252c33; color:#dfe4e8; border:1px solid #38424a;
           border-radius:4px; padding:3px 9px; font:inherit; cursor:pointer; }
  button:hover { background:#2e363e; }
  #wrap { position:absolute; inset:38px 0 0 0; overflow:auto; cursor:crosshair; }
  #img { display:block; image-rendering:auto; }
  #read { position:fixed; top:50px; right:12px; z-index:6; width:290px;
          background:#0e1114ee; border:1px solid #313b43; border-radius:6px;
          padding:10px 12px; font:12px/1.6 ui-monospace,Consolas,monospace;
          backdrop-filter:blur(3px); }
  #read h4 { margin:0 0 6px; font:600 11px/1 ui-sans-serif,sans-serif;
             letter-spacing:.08em; text-transform:uppercase; color:#7f96a6; }
  #read table { width:100%; border-collapse:collapse; }
  #read td { padding:1px 0; }
  #read td.k { color:#8fa3b2; padding-right:8px; }
  #read td.v { text-align:right; font-variant-numeric:tabular-nums; }
  .big td.v { color:#ffd479; font-size:13px; }
  #pins { position:fixed; bottom:12px; right:12px; z-index:6; width:290px;
          max-height:44vh; overflow:auto; background:#0e1114ee;
          border:1px solid #313b43; border-radius:6px; padding:8px 10px;
          font:11px/1.5 ui-monospace,Consolas,monospace; display:none; }
  #pins h4 { margin:0 0 5px; font:600 11px/1 ui-sans-serif,sans-serif;
             letter-spacing:.08em; text-transform:uppercase; color:#7f96a6; }
  #pins div { color:#c8d3db; white-space:pre; }
  #meta { position:fixed; bottom:12px; left:12px; z-index:6;
          font:11px/1.5 ui-monospace,Consolas,monospace; color:#71838f; }
  .dot { position:absolute; width:9px; height:9px; margin:-5px 0 0 -5px;
         border:1.5px solid #ffd479; border-radius:50%; pointer-events:none; }
</style>
<div id="bar">
  <button id="prev">&larr;</button><button id="next">&rarr;</button>
  <span id="which"></span><span class="sep">|</span>
  <button id="zout">&minus;</button><button id="zin">+</button>
  <button id="zfit">fit</button><button id="z1">1:1</button>
  <span id="zl"></span><span class="sep">|</span>
  <button id="clear">clear pins</button>
  <span class="sep">|</span><span id="mode"></span>
</div>
<div id="wrap"><img id="img" draggable="false"></div>
<div id="read"><h4>under the cursor</h4><table id="tbl"></table></div>
<div id="pins"><h4>pinned</h4><div id="pinlist"></div></div>
<div id="meta"></div>
<script>
let L=null, frames=[], idx=0, zoom=1, pins=[];
const wrap=document.getElementById('wrap'), img=document.getElementById('img');

const poly = r => L.poly.reduce((s,c,i)=> s + c*Math.pow(r,i), 0);

function at(x,y){
  const dx=x-L.cx0, dy=y-L.cy0;
  const R=Math.hypot(dx,dy);
  const r=R/L.unit;
  const ta=poly(r);
  const s=Math.sin(ta)/L.n;
  const tw=Math.abs(s)<=1 ? Math.asin(s) : NaN;
  return {x,y,dx,dy,R,rho:R/L.r_max,r,ta,tw,
          az:Math.atan2(dy,dx)*180/Math.PI};
}

const f4=v=>Number.isFinite(v)?v.toFixed(4):'--';
const f6=v=>Number.isFinite(v)?v.toFixed(6):'--';

function show(p){
  const rows=[
    ['x, y', p.x.toFixed(1)+', '+p.y.toFixed(1), 0],
    ['R px', p.R.toFixed(2), 0],
    ['rho = R/R_max', f4(p.rho), 0],
    ['azimuth deg', p.az.toFixed(2), 0],
    ['&nbsp;','',0],
    ['r = R/U', f6(p.r), 1],
    ['theta rad', f6(p.ta), 1],
    ['theta deg', f4(p.ta*180/Math.PI), 0],
    ['&nbsp;','',0],
    ['theta_water rad', f6(p.tw), 1],
    ['theta_water deg', f4(p.tw*180/Math.PI), 0],
  ];
  document.getElementById('tbl').innerHTML = rows.map(([k,v,big])=>
    `<tr class="${big?'big':''}"><td class="k">${k}</td><td class="v">${v}</td></tr>`
  ).join('');
}

function setZoom(z, cx, cy){
  const old=zoom; zoom=Math.min(8, Math.max(0.05, z));
  img.style.width=(L.w*zoom)+'px';
  if(cx!==undefined){
    wrap.scrollLeft = (wrap.scrollLeft+cx)*zoom/old - cx;
    wrap.scrollTop  = (wrap.scrollTop +cy)*zoom/old - cy;
  }
  document.getElementById('zl').textContent = (zoom*100).toFixed(0)+'%';
  redraw();
}
const fit = () => setZoom(wrap.clientWidth/L.w);

function coords(e){
  const b=img.getBoundingClientRect();
  return [(e.clientX-b.left)/zoom, (e.clientY-b.top)/zoom];
}

function load(i){
  idx=(i+frames.length)%frames.length;
  img.src='/api/frame/'+idx;
  document.getElementById('which').textContent =
    (idx+1)+' / '+frames.length+'   '+frames[idx];
}

function redraw(){
  document.querySelectorAll('.dot').forEach(d=>d.remove());
  pins.filter(p=>p.i===idx).forEach(p=>{
    const d=document.createElement('div'); d.className='dot';
    d.style.left=(p.x*zoom)+'px'; d.style.top=(p.y*zoom)+'px';
    wrap.appendChild(d);
  });
}

wrap.addEventListener('mousemove', e=>{
  if(!L) return;
  const [x,y]=coords(e);
  if(x<0||y<0||x>L.w||y>L.h) return;
  show(at(x,y));
});
wrap.addEventListener('click', e=>{
  const [x,y]=coords(e);
  if(x<0||y<0||x>L.w||y>L.h) return;
  const p=at(x,y); p.i=idx; pins.push(p);
  const el=document.getElementById('pins'); el.style.display='block';
  document.getElementById('pinlist').innerHTML = pins.map(q=>
    `${frames[q.i].slice(-14)}  (${q.x.toFixed(0)},${q.y.toFixed(0)})  `+
    `rho ${q.rho.toFixed(4)}  r ${q.r.toFixed(6)}  `+
    `th ${q.ta.toFixed(6)}  thw ${q.tw.toFixed(6)}`).join('\n');
  redraw();
});
wrap.addEventListener('wheel', e=>{
  if(!L) return; e.preventDefault();
  const b=wrap.getBoundingClientRect();
  setZoom(zoom*(e.deltaY<0?1.15:1/1.15), e.clientX-b.left, e.clientY-b.top);
}, {passive:false});
let drag=null;
wrap.addEventListener('mousedown', e=>{ drag=[e.clientX,e.clientY,wrap.scrollLeft,wrap.scrollTop]; });
window.addEventListener('mouseup', ()=>{ drag=null; });
window.addEventListener('mousemove', e=>{
  if(!drag||!e.buttons) return;
  wrap.scrollLeft=drag[2]-(e.clientX-drag[0]);
  wrap.scrollTop =drag[3]-(e.clientY-drag[1]);
});
document.getElementById('prev').onclick=()=>load(idx-1);
document.getElementById('next').onclick=()=>load(idx+1);
document.getElementById('zin').onclick=()=>setZoom(zoom*1.3);
document.getElementById('zout').onclick=()=>setZoom(zoom/1.3);
document.getElementById('zfit').onclick=fit;
document.getElementById('z1').onclick=()=>setZoom(1);
document.getElementById('clear').onclick=()=>{
  pins=[]; document.getElementById('pins').style.display='none'; redraw(); };
window.addEventListener('keydown', e=>{
  if(e.key==='ArrowLeft') load(idx-1);
  if(e.key==='ArrowRight') load(idx+1);
});
img.addEventListener('load', redraw);

fetch('/api/setup').then(r=>r.json()).then(d=>{
  L=d.lens; frames=d.frames;
  document.getElementById('mode').innerHTML =
    `<b>${L.clip}</b> &nbsp; ${L.w}&times;${L.h} &nbsp; `+
    `ZFOV ${L.zfov.toFixed(4)}&deg; &nbsp; ZMPL ${L.zmpl.toFixed(6)}`;
  document.getElementById('meta').innerHTML =
    `c0 = (${L.cx0}, ${L.cy0}) &nbsp; R_max = ${L.r_max.toFixed(2)} px &nbsp; `+
    `U = R_max/ZMPL = ${L.unit.toFixed(2)} px per unit r<br>`+
    `POLY a1..a4 = ${L.poly.slice(1,5).map(c=>c.toFixed(6)).join(', ')}<br>`+
    `f_air = U/a1 = ${L.f_air.toFixed(2)} &nbsp; f = n&middot;f_air = `+
    `${L.f.toFixed(2)} px/rad &nbsp; (n = ${L.n})`;
  load(0); fit();
});
</script>
"""


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = argv[0] if argv else IMAGES
    images = find_images(root)
    if not images:
        raise SystemExit(f"no images under {root}")
    clip = Path(CLIP) if CLIP else find_clip(root)
    if clip is None or not clip.is_file():
        raise SystemExit(f"cannot find the clip for {root} - set CLIP explicitly")

    STATE["root"] = root
    STATE["images"] = images
    STATE["lens"] = lens_block(clip)
    L = STATE["lens"]

    print(f"{len(images)} image(s) from {root}")
    print(f"lens block from {clip.name}")
    print(f"   {L['w']}x{L['h']}   ZFOV {L['zfov']:.4f}   ZMPL {L['zmpl']:.6f}")
    print(f"   c0 ({L['cx0']}, {L['cy0']})   R_max {L['r_max']:.2f}   "
          f"U {L['unit']:.2f} px per unit r")
    print(f"   f_air {L['f_air']:.2f}   f {L['f']:.2f} px/rad")
    print(f"\n   http://127.0.0.1:{PORT}\n")
    if OPEN_BROWSER:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
