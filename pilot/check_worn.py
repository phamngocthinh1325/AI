"""Inspect every decoded frame of Linh's red-star try-on fixture offline.

python -B -m pilot.check_worn review.mp4 --cuts 0 3.44 7.44 11.52 15.12 --output wear.json

Uses the pilot's SciPy and PyAV. The checks are red-shirt-specific image
heuristics. They cannot certify fit, identity, realistic motion or lip sync.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from pilot.starcheck import detect, read_frames


# Coordinates in units of sqrt(gold area). An unchanged flat shirt and its
# neutral backdrop have a characteristic outline relative to the star.
V, U = np.mgrid[-3.2:2.3:110j, -3.1:3.1:124j]


def describe(rgb):
    star = detect(rgb)
    if not star:
        return None
    h, w = rgb.shape[:2]
    x, y = star["x"]*w, star["y"]*h
    radius = math.sqrt(star["area"]*w*h)
    row = np.rint(y + V*radius).astype(int)
    col = np.rint(x + U*radius).astype(int)
    valid = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    texture = rgb[row.clip(0,h-1), col.clip(0,w-1)]
    r,g,b = texture.astype("i2").transpose(2,0,1)
    red = (r>60) & (r-g>42) & (r>1.6*g) & (r>1.35*b) & valid
    if not red.any():
        return None
    # Measure garment centre below the sleeves, excluding known text rows.
    torso = (V[:,0]>.33) & (V[:,0]<.75) & red.any(axis=1) & (row[:,0]<.795*h)
    width = None
    offset = None
    if torso.sum() >= 3:
        left = np.median(U[0, red[torso].argmax(axis=1)])
        right = np.median(U[0, -1-red[torso,::-1].argmax(axis=1)])
        # Border clipping during a detail shot does not indicate a narrower waist.
        if left < -.55 and right > .55 and x+left*radius>4 and x+right*radius<w-4:
            width = float(right-left)
            offset = abs(float(left+right))/(2*width)
    star_width = (np.ptp(np.flatnonzero(star["mask"].any(axis=0)))+1)/44.
    # Central cloth and upper sleeve patches. Old cream fabric can remain
    # visible despite a red print at the centre. Hands may also occlude a patch.
    span = width or 3.35
    inside = (abs(U)<.40*span) & (V>-.41*span) & (V<.31*span)
    sleeves = (abs(U)>.50*span) & (abs(U)<.63*span) & (V>-.39*span) & (V<-.21*span)
    cream = (r>145) & (g>123) & (b>109) & (abs(r-b)<55) & (abs(g-b)<25)
    zone = (inside | sleeves) & valid & (row<.79*h)
    sleeve_zone = sleeves & zone
    neutral = valid & (np.ptp(texture,axis=2)<9) & (g>144)
    star.update(outline=red, valid=valid, neutral=neutral,
                cream=float(cream[zone].mean()) if zone.any() else None,
                sleeve_cream=float(cream[sleeve_zone].mean()) if sleeve_zone.sum()>=40 else None,
                shirt=np.median(texture[red],axis=0), offset=offset,
                width_ratio=float(star_width/width) if width else None)
    return star


def iou(a,b):
    return float(np.count_nonzero(a & b) / max(1,np.count_nonzero(a | b)))


def compare(frame, ref, previous=None):
    s = describe(frame)
    if not s:
        return dict(flags=["missing_or_occluded"])
    flags = []
    def check(key, bad):
        if bad:
            flags.append(key)
    mask = s["valid"] & ref["valid"] & ((abs(U)>1.12) | (V<-1.13))
    outside = mask & ~ref["outline"]
    backdrop = float(s["neutral"][outside].mean()) if outside.any() else None
    outline_match = iou(s["outline"]&mask, ref["outline"]&mask)
    check("flat_packshot", outline_match>.92 or
          (backdrop is not None and backdrop>.67 and outline_match>.72))
    check("possible_cream_or_occlusion", (s["cream"] or 0.)>.08 or (s["sleeve_cream"] or 0.)>.6)
    check("off_center", s["offset"] is not None and s["offset"]>.085)
    check("print_proportion", s["width_ratio"] is not None
          and abs(s["width_ratio"]/ref["width_ratio"]-1.)>.18)
    shape = iou(s["mask"],ref["mask"])
    red = float(abs(s["shirt"]-ref["shirt"]).max())
    gold = float(abs(s["color"]-ref["color"]).max())
    check("shape", s["tips"]!=5 or shape<.76 or s["red_ring"]<.76)
    check("color", max(red,gold)>52)
    data = dict(x=float(s["x"]), y=float(s["y"]), area=s["area"], tips=s["tips"],
                iou=shape, offset=s["offset"], print_width_over_torso=s["width_ratio"],
                cream_fraction=s["cream"], sleeve_cream=s["sleeve_cream"], red_delta=red, gold_delta=gold,
                outline_iou=outline_match, red_rgb=s["shirt"].tolist(),
                gold_rgb=s["color"].tolist(), flags=flags)
    if previous and "x" in previous:
        jump = math.hypot(s["x"]-previous["x"], s["y"]-previous["y"])
        size = abs(math.sqrt(s["area"]/previous["area"])-1.)
        flicker = max(abs(s["shirt"]-previous["red_rgb"]).max(),
                      abs(s["color"]-previous["gold_rgb"]).max())
        data.update(center_step=jump, scale_step=size, color_step=float(flicker))
        check("jump", jump>.025 or size>.055)
        check("flicker", flicker>20)
    return data


def scan(source, frames, cuts=(), fps=30, details=False):
    ref = describe(source)
    if not ref or ref["tips"]!=5 or not ref["width_ratio"]:
        raise ValueError("Ảnh chuẩn cần thấy rõ áo đỏ, hai bên thân và sao vàng năm cánh.")
    if not math.isfinite(fps) or fps<=0:
        raise ValueError("Tốc độ khung hình không hợp lệ.")
    if not all(math.isfinite(c) and c>=0 for c in cuts) or any(b<=a for a,b in zip(cuts,cuts[1:])):
        raise ValueError("Mốc cắt không hợp lệ.")
    # A cut at time c belongs to the first frame with i/fps >= c.
    changes = {math.ceil(c*fps - 1e-9) for c in cuts}
    rows = []
    for i, frame in enumerate(frames):
        prev = rows[-1] if rows and i not in changes else None
        row = compare(frame,ref,prev)
        if prev and "center_step" in prev and "center_step" in row:
            # Second difference of the logo centre, in screen-width units.
            # Skip edits and frames missing a detection. This measures jitter
            # plus any purposeful changes of velocity, not realism.
            a,b,c = rows[-2],prev,row
            dx = c["x"]-2*b["x"]+a["x"]
            dy = c["y"]-2*b["y"]+a["y"]
            row["center_acceleration"] = math.hypot(dx,dy*frame.shape[0]/frame.shape[1])
        rows.append(row)
    if not rows or max(changes,default=0)>len(rows):
        raise ValueError("Thiếu khung hình hoặc mốc cắt nằm ngoài video.")
    flags = Counter(k for r in rows for k in r["flags"])
    summary = dict(frames=len(rows), detected=sum("x" in r for r in rows),
                   five_tips=sum(r.get("tips")==5 for r in rows),
                   torso_measured=sum(r.get("offset") is not None for r in rows),
                   source_width_ratio=ref["width_ratio"], source_red=ref["shirt"].tolist(),
                   source_gold=ref["color"].tolist(), flags=dict(flags),
                   flagged_frames_0based={i:r["flags"] for i,r in enumerate(rows) if r["flags"]})
    summary["passed"] = not flags and summary["torso_measured"]>0
    summary["scenes"] = []
    boundaries = sorted(changes | {0,len(rows)})
    for i,j in zip(boundaries, boundaries[1:]):
        section = rows[i:j]
        summary["scenes"].append(dict(
            first_frame=i,frames=j-i,detected=sum("x" in r for r in section),
            torso_measured=sum(r.get("offset") is not None for r in section),
            flags=dict(Counter(k for r in section for k in r["flags"]))))
    for key in ("center_acceleration","iou","area","x","y","offset","print_width_over_torso","red_delta",
                "gold_delta","cream_fraction","sleeve_cream","center_step","scale_step","color_step","outline_iou"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            summary[key] = [round(min(values),5), round(max(values),5)]
    if details:
        summary["rows"] = rows
    return summary


def digest(path):
    with path.open("rb") as f:
        h=sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def audit(video, source, cuts=(), details=False):
    from quality import probe
    v,a = probe(video.resolve(strict=True))
    fps = Fraction(v["avg_frame_rate"])
    report = scan(next(read_frames(source)),read_frames(video),cuts,float(fps),details)
    start_ms = 1000*(float(v["start_time"])-float(a["start_time"]))
    duration_ms = 1000*(float(v["duration"])-float(a["duration"]))
    format_ok = ((v["width"],v["height"],fps,v["codec_name"],v["pix_fmt"],
                  a["codec_name"],int(a["sample_rate"]))==(1080,1920,30,"h264","yuv420p","aac",48000)
                 and max(abs(start_ms),abs(duration_ms))<=50.
                 and int(v["nb_frames"])==report["frames"])
    report.update(video_sha256=digest(video),source_sha256=digest(source),cuts=list(cuts),
                  inspection_width=432,output_ok=format_ok,passed=report["passed"] and format_ok,
                  av_start_ms=round(start_ms,3),av_duration_ms=round(duration_ms,3))
    return report


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("--source",type=Path,default=Path("output/pilot/shirt/source.png"))
    parser.add_argument("--cuts",nargs="*",type=float,default=[])
    parser.add_argument("--output",type=Path)
    parser.add_argument("--details",action="store_true")
    args=parser.parse_args()
    report=audit(args.video,args.source,args.cuts,args.details)
    if args.output:
        with args.output.open("x",encoding="utf8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k not in ("rows","flagged_frames_0based")},
                     indent=2,allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)
