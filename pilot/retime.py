"""CPU cadence analysis. All frame indices are local and zero based."""
from fractions import Fraction
import json
import re
import subprocess

import numpy as np


def inspect(path, count, size, expected_fps=None, *, silent=True):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_frames",
        "-show_entries", "stream=codec_type,width,height,avg_frame_rate,time_base:"
        "frame=media_type,pts", "-of", "json", str(path)], timeout=60)
    data = json.loads(raw)
    tracks = [s for s in data["streams"] if s["codec_type"] == "video"]
    if len(tracks) != 1 or (silent and len(data["streams"]) != 1):
        raise ValueError("Cần đúng một luồng hình, bản Wan phải không kèm tiếng.")
    video = tracks[0]
    try:
        rate = Fraction(video["avg_frame_rate"])
        unit = Fraction(video["time_base"])
        pts = [int(f["pts"]) for f in data["frames"] if f["media_type"] == "video"]
    except (KeyError, ZeroDivisionError, ValueError) as exc:
        raise ValueError("Thiếu hoặc sai PTS.") from exc
    if len(pts) != count or (video["width"], video["height"]) != tuple(size):
        raise ValueError("Số khung hoặc kích thước video không khớp.")
    if rate <= 0 or unit <= 0 or expected_fps is not None and rate != expected_fps:
        raise ValueError("FPS không khớp cấu hình.")
    if any(b <= a for a,b in zip(pts,pts[1:])) or any(
            abs(p*unit - i/rate) > min(unit/2, Fraction(1,1000)) for i,p in enumerate(pts)):
        raise ValueError("PTS không đều hoặc thời điểm đầu khác 0.")
    return dict(fps=float(rate), first_pts=pts[0], last_pts=pts[-1], time_base=str(unit),
                frames=count, size=list(size))


def supported():
    data = subprocess.check_output(["ffmpeg","-hide_banner","-filters"], timeout=12)
    return b" minterpolate " in data


def activity(path, count):
    raw = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(path),
                                   "-frames:v",str(count),"-vf","scale=90:160:flags=area",
                                   "-pix_fmt","gray","-f","rawvideo","-"], timeout=35)
    x = np.frombuffer(raw,np.uint8).reshape(count,-1).astype(np.int16)
    return round(float(np.percentile(np.abs(np.diff(x,axis=0)).mean(1),90)),4)


def choose(mode, count, original, target, motion, available):
    if mode not in ("auto","legacy","mci"):
        raise ValueError("Chế độ đổi nhịp không hợp lệ.")
    if mode == "legacy":
        if count != original and not available:
            raise RuntimeError("Bản cũ cần FFmpeg minterpolate cho cảnh cắt ngắn.")
        return ("legacy_mci" if count != original else "fps"), "legacy"
    if mode == "mci" and not available:
        raise RuntimeError("FFmpeg thiếu minterpolate. Chọn auto để dùng fps.")
    if count >= target:
        return "fps", "enough_frames"
    if not available:
        return "fps", "missing_minterpolate"
    if mode == "auto" and motion < .65 and count == original:
        return "fps", "low_motion"
    return "mci", "motion_deficit" if mode == "auto" else "explicit"


def plan(clips, cuts, mode):
    available = supported()
    rows = []
    for i,(path,count,size,_,original) in enumerate(clips):
        source = inspect(path, original, size)
        target = cuts[i+1]-cuts[i]
        motion = activity(path,count)
        method,reason = choose(mode,count,original,target,motion,available)
        rows.append(dict(scene=i+1, source=source, used=count, target=target,
                         motion_p90=motion, method=method, reason=reason))
    return rows


def filter_chain(method, count, target, fps):
    base = f"settb=AVTB,setpts=N*{target}/({count}*{fps}*TB)"
    mci = f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:mb_size=8:vsbmc=1"
    if method == "legacy_mci":
        rate = f"tpad=stop=3:stop_mode=clone,{base},{mci}"
    elif method == "fps":
        rate = f"{base},fps={fps}:round=near"
    elif method == "mci":
        # Anchor both useful endpoints. tpad assumes input FPS for clone PTS,
        # so reapply the rational step to the two lookahead frames too.
        pts = f"setpts=N*{target-1}"
        rate = (f"settb=1/{fps*(count-1)},{pts},tpad=stop=2:stop_mode=clone,"
                f"{pts},{mci}")
    else:
        raise ValueError("Unknown retiming method")
    return (f"trim=end_frame={count},{rate},tpad=stop=2:stop_mode=clone,"
            f"trim=end_frame={target},settb=1/{fps}")


def check_filters(stderr, cuts, fps):
    # showinfo sits before scale/crop and before the four streams are joined.
    samples = [[] for _ in cuts[1:]]
    for sid,n,pts in re.findall(rb"showinfo@shot(\d+)[^\n]*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)", stderr):
        samples[int(sid)].append((int(n),int(pts)))
    for i,frames in enumerate(samples):
        if frames != [(j,j) for j in range(cuts[i+1]-cuts[i])]:
            raise ValueError(f"Cảnh {i+1} thiếu khung hoặc lệch PTS tại {fps} fps.")


def timeout(clips, rows):
    work = sum(r["target"]*dims[0]*dims[1] for (_,_,dims,_,_),r in zip(clips,rows)
               if r["method"].endswith("mci"))
    return min(900, 240+int(work/1e6))


def metrics(path, cuts):
    raw = subprocess.check_output(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(path),
                                   "-vf","scale=180:320","-pix_fmt","rgb24","-f","rawvideo","-"],
                                  timeout=100)
    images = np.frombuffer(raw,np.uint8).reshape(-1,320,180,3)
    if len(images) != cuts[-1]:
        raise ValueError("Sai số khung bản đo.")
    roi = images[:,32:236,18:162].astype(np.int32)
    y = (54*roi[...,0]+183*roi[...,1]+19*roi[...,2]+128)//256
    results = []
    for a,b in zip(cuts,cuts[1:]):
        frames = y[a:b]
        diff = np.abs(np.diff(frames,axis=0)).mean((1,2))
        # A sharpness jump is a flag for inspection, not a quality score.
        edges = np.abs(np.diff(frames,axis=2)).mean((1,2))
        edge_delta = np.diff(edges)
        idx = int(np.argmax(abs(edge_delta)))
        results.append(dict(pairs=len(diff), below_040=int((diff < .40).sum()),
                            median_delta=round(float(np.median(diff)),3),
                            edge_change=round(float(edge_delta[idx]),3),
                            edge_change_frame=a+idx+1))
    return results
