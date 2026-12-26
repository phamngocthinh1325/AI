"""Rank uncaptioned, cached Wan shots. Never approve a take or write a selection.

python -m pilot.candidates output/pilot/shirt candidates.json --star --retime auto
Use --star only with the red shirt. Optional motion profiles need matching
<key>.motion.json files from the same AVI in --measurements. Scores are
editorial heuristics, not measurements of identity, gaze or physical contact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from PIL import Image

from checkpoints import checksum, read
from pilot.review import validate_audio
from pilot import retime
from pilot.draft import boundaries

VERSION = "pilot-cpu-1"
KEY = re.compile("[0-9a-f]{64}")
WEIGHTS = dict(sharpness_stability=22, appearance=22, timing=20, settle=10,
               star=18, reference=30)
CHECKS = {
    "glance": "Đối chiếu mắt nhìn áo rồi trở lại ống kính, cằm theo sau.",
    "shift": "Kiểm tra hai chân đặt yên và thân xoay nhẹ khi chuyển trọng tâm.",
    "step": "Kiểm tra tay đối chân, trượt đế, mép tóc và giày khi bước rồi dừng.",
    "fabric": "Kiểm tra nếp vải bên sườn dưới ánh sáng cố định.",
    "question": "Kiểm tra lông mày, nhịp mỉm cười, thả lỏng và chờ phản hồi.",
}


def decode(path, count, fps, size, used):
    """Verify full source timestamps, measure only the selected prefix."""
    retime.inspect(path, count, size, fps)
    # Bound raw data per take. Preserve aspect ratio for the print detector.
    width = round(size[0] * 384 / size[1])
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "1",
        "-protocol_whitelist", "file", "-f", "avi", "-i", str(path), "-an",
        "-vf", f"scale={width}:384:flags=area", "-frames:v", str(count + 1),
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        timeout=60)
    return np.frombuffer(raw, "u1").reshape(count, 384, width, 3)[:used]


def _intervals(mask, scene, reason):
    # All intervals are half open on the final speech timeline.
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    step = (scene["end"] - scene["start"]) / len(mask)
    return [dict(start=round(scene["start"] + i*step, 4),
                 end=round(scene["start"] + j*step, 4), reason=reason)
            for i, j in edges.reshape(-1, 2)]


def _shirt(rgb, star):
    """Red width through the print. Do not infer garment edges outside frame."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    red = (r > 60) & (r > g*1.65) & (r-g > 38) & (r > b*1.35)
    y = round(star["y"] * len(red))
    xs = np.where(red[y-3:y+4].sum(0) >= 4)[0]
    center = star["x"] * rgb.shape[1]
    runs = np.split(xs, np.flatnonzero(np.diff(xs) > 3)+1)
    left = [run[0] for run in runs if len(run) > 3 and run[-1] < center]
    right = [run[-1] for run in runs if len(run) > 3 and run[0] > center]
    if not left or not right or left[-1] < 2 or right[0] >= rgb.shape[1]-2:
        return None
    width = int(right[0]-left[-1]+1)
    return [float((center-left[-1])/width),
            float(np.sqrt(star["area"]*red.size)/width)]


def _iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def _cuffs(frame, mark):
    """Find two visible blue trouser hems below the print. Never infer feet."""
    from scipy.ndimage import label, find_objects
    h, w = frame.shape[:2]
    r,g,b = frame.astype(np.float32).transpose(2,0,1)
    blue = (b > 1.23*r) & (b > 1.04*g) & (b-r > 21) & (g > r)
    blue[:round(mark["y"]*h)] = False
    components, n = label(blue)
    if not n:
        return None
    strongest = 1 + int(np.argmax(np.bincount(components.ravel())[1:]))
    (top, sides), = find_objects((components == strongest).astype(np.uint8), max_label=1)
    length = top.stop - top.start
    if (length < .27*h or top.stop >= h-1 or not sides.start < mark["x"]*w < sides.stop):
        return None
    legs, n = label((components == strongest)[top.stop-round(length*.30):top.stop])
    if n < 2:
        return None
    points = []
    for idx, (rows, cols) in enumerate(find_objects(legs), 1):
        if rows.start or rows.stop < length*.12:
            continue
        y,x = np.nonzero(legs == idx)
        hem = x[y >= rows.stop-4]
        if len(hem) >= 6:
            points.append((float(np.median(hem)), float(rows.stop)))
    if len(points) != 2:
        return None
    return np.subtract(*sorted(points))


def _cloth(frame, mark):
    """Compare red fabric around the print in translation/scale-aligned space."""
    from scipy.ndimage import map_coordinates
    h,w = frame.shape[:2]
    side = np.sqrt(mark["area"]*h*w)
    if side < 24:
        return None
    grid = np.mgrid[-.6:1.6:52j,-1.45:1.45:68j]
    coords = grid*side + np.array([mark["y"]*h,mark["x"]*w])[:,None,None]
    channels = [map_coordinates(ch,coords,order=1,output=np.float32) for ch in frame.transpose(2,0,1)]
    r,g,b = channels
    red = (r>60) & (r>1.65*g) & (r>1.35*b) & (r-g>38)
    # Avoid high-contrast borders and exclude the print itself.
    from scipy.ndimage import binary_erosion
    keep = binary_erosion(red,iterations=2)
    return (54*r+183*g+19*b)/256, keep


def _garment(frames, marks, scene):
    """These are image diagnostics only. No skeleton, depth or contact label."""
    warnings = []
    if scene["action"] in ("step","shift"):
        tracks = [_cuffs(f,s) if s else None for f,s in zip(frames,marks)]
        visible = np.array([x is not None for x in tracks])
        info = dict(cuff_coverage=round(float(visible.mean()),4))
        if visible.mean() >= .8:
            vectors = np.array([x for x in tracks if x is not None])
            span = np.diff(np.percentile(vectors,[5,95],axis=0),axis=0)[0]
            distance = float(np.linalg.norm(span)*320/frames[0].shape[0])
            info["relative_cuff_range_px_320"] = round(distance,2)
            if scene["action"] == "step" and distance < 4:
                warnings += _intervals(np.ones(len(frames),bool),scene,
                    "Hai gấu quần ít đổi vị trí tương đối. Kiểm tra có bước chân hay chỉ đứng.")
        else:
            warnings += _intervals(~visible,scene,"Không tách rõ hai gấu quần. Cần xem chuyển động chân.")
        return info,warnings
    if scene["action"] == "fabric":
        tracks = [_cloth(f,s) if s else None for f,s in zip(frames,marks)]
        base = tracks[0]
        deltas = []
        for cloth in tracks:
            if base is None or cloth is None:
                continue
            overlap = cloth[1] & base[1]
            if overlap.mean() < .20:
                continue
            change = (cloth[0]-base[0])[overlap]
            deltas.append(np.percentile(np.abs(change-np.median(change)),90))
        info = dict(fabric_coverage=round(len(deltas)/len(tracks),4))
        if len(deltas) >= .8*len(tracks):
            value = float(np.percentile(deltas,90))
            info["fabric_luma_p90"] = round(value,3)
            if value < 4:
                warnings += _intervals(np.ones(len(frames),bool),scene,
                    "Vùng vải đỏ đổi rất ít sau khi căn theo ngôi sao. Kiểm tra nếp vải.")
        return info,warnings
    return {},warnings


def _unexpected_drop(seen, scene):
    """Hold a large sustained vertical excursion in a planned standing shot."""
    if scene["action"] not in ("step","shift") or len(seen) < 5:
        return []
    centers = np.array([m["y"] if m and m["tips"] == 5 else np.nan for m in seen])
    if np.isfinite(centers[:5]).sum() < 3:
        return []
    far = abs(centers - np.nanmedian(centers[:5])) > .08
    # Require three consecutive reliable detections, never bridge occlusion.
    runs = np.convolve(far.astype(int),np.ones(3),mode="valid") == 3
    bad = np.convolve(runs.astype(int),np.ones(3),mode="full") > 0
    return _intervals(bad,scene,"Tâm sao lệch dọc hơn 8% chiều cao trong cảnh đứng. Kiểm tra đổi tư thế hoặc máy quay.")


def print_check(frames, approved, original, scene):
    """Register the print by centroid and sqrt(area). Also compare shirt ratios."""
    from pilot.starcheck import detect
    base, source = detect(approved), detect(original)
    if any(s is None or s["tips"] != 5 for s in (base, source)):
        raise ValueError("Cần ảnh gốc và ảnh đầu cảnh áo đỏ sao vàng hợp lệ.")
    ratio = _shirt(original, source)
    seen = [detect(frame) for frame in frames]
    valid = [s for s in seen if s]
    missing = np.array([s is None for s in seen])
    wrong = [bool(s and (s["tips"] != 5 or _iou(base["mask"], s["mask"]) < .7
                         or _iou(source["mask"], s["mask"]) < .65)) for s in seen]
    tint = [bool(s and np.max(abs(s["color"] - base["color"])) > 55) for s in seen]
    flags = (_intervals(missing, scene, "Không thấy hình in hoặc bị che, chưa kết luận sai sản phẩm.")
             + _intervals(wrong, scene, "Đối chiếu cánh sao, góc xoay hoặc vật che.")
             + _intervals(tint, scene, "Màu vàng thay đổi."))
    summary = dict(detected=len(valid), five_tips=sum(s["tips"] == 5 for s in valid),
                   source_shirt_center_and_scale=ratio,
                   approved_shirt_center_and_scale=_shirt(approved, base))
    if valid:
        summary.update(min_source_iou=round(min(_iou(s["mask"], source["mask"]) for s in valid), 4),
                       y_range_px_320=round(float(np.ptp([s["y"] for s in valid]))*320, 2))
    garment, extra = _garment(frames, seen, scene)
    large_shift = _unexpected_drop(seen, scene)
    flags.extend(large_shift)
    summary["unexpected_vertical_motion"] = bool(large_shift)
    summary.update(garment)
    flags.extend(extra)
    good = ~(missing | np.array(wrong) | np.array(tint))
    return summary, flags, float(good.mean())


def _activity(luma, action):
    """Coarse image motion only. Border activity is a confound, not a pose."""
    # Cue-dependent *regions*, not hardcoded subject landmarks.
    h, w = luma.shape[1:]
    if action == "step":
        area = luma[:, h//2:, w//6:-w//6]
    elif action in {"glance", "question"}:
        area = luma[:, :h//2, w//5:-w//5]
    else:
        area = luma[:, h//6:-h//6, w//10:-w//10]
    edge = np.concatenate([luma[:, :, :w//12], luma[:, :, -w//12:]], axis=2)
    def delta(region):
        return np.abs(np.diff(region, axis=0)).mean((1, 2))
    center, border = delta(area), delta(edge)
    return np.maximum(center - border, 0), border


def image_metrics(frames, scene, approved):
    # Sparse pixels bound scratch space. Sharpness compares a shot with itself.
    rgb = frames[:, ::2, ::2].astype(np.float32)
    y = rgb @ np.array([.2126, .7152, .0722], dtype="f")
    edge = []
    for image in frames:
        plane = image @ np.array([.2126, .7152, .0722], dtype="f")
        laplace = (4*plane[1:-1, 1:-1]-plane[:-2, 1:-1]-plane[2:, 1:-1]
                   -plane[1:-1, :-2]-plane[1:-1, 2:])
        edge.append(float(laplace.std()))
    edge = np.array(edge)
    ratio = edge / max(1., float(np.median(edge[:4])))
    jump = np.r_[False, np.abs(np.diff(np.log(np.maximum(edge, 1)))) > .32]
    flags = (_intervals(ratio < .66, scene, "Giảm nét toàn cảnh.")
             + _intervals(jump, scene, "Độ nét thay đổi đột ngột."))
    center, border = _activity(y, scene["action"])
    duration = scene["end"] - scene["start"]
    # Smooth only the broad activity envelope (about 0.2 s), not the clip.
    window = max(1, round(.2 * len(y) / duration))
    activity = np.convolve(center, np.ones(window)/window, mode="same")
    peak = scene["start"] + (np.argmax(activity)+1) * duration/len(y)
    strong = float(activity.max()) > .65 and float(np.mean(center)) > .22
    quiet = bool(scene.get("static"))
    timing, settle = None, None
    if not quiet:
        timing, settle = 0., 0.
        if strong:
            timing = max(0., 1. - abs(peak-scene["peak"])/(duration*.5))
            settle = float(np.clip(1-activity[-window:].mean()/activity.max(), 0, 1))
        else:
            flags += _intervals(np.ones(len(y), bool), scene, "Chuyển động cục bộ yếu hoặc nền lấn át.")
    mid = len(y)//2
    if np.median(border) > 2:
        flags += _intervals(np.r_[False, border > 2], scene, "Vùng rìa đổi nhiều. Kiểm tra rung hoặc che khuất.")
    # Relative drift to the same approved frame, never compare dissimilar views directly.
    means = rgb.mean((1, 2))
    ref = approved.mean((0, 1))
    offset = means - ref
    drift = np.max(np.abs(offset), axis=1)
    flags += _intervals(drift > 22, scene, "Đổi màu hoặc nguồn sáng so với ảnh duyệt.")
    stability = max(0., 1.-(ratio < .66).mean()-min(.45, .09*jump.sum()))
    appearance = max(0., 1.-np.percentile(drift, 90)/45)
    features = dict(sharpness_stability=stability, appearance=appearance, timing=timing,
                    settle=settle, star=None, reference=None)
    values = dict(sharpness_min_ratio=float(ratio.min()), sharpness_jump_count=int(jump.sum()),
                  focus_jumps=[dict(frame=int(f), before=round(edge[f-1], 3), after=round(edge[f], 3))
                               for f in np.flatnonzero(jump)],
                  peak_activity_s=float(peak) if strong else None,
                  median_border_delta=float(np.median(border)), median_local_delta=float(np.median(center)),
                  head_rgb_offset=offset[:min(4, mid)].mean(0).round(3).tolist(),
                  tail_rgb_offset=offset[-min(4, mid):].mean(0).round(3).tolist())
    return features, values, flags


def _reference(row, scene, bank, directory):
    if not bank or not directory:
        return
    from pilot.motion_refs import measure_file, match, compare
    sidecar = Path(directory) / (row["key"] + ".motion.json")
    if not sidecar.is_file():
        return
    try:
        measured = measure_file(sidecar, video_sha256=row["sha256"])
        if (scene["action"] != measured["action"] or scene["framing"] != measured["framing"]
                or abs(measured["duration"] - (scene["end"]-scene["start"])) > .18):
            raise ValueError("Mốc đo không khớp hành động, góc hoặc thời lượng.")
        row["camera"] = measured.get("camera","unknown")
        row["metrics"]["motion"] = measured["metrics"]
        row["coverage"]["landmarks"] = measured["coverage"]
        row["reasons"].extend(measured["flags"])
        if not measured["usable"]:
            return
        touch = scene.get("contact") if scene["action"] == "fabric" else None
        if touch is not None and measured["contact"] != touch:
            raise ValueError("Kiểm tra tiếp xúc tay.")
        target = match(bank, action=scene["action"], framing=scene["framing"],
                       duration=measured["duration"], contact=touch)
        if target:
            result = compare(target, measured["metrics"])
            row["features"]["reference"] = result["score"]
            row["metrics"]["reference"] = result
    except (KeyError, ValueError, OSError, TypeError) as exc:
        row["reasons"].append(f"Chưa thể dùng mốc người thật. {exc}")


def _score(features):
    known = {k: v for k, v in features.items() if v is not None}
    return round(100 * sum(WEIGHTS[k] * v for k, v in known.items())
                 / sum(WEIGHTS[k] for k in known), 2)


def rank_combinations(groups, limit=5):
    """Keep top-k paths per final shot. A colour jump is a warning proxy only."""
    paths = {}
    for group in groups:
        updated = {}
        for row in group:
            if row["state"] == "rejected" or row["score"] is None or row.get("hold"):
                continue
            key = row["key"]
            if not paths:
                choices = [(row["score"], [key], [], row)]
            else:
                choices = []
                for prefixes in paths.values():
                    previous = prefixes[0][-1]
                    a = np.array(previous["metrics"]["tail_rgb_offset"])
                    b = np.array(row["metrics"]["head_rgb_offset"])
                    jump = float(abs(a-b).max())
                    for total, keys, jumps, _ in prefixes:
                        choices.append((total+row["score"]-min(30., jump), keys+[key],
                                        jumps+[round(jump, 3)], row))
            updated[key] = sorted(choices, key=lambda t: (-t[0], t[1]))[:limit]
        paths = updated
        if not paths:
            return []
    paths = sorted((p for values in paths.values() for p in values), key=lambda p: (-p[0], p[1]))
    return [dict(keys=keys, score=round(total/len(keys), 2), rgb_drift_jumps=jumps,
                 continuity=round(1-min(1., max(jumps, default=0)/30), 4))
            for total, keys, jumps, _ in paths[:limit]]


def _inspect(row, meta, clip, take, excluded, scene, approved, source, bank, measures):
    config = meta["config"]
    if (hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != row["key"]
            or config["stage"] != "motion" or config["refs"] != [row["image_sha256"]]
            or clip.resolve(strict=True).parent != clip.parent.resolve()
            or checksum(clip) != meta["sha256"]):
        raise ValueError("Sai mã băm cấu hình, phim hoặc ảnh tham chiếu.")
    if take and (take["approved_frame"] != row["image_sha256"] or take["sha256"] != meta["sha256"]):
        raise ValueError("Mã băm khác lần duyệt.")
    args = config["args"]

    def number(name):
        return int(args[args.index(name)+1])

    size = number("-W"), number("-H")
    fps, count = number("--fps"), number("--video-frames")
    used = take.get("use_first_frames", count)
    row.update(seed=number("-s"), fps=fps, count=count, used=used, size=size,
               sha256=meta["sha256"], config=config, elapsed_s=meta["elapsed_s"])
    if (not 128 <= size[0] < size[1] <= 1280 or fps <= 0 or count not in range(5, 122, 4)
            or abs(count/fps - (scene["end"]-scene["start"])) > .18
            or type(used) is not int or not .7*count <= used <= count):
        raise ValueError("Sai thời lượng, số khung hoặc kích thước.")
    if (meta.get("product_status") == "wrong_product" or take.get("product_status") == "wrong_product"):
        raise ValueError("Đã xác nhận sai sản phẩm.")
    if excluded and excluded["sha256"] != meta["sha256"]:
        raise ValueError("Tệp khác lượt đã loại.")
    frames = decode(clip, count, fps, size, used)
    if checksum(clip) != meta["sha256"]:
        raise ValueError("Video đã thay đổi khi đo.")
    features, values, flags = image_metrics(frames, scene, approved)
    row.update(metrics=values, features=features, flags=flags)
    if source is not None:
        mark, warnings, features["star"] = print_check(frames, approved, source, scene)
        row["metrics"]["star"] = mark
        if mark["unexpected_vertical_motion"]:
            row["hold"] = True
            row["reasons"].append("Tạm bỏ khỏi tổ hợp gợi ý cho tới khi xem chuyển động dọc.")
        row["coverage"]["star"] = round(mark["detected"]/used, 4)
        flags.extend(warnings)
    if excluded:
        raise ValueError("Đã loại trong lần duyệt trước. " + excluded.get("note", ""))
    motion = retime.activity(clip, used)
    method, reason = retime.choose(row["retime_requested"], used, count, row["target"],
                                   motion, retime.supported())
    row["retime"] = dict(method=method, reason=reason, motion_p90=motion)
    if used == count:
        _reference(row, scene, bank, measures)
    elif bank:
        row["reasons"].append("Chưa có mốc đo riêng cho phần đã cắt.")
    prompt = CHECKS.get(scene["action"], "Kiểm tra chi tiết sản phẩm.")
    if scene.get("contact"):
        prompt = "Đối chiếu ngón tay chạm vải, nếp vải rồi thả."
    row["reasons"].append(prompt)
    if features["reference"] is None:
        row["reasons"].append("Xếp theo độ nét, màu và chuyển động vùng ảnh. Chưa xác minh diễn xuất.")
    for reason in dict.fromkeys(f["reason"] for f in flags):
        row["reasons"].append(reason)
    if row["previous"]:
        row["reasons"].append("Có thể quay lại lượt cũ nếu người xem chưa duyệt cảnh thay thế.")
    row.update(state="needs_review", score=_score(features), confidence="low")


def _entries(cache, still, known):
    for path in sorted(cache.glob("*.json")):
        if not KEY.fullmatch(path.stem):
            continue
        try:
            item = read(path)
            if item["config"]["refs"] == [still] or path.stem in known:
                yield path.stem, item
        except (KeyError, TypeError, OSError, ValueError):
            if path.stem in known:
                yield path.stem, {}


def _take_plans(folder, digest, plans):
    """Bind shared timing targets to the saved take instead of estimating twice."""
    attempts = {}
    for scene in plans:
        i = scene["id"]
        for n in (1, 2):
            path = folder / "compare-v2" / "takes" / f"scene-{i}-{n}.json"
            if not path.is_file():
                continue
            item = read(path)
            request = item["request"]
            if request["trial_sha256"] != digest or item["state"] != "needs_review":
                continue
            saved = item["plan"]
            fields = ("id","start","end","line","framing","keyframe_sha256","audio_sha256")
            expected_action = "shift" if n == 2 and scene["action"] == "step" and scene["fallback_prompt"] else scene["action"]
            if (saved["action"] != expected_action or any(scene[k] != saved[k] for k in fields)
                    or not scene["start"] <= saved["onset"] <= saved["peak"] <= saved["settle"] <= scene["end"]
                    or request["image"] != scene["keyframe_sha256"] or request["scene_id"] != i):
                raise ValueError("Kế hoạch đã lưu không còn khớp ảnh hoặc lời.")
            if n == 1:
                scene.update({f:saved[f] for f in ("onset","peak","settle","timing","confidence")})
            attempts[item["key"]] = (request, item["sha256"])
    return attempts


def evaluate(folder, *, star=False, retime="auto", selection=None, plan=None,
             references=None, measurements=None):
    """Score only the local trial. Full details remain outside selection.json."""
    folder = Path(folder).resolve(strict=True)
    trial = read(folder / "trial.json")
    digest = checksum(folder / "trial.json")
    voice = validate_audio(folder)
    if (trial["state"] != "awaiting_review" or trial["mode"] != "generative"
            or voice["sha256"] != trial["audio_sha256"]
            or checksum(folder / "voice.srt") != trial["srt_sha256"]
            or checksum(folder / "source.png") != trial["reference_sha256"]):
        raise ValueError("Bộ ảnh bị chặn, ảnh gốc, SRT hoặc bản thu đã thay đổi.")
    previous = folder / "draft" / "selection.json"
    if selection is None and previous.exists():
        selection = previous
    if isinstance(selection, (str, Path)):
        selection = read(Path(selection))
    if selection is not None and (selection["trial_sha256"] != digest
                                  or selection["audio_sha256"] != voice["sha256"]
                                  or len(selection["takes"]) != len(voice["scenes"])):
        raise ValueError("Lần duyệt không khớp với bảng cảnh và giọng đọc.")
    selection = selection or {}
    attempts = {}
    if plan is None:
        from pilot.directing import plan as direct
        plan = direct(folder)
        attempts = _take_plans(folder, digest, plan)
    if isinstance(references, (str, Path)):
        references = read(Path(references))
    source = None
    if star:
        if any(s.get("product_type", "star_shirt") != "star_shirt" for s in plan):
            raise ValueError("Chỉ kiểm tra ngôi sao cho đúng áo đỏ.")
        with Image.open(folder / "source.png") as image:
            source = np.asarray(image.convert("RGB"))
    cuts = boundaries(voice["scenes"])
    groups, reasons = [], []
    for i, (scene, original, cue) in enumerate(zip(plan, trial["scenes"], voice["scenes"], strict=True), 1):
        image = folder / f"{i}.png"
        still = checksum(image)
        if (scene["id"] != i or original["keyframe"] != image.name or original["sha256"] != still
                or scene.get("keyframe_sha256", still) != still
                or any(scene[k] != cue[k] or original[k] != cue[k] for k in ("id", "start", "end", "line"))):
            raise ValueError(f"Ảnh hoặc lời cảnh {i} đã thay đổi.")
        with Image.open(image) as ref:
            approved = np.asarray(ref.convert("RGB"))
        take = selection["takes"][i-1] if selection else {}
        rejected = {t["key"]: t for t in selection.get("excluded", []) if t["scene"] == i}
        known = set(rejected) | ({take["key"]} if take else set())
        known.update(k for k,(req,_) in attempts.items() if req["scene_id"] == i)
        group = []
        for key, meta in _entries(folder.parent / "cache", still, known):
            start = time.monotonic()
            old = take.get("key") == key
            row = dict(scene_id=i, action=scene["action"], framing=scene["framing"], key=key,
                       target=cuts[i]-cuts[i-1], peak=scene["peak"],
                       image_sha256=still, state="rejected", score=None, previous=old,
                       retime_requested=retime, meter=VERSION, sha256=None, seed=None,
                       coverage=dict(star=None, landmarks={}), camera="unknown",
                       reasons=[], metrics={}, flags=[], features={}, hold=False, confidence="unknown")
            try:
                path = folder.parent / "cache" / (key + ".avi")
                target_scene = scene
                if key in attempts:
                    request, expected = attempts[key]
                    if expected != meta["sha256"] or request["scene_id"] != i:
                        raise ValueError("Lượt sinh lại không khớp bảng cảnh.")
                    args = meta["config"]["args"]
                    if (request["seed"] != int(args[args.index("-s")+1])
                            or request["prompt"] != args[args.index("-p")+1]
                            or request["negative"] != args[args.index("-n")+1]):
                        raise ValueError("Lệnh sinh lại không khớp biên nhận.")
                    row["retry_of"] = request["retry_of"]
                    if request["retry_of"] and scene["action"] == "step" and request["prompt"] == scene["fallback_prompt"]:
                        row["action"] = "shift"
                        target_scene = dict(scene, action="shift")
                _inspect(row, meta, path, take if old else {}, rejected.get(key), target_scene,
                         approved, source, references, measurements)
            except (ValueError, TypeError, KeyError, IndexError, OSError, subprocess.SubprocessError) as err:
                row["reasons"].append(str(err))
            row["analysis_s"] = round(time.monotonic()-start, 3)
            group.append(row)
        if known.difference(r["key"] for r in group):
            reasons.append(f"Cảnh {i} thiếu metadata của lượt trước.")
        if not any(row["score"] is not None for row in group):
            reasons.append(f"Cảnh {i} không có bản hợp lệ.")
        groups.append(group)
    if checksum(folder / "trial.json") != digest:
        raise ValueError("Bảng cảnh đã đổi trong khi phân tích.")
    ranked = rank_combinations(groups)
    if not ranked:
        reasons.append("Không có tổ hợp đủ bốn cảnh vượt kiểm tra. Giữ nguyên bản cũ nếu còn hợp lệ.")
    reasons.append("Cần xem lại mặt, tay, điểm chạm và ánh sáng. Điểm không xác nhận danh tính.")
    return dict(state="needs_review", reasons=reasons, meter=VERSION,
                trial_sha256=digest, audio_sha256=voice["sha256"],
                reference_groups=[dict(subject=s["subject"], session=s["session"])
                                  for s in (references or {}).get("samples", [])],
                candidates=[r for group in groups for r in group], combinations=ranked,
                suggested_keys=ranked[0]["keys"] if ranked else [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--star", action="store_true")
    parser.add_argument("--retime", choices=("legacy", "auto", "mci"), default="auto")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--measurements", type=Path)
    opts = vars(parser.parse_args())
    output = opts.pop("output")
    if output.exists():
        raise FileExistsError("Chọn đường dẫn mới cho bảng xếp hạng.")
    if bool(opts["references"]) != bool(opts["measurements"]):
        parser.error("Cần cả --references và --measurements.")
    data = evaluate(**opts)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(raw)
    print(output, data["state"], len(data["candidates"]))
