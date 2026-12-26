"""Plan four Wan takes from a verified, clean VieNeu recording. Never invokes Wan.

python -B -m pilot.directing output/pilot/shirt
All times are seconds on the original PCM clock. The motion beats are targets
for take review, not per-frame constraints. No subtitles are used as gestures.
"""
import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
import unicodedata

import numpy as np

from pilot.review import validate_audio, _pcm
from pilot.vieneu_worker import RATE
from prosody import fundamental


def frames_for(seconds, fps=16):
    """Nearest 4n+1 by the pilot's count/fps duration convention."""
    if not (isfinite(seconds) and isfinite(fps) and seconds > 0 and fps > 0):
        raise ValueError("Cần số giây và tốc độ khung hình dương.")
    count = min(range(5, 122, 4), key=lambda n: abs(n - seconds * fps))
    if abs(count / fps - seconds) > .18:
        raise ValueError("Không có số khung Wan đạt sai số 0,18 giây cho đoạn này.")
    return count


def _guide(samples, text, lo, hi):
    """Map Piper word boundaries onto an analysis copy of VieNeu using timed.warp."""
    from timed import narrate, warp
    from prepare_models import MODELS
    if not all((MODELS / name).is_file() for name in ("vi.onnx", "vi.onnx.json")):
        raise FileNotFoundError("Thiếu Piper tiếng Việt cục bộ.")
    ref = narrate([text])
    if len(ref.words) != len(text.split()) or not ref.words or ref.rate <= 0:
        raise ValueError("Không đủ từ căn chỉnh.")
    first, last = ref.words[0][0], ref.words[-1][1]
    guide = ref.samples[round(first * ref.rate):round(last * ref.rate)]
    segment = samples[lo * (RATE // 100):hi * (RATE // 100)]
    # As in timed.speech_from_timeline: analysis at the Piper guide rate only.
    positions = np.arange(0, len(segment), RATE / ref.rate)
    analysis = np.interp(positions, np.arange(len(segment)), segment).astype("f4")
    path = warp(guide, analysis, ref.rate)
    if len(path) < 5 or not np.isfinite(path).all() or np.any(np.diff(path) < 0):
        raise ValueError("Không căn được hướng thời gian.")
    ends = [(end - first) * 100 for _, end, _ in ref.words[:-1]]
    ticks = np.interp(ends, path, np.arange(len(path))) + lo
    spans = np.r_[lo, ticks, hi] / 100
    if np.min(np.diff(spans)) < .02:
        raise ValueError("Có từ không đủ mốc âm thanh.")
    return spans


def _timing(samples, text, target, use_guide):
    # Analyze the real signal on a 10 ms clock, including any partial last bin.
    hop = RATE // 100
    windows = np.pad(samples, (0, -len(samples) % hop)).reshape(-1, hop)
    rms = np.sqrt(np.mean(windows**2, axis=1))
    active = np.flatnonzero(rms > max(.002, np.percentile(rms, 95) * .09))
    if len(active) < 5:
        raise ValueError("Cảnh không có đủ tín hiệu lời đọc.")
    lo, hi = int(active[0]), int(active[-1]) + 1
    gaps = np.flatnonzero(np.diff(active) > 12)
    pauses = [[round((active[j]+1).item()/100, 2), round(active[j+1].item()/100, 2)] for j in gaps]
    f0 = fundamental(samples, RATE, len(rms))
    pitch = np.zeros_like(rms)
    if np.any(f0):
        voiced = f0 > 0
        pitch[voiced] = np.abs(np.log2(f0[voiced] / np.median(f0[voiced]))).clip(0, 1)
    strength = .75 * np.minimum(1., rms / np.percentile(rms[active], 90)) + .25 * pitch
    prominence = np.convolve(strength, np.hanning(17) / 8, mode="same")
    method, confidence, reason = "pcm_pause", "low", "Chưa có mốc từ."
    span = None
    tokens = [unicodedata.normalize("NFC", w).casefold().strip(",.!?:;…") for w in text.split()]
    terms = target.split()
    match = next((i for i in range(len(tokens)) if tokens[i:i+len(terms)] == terms), None)
    if use_guide and match is not None:
        try:
            words = _guide(samples, text, lo, hi)
            span = [float(words[match]), float(words[match+len(terms)])]
            voiced = active[(active >= span[0] * 100) & (active < span[1] * 100)]
            if not len(voiced):
                raise ValueError("Không khớp vùng có tiếng.")
            span = [voiced[0].item() / 100, (voiced[-1].item() + 1) / 100]
            method, confidence, reason = "piper_dtw", "medium", "Ước lượng từ mẫu Piper và tín hiệu VieNeu."
        except (ImportError, OSError, ValueError, RuntimeError, IndexError) as exc:
            span = None
            reason = f"Chuyển sang nhịp câu do {type(exc).__name__}."
    if span is not None:
        focus = sum(span) / 2
    else:
        focus = (lo + hi) / 200
        if pauses:
            # Favor the voiced onset after the central pause.
            focus = min(pauses, key=lambda p: abs(p[1] - focus))[1] + .1
    # Favor voiced peaks near the desired words, not a loud unrelated syllable.
    candidates = voiced if span is not None else active
    score = prominence[candidates] - np.abs(candidates / 100 - focus)
    peak = float(candidates[np.argmax(score)]) / 100
    return dict(method=method, confidence=confidence, reason=reason, target=target,
                word_span=span, pauses=pauses, peak=peak, voiced=[lo/100, min(len(samples)/RATE, hi/100)])


def _direction(kind, scene, last):
    """No direct use of free-form text as model commands."""
    field = scene["framing"]
    detail = scene["type"] == "detail" or field in ("close-up", "detail")
    portrait = field == "medium" and not detail
    shirt = kind == "star_shirt"
    region = "single yellow five-point star on red" if shirt else "visible product details"
    identity = ("Keep the same red T-shirt, one flat yellow five-point star, blue jeans and light."
                if shirt else "Preserve the visible product, clothing and light exactly.")
    gesture = "camera"
    contact = False
    fallback = None
    if portrait and last and "?" in scene["line"]:
        gesture, target = "question", "hay" if shirt else "bạn"
        aim, gaze, pose = "Mời người xem lựa chọn", "product → lens", "relaxed shoulders"
        action = ("She glances briefly toward her jeans and returns to the lens. " if shirt else
                  "She glances at the product and returns to the lens. ")
        action += ("One eyebrow lifts in a curious expression. Her head tilts slightly. "
                   "She pauses, smiles warmly, then softens the smile and waits. Hands quiet.")
        negative = "frozen grin, crossed eyes, talking, exaggerated head tilt, wardrobe change"
        entry, exit_state = "attentive", "wait for a response"
    elif portrait:
        gesture, target = "glance", "ngôi sao vàng" if shirt else "nhìn"
        aim, gaze, pose = "Hướng chú ý tới chi tiết", "lens → product → lens", "upright, shoulders easy"
        point = "the yellow star on her shirt" if shirt else "the visible product"
        action = (f"She meets the camera, briefly looks down at {point}, her chin follows gently, "
                  "then looks back at the viewer with a slight curious smile. Shoulders relaxed, "
                  "lips resting, eyes open at the end.")
        negative = "long eye closure, crossed eyes, talking, changing face, drifting print"
        entry, exit_state = "direct eye contact", "eye contact restored"
    elif detail and shirt:
        gesture, target = "fabric", "ngôi sao"
        aim, gaze, pose = "Cho thấy nếp vải cạnh sườn", "out of frame", "torso facing forward"
        # A human must confirm proximity on this exact reference before a pinch.
        contact = scene.get("hand_near_seam") is True
        if contact:
            action = ("Her thumb and index finger already beside the side seam below the print "
                      "pinch one fold, ease it outward, pause and release. The crease follows "
                      "the fingers then settles. The star stays visible.")
            negative = "extra fingers, floating hand, fused fingers, covered print"
        else:
            action = ("A small shift of her torso draws a shallow fold along the side seam, "
                      "then the fabric relaxes naturally at the waistband. Keep her hands out "
                      "of frame. The centered print remains flat, matte and fully visible.")
            fallback = ("Close view. She turns her upper body a quarter toward the window, "
                        "showing the changing folds below the print, then holds. "
                        "Her hips stay in place. Hands off screen. Locked camera. " + identity)
            negative = "hands entering frame, metallic star, drifting print, zoom, changing waistband"
        entry, exit_state = "seam at rest", "crease released"
    elif field == "full" and kind in ("star_shirt", "shoes"):
        gesture, target = "step", "tay ngắn" if shirt else "cổ giày"
        aim, gaze, pose = "Giới thiệu phom khi bước", "lens", "full body, feet grounded"
        action = ("The woman takes one short easy step, the opposite arm swings gently, "
                  "shoulders counter the hips and her weight settles over the planted foot. "
                  "Hands relax beside her jeans. Keep head and both shoes fully visible.")
        fallback = ("Full shot, both feet planted. She eases her weight onto one leg and turns "
                    "her shoulders slightly, then settles. Fixed camera. " + identity)
        negative = "sliding feet, rigid arms, cropped shoes, cropped head, changing focus, camera shake"
        entry, exit_state = "balanced stance", "stable planted foot"
    elif field.startswith("low") and kind == "shoes":
        gesture, target = "step", "giày"
        aim, gaze, pose = "Giới thiệu đôi giày", "out of frame", "feet planted"
        action = "She gently transfers weight from one foot to the other and settles, both soles grounded."
        negative = "sliding feet, altered emblem, new laces"
        entry, exit_state = "steady", "weight transferred"
    else:
        gesture, target = "detail", "nhìn"
        aim, gaze, pose = "Giữ chi tiết sản phẩm rõ", "unknown", "preserve the existing pose"
        action = "Keep the product stable, in focus, in its original position and clearly visible."
        negative = "changed logo, extra objects, camera wobble"
        entry, exit_state = "clear view", "clear view"
    shot = "Close detail" if detail else ("Full length" if field == "full" else "Steady vertical shot")
    return dict(intent=aim, action=gesture, target=target, gaze=gaze, pose=pose, entry=entry,
                exit=exit_state, visible_region=region, contact=contact, static=gesture == "detail",
                prompt=f"{shot}. {action} Fixed camera. {identity}", negative=negative,
                fallback_prompt=fallback)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _kind(trial):
    if trial.get("product_type"):
        return trial["product_type"]
    text = " ".join(s["line"] for s in trial["scenes"]).casefold()
    if "ngôi sao" in text and re.search(r"\báo\b", text):
        return "star_shirt"
    if re.search(r"\bgiày\b", text):
        return "shoes"
    return "other"


def plan(folder: Path, *, fps=16, use_guide=True):
    """Plan without granting approval. A caller must still verify its selection."""
    folder = Path(folder)
    voice = validate_audio(folder)
    trial = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
    raw = (folder / "voice.wav").read_bytes()
    if (trial["state"] != "awaiting_review" or trial["mode"] != "generative"
            or voice["sha256"] != trial["audio_sha256"] or hashlib.sha256(raw).hexdigest() != voice["sha256"]
            or voice["voice"] != trial["voice"] or _digest(folder / "voice.srt") != trial["srt_sha256"]
            or _digest(folder / "source.png") != trial["reference_sha256"]):
        raise ValueError("Bộ ảnh bị chặn hoặc nguồn không khớp bảng duyệt.")
    pcm = np.frombuffer(_pcm(raw), "<i2").astype("f4") / 32768
    kind = _kind(trial)
    plans = []
    for i, (scene, cue) in enumerate(zip(trial["scenes"], voice["scenes"], strict=True), 1):
        if (any(scene[k] != cue[k] for k in ("id", "start", "end", "line"))
                or scene["keyframe"] != f"{i}.png" or _digest(folder / f"{i}.png") != scene["sha256"]):
            raise ValueError(f"Ảnh hoặc lời cảnh {i} đã thay đổi.")
        action = _direction(kind, scene, i == len(voice["scenes"]))
        start, end = cue["start"], cue["end"]
        begin = round(start * RATE)
        samples = pcm[begin:begin+cue["samples"]]
        timing = _timing(samples, cue["line"], action["target"], use_guide)
        peak = start + timing.pop("peak")
        # Planning margins only. Neither the frame sequence nor the actor is locked.
        duration = end - start
        for field in ("word_span", "voiced"):
            if timing[field]:
                timing[field] = [round(start + t, 3) for t in timing[field]]
        timing["pauses"] = [[round(start + t, 3) for t in p] for p in timing["pauses"]]
        plans.append(dict(id=i, framing=scene["framing"], start=start, end=end, line=cue["line"],
                          onset=round(max(start, peak - .27 * duration), 3), peak=round(peak, 3),
                          settle=round(min(end, peak + .30 * duration), 3), confidence=timing["confidence"],
                          timing=timing, frames=frames_for(cue["samples"] / RATE, fps), fps=fps,
                          keyframe_sha256=scene["sha256"], audio_sha256=voice["sha256"],
                          product_type=kind, controls="image_and_text", **action))
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--no-guide", action="store_true", help="Chỉ dùng khoảng nghỉ và nhịp câu")
    args = parser.parse_args()
    print(json.dumps(plan(args.folder, use_guide=not args.no_guide), ensure_ascii=False, indent=2))
