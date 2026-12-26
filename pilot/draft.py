"""Assemble the four reviewed, silent Wan takes into a local 720p pilot.

python -m pilot.draft output/pilot/shirt selection.json output/pilot/shirt/draft
The selection binds each reviewed AVI to an approved still and trial snapshot.
This tool only makes a review copy, never a library entry or a final export.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from contextlib import contextmanager
from uuid import uuid4
from types import SimpleNamespace
import wave

import numpy as np

from checkpoints import checksum, read, write
from pilot.offline import verify_clip
from pilot.review import validate_audio
from pilot.vieneu_worker import RATE
from quality import PROFILES, verify
from subtitles import write_captions

FPS = 30
SIZE, MBPS = PROFILES["draft"]


def boundaries(scenes):
    """Quantize absolute PCM boundaries so per-clip rounding never accumulates."""
    frames = [0]
    total = 0
    for scene in scenes:
        total += scene["samples"]
        frames.append((total * FPS + RATE // 2) // RATE)
    return frames


def reviewed_inputs(folder, selection):
    trial = folder / "trial.json"
    if checksum(trial) != selection["trial_sha256"]:
        raise ValueError("Bảng duyệt đã đổi. Kiểm tra lại các cảnh.")
    plan = read(trial)
    if plan["state"] != "awaiting_review" or plan["mode"] != "generative":
        raise ValueError("Bộ ảnh đang bị chặn hoặc không phải thử nghiệm tạo sinh.")
    audio = validate_audio(folder)
    if (audio["sha256"] != plan["audio_sha256"] or audio["sha256"] != selection["audio_sha256"]
            or audio["voice"] != plan["voice"]
            or checksum(folder / "voice.srt") != plan["srt_sha256"]
            or checksum(folder / "source.png") != plan["reference_sha256"]):
        raise ValueError("Ảnh gốc, giọng đọc hoặc phụ đề đã đổi.")
    if len(selection["takes"]) != 4 or len(plan["scenes"]) != 4:
        raise ValueError("Cần đủ bốn cảnh.")
    clips = []
    for idx, (scene, cue, take) in enumerate(zip(plan["scenes"], audio["scenes"],
                                                 selection["takes"], strict=True), 1):
        if (scene["audio"] != "voice-over" or scene["type"] not in {"action", "detail"}
                or any(scene[k] != cue[k] for k in ("id", "start", "end", "line"))):
            raise ValueError(f"Kiểm tra lời bình ở cảnh {idx}.")
        still = checksum(folder / f"{idx}.png")
        if (scene["keyframe"] != f"{idx}.png" or scene["sha256"] != still
                or take["approved_frame"] != still or take["reviewed"] is not True):
            raise ValueError(f"Cảnh {idx} chưa được kiểm tra hoặc ảnh đã đổi.")
        key = take["key"]
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Mã bộ nhớ đệm không hợp lệ.")
        path = folder.parent / "cache" / (key + ".avi")
        meta = read(path.with_suffix(".json"))
        cfg = meta["config"]
        if (cfg["stage"] != "motion" or cfg["refs"] != [still]
                or hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != key
                or checksum(path) != meta["sha256"] or take["sha256"] != meta["sha256"]):
            raise ValueError(f"Cảnh {idx} không khớp video đã xem.")
        args = cfg["args"]

        def number(flag):
            return int(args[args.index(flag) + 1])

        size = (number("-W"), number("-H"))
        count = number("--video-frames")
        if abs(count / number("--fps") - cue["samples"] / RATE) > .18:
            raise ValueError(f"Cảnh {idx} quá dài hoặc ngắn so với lời đọc.")
        verify_clip(path, count, size)
        used = take.get("use_first_frames", count)
        if type(used) is not int or not .7 * count <= used <= count:
            raise ValueError(f"Đoạn được chọn của cảnh {idx} quá ngắn hoặc quá dài.")
        clips.append((path, used, size, meta["elapsed_s"], count))
    return audio, clips


def graph(clips, cuts):
    parts = []
    for i, (_, count, _, _, original) in enumerate(clips):
        length = cuts[i + 1] - cuts[i]
        # Match each clip to its own interval. Preserve audio samples and aspect.
        # Only interpolate a deliberately slowed portion of a reviewed take.
        # Supply edge frames for the lookahead. Never fetch the discarded tail.
        rate = (f"tpad=stop=3:stop_mode=clone,settb=AVTB,"
                f"setpts=N*{length}/({count}*{FPS}*TB),"
                f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:mb_size=8:vsbmc=1"
                if count != original else
                f"settb=AVTB,setpts=N*{length}/({count}*{FPS}*TB),fps={FPS}:round=near")
        parts.append(
            f"[{i}:v]trim=end_frame={count},{rate},"
            f"tpad=stop=2:stop_mode=clone,trim=end_frame={length},"
            f"setpts=N/({FPS}*TB),scale={SIZE[0]}:{SIZE[1]}:flags=lanczos:"
            "force_original_aspect_ratio=increase:force_divisible_by=2:out_color_matrix=bt709:out_range=tv,"
            f"crop={SIZE[0]}:{SIZE[1]},setsar=1,format=yuv420p[v{i}]")
    inputs = "".join(f"[v{i}]" for i in range(len(clips)))
    parts.append(f"{inputs}concat=n={len(clips)}:v=1:a=0,ass=review.ass[v]")
    return ";".join(parts)


def phrases(scenes, splits=None):
    """Optional display breaks from reviewed pauses, leaving the SRT untouched."""
    if splits is None:
        splits = [None] * len(scenes)
    cues = []
    for scene, split in zip(scenes, splits, strict=True):
        a, b, line = scene["start"], scene["end"], scene["line"]
        if split is None:
            cues.append((a, b, line))
            continue
        words = line.split()
        count, at = split
        if (type(count) is not int or not 0 < count < len(words)
                or not a + .75 <= at <= b - .75):
            raise ValueError("Điểm tách lời không hợp lệ.")
        cues.append((a, at, " ".join(words[:count])))
        cues.append((at, b, " ".join(words[count:])))
    return cues


def captions(path, audio, enabled, splits=None):
    cues = phrases(audio["scenes"], splits) if enabled else []
    write_captions(path, cues, highlight=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(r"Dialogue: 1,0:00:00.00,0:00:21.00,Default,,0,0,0,,"
                     r"{\an7\pos(52,115)\fs37\bord2\shad1}Video tạo bằng AI" + "\n")


@contextmanager
def workspace(parent):
    # A directory created by tempfile on Python 3.13 has a private Windows ACL.
    # Inherit the output folder permissions before atomically renaming the draft.
    work = parent / (".draft-" + uuid4().hex)
    work.mkdir()
    try:
        yield work
    finally:
        result = work / "result"
        if result.is_dir() and not result.is_symlink() and not result.is_junction():
            for name in ("review.mp4", "review.srt", "selection.json", "checks.json",
                         "selection.json.part", "checks.json.part"):
                (result / name).unlink(missing_ok=True)
            result.rmdir()
        (work / "review.ass").unlink(missing_ok=True)
        work.rmdir()


def assemble(folder, selection, dest, burn=True):
    folder = folder.resolve(strict=True)
    voice, clips = reviewed_inputs(folder, selection)
    if dest.exists():
        raise FileExistsError("Hãy dùng thư mục mới để giữ bản nháp cũ.")
    cuts = boundaries(voice["scenes"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with workspace(dest.parent.resolve()) as work:
        result = work / "result"
        result.mkdir()
        captions(work / "review.ass", voice, burn, selection.get("phrase_breaks"))
        output = result / "review.mp4"
        cmd = ["ffmpeg", "-nostdin", "-n", "-v", "error", "-xerror", "-filter_complex_threads", "2"]
        for path, *_ in clips:
            cmd.extend(["-threads", "2", "-i", str(path)])
        wav = folder / "voice.wav"
        sample_count = sum(scene["samples"] for scene in voice["scenes"])
        cmd.extend(["-i", str(wav), "-filter_complex", graph(clips, cuts),
                    "-map", "[v]", "-map", f"{len(clips)}:a:0",
                    "-c:v", "libx264", "-threads", "4", "-preset", "fast",
                    "-b:v", f"{MBPS}M", "-maxrate", "6M", "-bufsize", "10M",
                    "-r", str(FPS), "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                    "-color_range", "tv", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:a", "aac", "-b:a", "160k", "-ar", str(RATE),
                    "-af", f"loudnorm=I=-16:LRA=9:TP=-1.5,aresample=48000,atrim=end_sample={sample_count},asetpts=N/SR/TB",
                    "-movflags", "+faststart", "-metadata", "comment=Video tạo bằng AI",
                    str(output)])
        subprocess.run(cmd, cwd=work, check=True, timeout=240)
        with wave.open(str(wav), "rb") as track:
            samples = np.frombuffer(track.readframes(track.getnframes()), "<i2").astype("f") / 32768
        ref = SimpleNamespace(samples=samples, rate=RATE, duration=voice["duration"])
        marks = [0.] + [s["end"] for s in voice["scenes"]]
        report = dict(state="draft_for_review", warnings=[], cuts=marks, cut_frames=cuts,
                      max_cut_error_ms=round(1000*max(abs(t-f/FPS) for t, f in zip(marks, cuts)), 2),
                      source_frames=[v[4] for v in clips], used_frames=[v[1] for v in clips],
                      source_sizes=[v[2] for v in clips],
                      synthesis_seconds=[v[3] for v in clips], voice=voice["voice"],
                      lip_sync="not_applicable_voice_over", captions=burn, api_cost_usd=0)
        verify(output, cuts[-1], FPS, SIZE, MBPS, report, ref, [])
        if report["warnings"]:
            report["state"] = "needs_review"
        sidecar = result / "review.srt"
        sidecar.write_bytes((folder / "voice.srt").read_bytes())
        # Avoid publishing a mixture of two sessions if the inputs changed.
        reviewed_inputs(folder, selection)
        if checksum(sidecar) != read(folder / "trial.json")["srt_sha256"]:
            raise ValueError("Tệp phụ đề đã thay đổi.")
        report["sha256"] = checksum(output)
        write(result / "selection.json", selection)
        write(result / "checks.json", report)
        result.rename(dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--no-captions", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assemble(args.folder, read(args.selection), args.destination,
                              not args.no_captions), ensure_ascii=False, indent=2))
