"""Compare real Enhanced exports on the same local Piper samples and alignments.

Run from the project root with python -B -m pilot.compare_models NEW_DIR --body --lips.
Pass --shirt with --body and/or --lips for the optional local shirt/voice/SRT fixture.
Pass --motion3 to compare Motion 2 against Motion 3, optionally with --case minh.
One isolated process per configuration keeps ONNX, model and track caches separate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import time
from uuid import uuid4

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LINES = ("Bạn có thích màu xanh này không?", "Đây là mẫu điện thoại Mint.",
         "Mình cầm lên và nghiêng nhẹ để bạn nhìn gần hơn nhé.",
         "Chữ Mint nằm giữa mặt lưng.", "Bạn thích màu này hay màu đậm hơn?")


class ReuseVoice:
    """Replay unmodified audio chunks, including all timing information."""
    def __init__(self, rate, chunks, speaker=None):
        self.config = SimpleNamespace(sample_rate=rate)
        self.chunks = chunks
        self.speaker = speaker
        self.position = 0

    def synthesize(self, text, *, syn_config, include_alignments):
        key = (text, syn_config.length_scale, syn_config.noise_scale,
               syn_config.noise_w_scale, include_alignments)
        if self.speaker is not None:
            parts = list(self.speaker.synthesize(text, syn_config=syn_config,
                                               include_alignments=include_alignments))
            self.chunks.append((key, parts))
        elif self.position >= len(self.chunks) or key != self.chunks[self.position][0]:
            raise ValueError("Lời đọc hoặc cách phát âm đã thay đổi.")
        self.position += 1
        return iter(self.chunks[self.position-1][1])


def render_one(folder, name, config, quality, recording, shirt=False, case=None):
    os.environ.update(config)
    import direction
    import movie
    import speech
    from checkpoints import Journal, checksum
    from products import read_image

    started = time.monotonic()
    minh = case == "minh"
    if minh:
        from everyday import speaker as voice_model
    else:
        voice_model = speech.voice
    speaker = voice_model() if recording is None else None
    rate, chunks = (speaker.config.sample_rate, []) if speaker else recording
    voice = ReuseVoice(rate, chunks, speaker)
    notices = []
    timeline = None
    title, group, lines = "Điện thoại Mint", "tech", LINES
    image = ROOT/"assets"/"mint.png"
    if minh:
        lines = ("Bạn thử nhìn vào chiếc điện thoại trên bàn nhé.", "Bạn thấy màu xanh này thế nào?",
                 "Đây là phần mặt lưng của máy.", "Bạn thích màu này hay màu đậm hơn?")
    elif case=="swipe":
        image=ROOT/"output/pilot/phone-actions-01/swipe/fixture.png"
        lines=("Bạn thấy màn hình này thế nào?", "Mình đang cầm máy theo chiều dọc.",
               "Giờ mình vuốt lên trên màn hình để bạn xem nhé.", "Bạn thường dùng một hay hai tay?")
    elif case=="bottle":
        title, group = "Chai Nắng", "beauty"
        image=ROOT/"output/pilot/natural-presentation-01/bottle/fixture.png"
        lines=("Bạn có để ý màu của chiếc chai này không?", "Phần nắp sẫm hơn thân chai.",
               "Mình cầm lên để bạn nhìn rõ phần nhãn ở giữa nhé.", "Bạn sẽ chọn màu này chứ?")
    elif case in ("ear","transfer"):
        action=("Mình đưa máy lên tai như lúc nghe điện thoại nhé." if case=="ear"
                else "Mình đổi tay để bạn nhìn rõ hơn phần viền ở bên này nhé.")
        lines=("Bạn thấy màu xanh này thế nào?", "Đây là mặt lưng của chiếc điện thoại Mint.",
               action, "Ở góc này, bạn còn thấy rõ cụm camera phía sau không?")
    if shirt:
        from functools import partial
        from unittest.mock import patch
        import timed
        fixture = ROOT/"output"/"pilot"/"shirt"
        image = fixture/"source.png"
        cues = timed.parse_srt((fixture/"voice.srt").read_bytes())
        timeline = timed.Timeline(cues, (fixture/"voice.wav").read_bytes(), ".wav")
        title, group, lines = "Áo thun đỏ sao vàng", "top", tuple(c[2] for c in cues)
        # Only inject the replayable reference voice for alignment. The actual
        # soundtrack is the unchanged input WAV in both runs.
        with patch.object(timed, "narrate", partial(speech.narrate, speaker=voice)):
            spoken = timed.speech_from_timeline(timeline, "friendly", "natural", folder, notices)
    else:
        spoken = speech.narrate(lines, speaker=voice)
    if voice.position != len(chunks):
        raise ValueError("Thừa đoạn giọng đọc khi đối chiếu.")
    images = [read_image(image.read_bytes())]
    presentation = "minh" if minh else "demo"
    opts = direction.parse({} if minh else {"motion_quality":"enhanced",
                                            "product_interaction":"demonstrate"}, presentation)
    settings = dict(name=title, group=group, timeline=timeline, tone="friendly", quality=quality,
                    delivery="natural", presentation=presentation, motion=opts,
                    captions=not minh, music=False, highlight=True, faithful=True)
    job = Journal(folder, uuid4().hex)
    job.begin(images, settings)
    job.script(lambda: (title, lines, group))
    job.audio(spoken, notices)
    report = {}
    movie.render(images, title, lines, folder/(name+".mp4"), music=False,
                 group=group, timeline=timeline, presentation=presentation, captions=not minh,
                 quality=quality, motion_options=opts,
                 journal=job, audit=report.update)
    with np.load(job.file("motion.npz"), allow_pickle=False) as a:
        joints = a["joints"][:, :6].copy() if "joints" in a else None
        # Minh in Motion 2 has no Follow track. Do not invent a zero baseline.
        if minh and config["LINH_ACTIONS"] == "0":
            if joints is not None:
                raise ValueError("Bản Minh gốc không được có chuyển động Follow.")
        elif config.get("LINH_KINETIC")=="1" and (joints is None or a["joints"].shape[1]!=17):
            raise ValueError("Thiếu dự đoán chuyển động cổ tay.")
    with np.load(job.file("lips.npz"), allow_pickle=False) as a:
        lips = a["poses"].copy()
    report.update(seconds=round(time.monotonic()-started, 3), image_sha256=checksum(image),
                  pcm_sha256=sha256(spoken.samples.tobytes()).hexdigest(),
                  renderer=job.meta.get("renderer"), versions=job.meta["versions"])
    for key, env in (("lips", "LINH_LIP_MODEL"), ("body", "LINH_BODY_MODEL"),
                     ("reach", "LINH_REACH_MODEL")):
        if report["versions"][key] != config[env]:
            raise RuntimeError("Không nạp đúng mô hình yêu cầu.")
    job.clear()
    return report, joints, lips, (rate, chunks) if speaker else None


def compare_tracks(a, b):
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Tín hiệu động tác không hợp lệ.")
    return dict(changed=int((np.abs(b-a).max(axis=1)>1e-6).sum()),
                max_delta=np.abs(b-a).max(axis=0).tolist(),
                mean_delta=np.abs(b-a).mean(axis=0).tolist())


def check_pair(left, right, shirt=False, minh=False):
    for key in ("frames", "cuts", "renderer", "image_sha256", "pcm_sha256"):
        if left[key] != right[key]:
            raise ValueError("Hai bản không cùng điều kiện dựng " + key)
    for key in ("code","assets","models","provider"):
        if left["versions"][key] != right["versions"][key]:
            raise ValueError("Mã hoặc tài nguyên thay đổi trong lúc dựng.")
    if minh:
        for report in (left, right):
            if report.get("host_surfaces") != ["minh"] or "pickup" in report.get("angles", ()):
                raise ValueError("Cặp Minh cần cảnh chỉ sản phẩm trên bàn, không nhấc máy.")
        return
    if left["angles"] != right["angles"]:
        raise ValueError("Hai bản không cùng điều kiện dựng angles")
    if shirt:
        if "adjust" not in left["angles"] or left["source"] != "recording":
            raise ValueError("Bản so sánh thiếu cảnh mặc áo hoặc bản thu.")
        if any(left[k] != right[k] for k in ("source", "srt_cues")):
            raise ValueError("Hai bản dùng đầu vào lời đọc khác nhau.")
    elif "pickup" not in left["angles"]:
        raise ValueError("Bản so sánh thiếu cảnh nhấc điện thoại.")


def audio_hash(path):
    return sha256(subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-f", "s16le", "-"], timeout=60)).hexdigest()


def paired_subtitles(first, second, source=None):
    if first != second:
        raise ValueError("Phụ đề khác nhau.")
    if source is None:
        return first
    from timed import parse_srt
    if parse_srt(first) != parse_srt(source):
        raise ValueError("Chữ hoặc thời gian khác SRT gốc.")
    return source  # Preserve the original encoding, line endings and final newline.


def exports(folder, out, count, size, shirt=False, minh=False):
    from checkpoints import checksum
    from pilot.retime import inspect
    a, b = (folder/(n+".mp4") for n in ("before", "trial"))
    source = (ROOT/"output"/"pilot"/"shirt"/"voice.srt").read_bytes() if shirt else None
    subtitles = paired_subtitles(a.with_suffix(".srt").read_bytes(),
                                 b.with_suffix(".srt").read_bytes(), source)
    pcm = audio_hash(a)
    if audio_hash(b) != pcm:
        raise ValueError("Âm thanh sau mã hóa khác nhau.")
    meta = {}
    font = "font=Arial"
    if os.name == "nt":
        # WinGet FFmpeg may not have a fontconfig installation.
        arial = Path(os.environ.get("SystemRoot", "C:/Windows"))/"Fonts"/"arialbd.ttf"
        if arial.is_file():
            font = "fontfile='" + arial.as_posix().replace(":", r"\:") + "'"
    for name, sources, graph, dims in (
        ("before", [a], "[0:v]setsar=1", size),
        ("trial", [b], "[0:v]setsar=1", size),
        ("compare", [a, b], "[0:v]scale=720:1280,setsar=1[a];[1:v]scale=720:1280,setsar=1[b];"
         f"[a][b]hstack,drawtext={font}:text='A':fontsize=36:x=40:y=h-85:fontcolor=white:"
         f"box=1:boxcolor=black@0.72:boxborderw=10,drawtext={font}:text='B':fontsize=36:"
         "x=w-64:y=h-85:fontcolor=white:box=1:boxcolor=black@0.72:boxborderw=10", (1440,1280))):
        dest = out/(name+".mp4")
        inputs = [item for path in sources for item in ("-i",str(path))]
        text = "Nội dung tạo bằng AI · Quảng cáo"
        graph += (f",drawtext={font}:text='{text}':fontsize={dims[1]//60}:fontcolor=white:"
                  "x=(w-text_w)/2:y=40:box=1:boxcolor=black@0.65:boxborderw=9[v]")
        comment = text+" · Voice Piper vi_VN-vais1000-medium / VAIS-1000 (CC BY 4.0) https://creativecommons.org/licenses/by/4.0/"
        if shirt:
            comment = text+" · Voice VieNeu-TTS-v3-Turbo (Đoan Trang) · SRT input"
        elif minh:
            from everyday import CREDIT
            comment = text+" · "+CREDIT
        bitrate = "5M" if dims[0]==720 else "10M"
        subprocess.run(["ffmpeg","-n","-nostdin","-v","error",*inputs,"-filter_complex",graph,
                        "-map","[v]","-map","0:a:0","-c:a","copy","-c:v","libx264","-threads","4",
                        "-pix_fmt","yuv420p","-preset","veryfast","-b:v",bitrate,
                        "-minrate",bitrate,"-maxrate",bitrate,"-bufsize","20M",
                        "-x264-params","nal-hrd=cbr:force-cfr=1","-movflags","+faststart+use_metadata_tags",
                        "-metadata","comment="+comment,"-metadata","ai_generated=true",
                        "-metadata","advertisement=true",str(dest)],check=True,timeout=180)
        inspect(dest, count, dims, 30, silent=False)
        if audio_hash(dest) != pcm:
            raise ValueError("Âm thanh bị thay đổi khi đóng gói.")
        meta[name] = checksum(dest)
    (out/"review.srt").write_bytes(subtitles)
    return dict(audio_sha256=pcm, videos=meta)


def main():
    from tempfile import TemporaryDirectory
    from checkpoints import write
    from quality import PROFILES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quality", choices=("draft","standard"), default="standard")
    parser.add_argument("--body", action="store_true")
    parser.add_argument("--lips", action="store_true")
    parser.add_argument("--grip", action="store_true", help="Use existing trial, not a rejected fit.")
    parser.add_argument("--shirt", action="store_true", help="Use the local red shirt, SRT and WAV.")
    parser.add_argument("--refined", action="store_true", help="Use the validated Motion configuration.")
    parser.add_argument("--motion2", action="store_true", help="Compare Motion 1 and Motion 2.")
    parser.add_argument("--motion3", action="store_true", help="Compare Motion 2 and Motion 3.")
    parser.add_argument("--case", choices=("ear", "transfer", "bottle", "swipe", "minh"))

    args = parser.parse_args()
    minh = args.case == "minh"
    if minh and not args.motion3:
        parser.error("Cặp Minh chỉ dùng với --motion3.")
    if sum((args.refined, args.motion2, args.motion3)) > 1:
        parser.error("Chỉ chọn một trong --refined, --motion2 và --motion3.")
    if (args.refined or args.motion2 or args.motion3) and (args.body or args.lips or args.grip):
        parser.error("Không kết hợp cấu hình Motion với các cờ mô hình riêng.")
    if args.case and args.shirt:
        parser.error("Chỉ dùng một sản phẩm trong mỗi cặp.")
    if args.shirt:
        if args.grip:
            parser.error("Cảnh áo không nhấc vật. Dùng --shirt với --body hoặc --lips.")
        for name in ("voice.wav", "voice.srt", "source.png"):
            if not (ROOT/"output"/"pilot"/"shirt"/name).is_file():
                parser.error("Thiếu tệp output/pilot/shirt/" + name)
    if not (args.body or args.lips or args.grip or args.refined or args.motion2 or args.motion3):
        parser.error("Hãy chọn ít nhất một mô hình thử.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    baseline = dict(LINH_BODY_MODEL="base", LINH_LIP_MODEL="base", LINH_REACH_MODEL="best", LINH_KINETIC="0")
    baseline["LINH_ACTIONS"] = "0"
    trial = dict(baseline)
    for enabled, key in [(args.body,"LINH_BODY_MODEL"), (args.lips,"LINH_LIP_MODEL"),
                         (args.grip,"LINH_REACH_MODEL")]:
        if enabled:
            trial[key] = "trial"
    if args.motion2 or args.motion3:
        from launch import MOTION_MODELS
        baseline.update(MOTION_MODELS)
        trial.update(MOTION_MODELS, LINH_KINETIC="1")
        if args.motion3:
            baseline.update(LINH_KINETIC="1", LINH_ACTIONS="0")
            trial.update(LINH_ACTIONS="3")
    if args.refined:
        from launch import MOTION_MODELS
        trial.update(MOTION_MODELS)
    with TemporaryDirectory(prefix="Linh-models-") as tmp:
        work = Path(tmp)
        # Explicitly spawn a new process even on platforms that support fork.
        ctx = multiprocessing.get_context("spawn")
        def run(name, config, chunks=None):
            with ProcessPoolExecutor(1, mp_context=ctx) as pool:
                return pool.submit(render_one, work, name, config, args.quality, chunks, args.shirt, args.case).result()
        left, joints_a, lips_a, recorded = run("before", baseline)
        print("A", left["frames"], left["seconds"], flush=True)
        right, joints_b, lips_b, _ = run("trial", trial, recorded)
        print("B", right["frames"], right["seconds"], flush=True)
        check_pair(left, right, args.shirt, minh)
        if args.motion2 or args.motion3:
            if left["versions"]["kinetic"] != args.motion3 or not right["versions"]["kinetic"]:
                raise ValueError("Sai phiên bản Motion.")
            if args.motion3 and (left["versions"]["actions"] is not False or
                                 right["versions"]["actions"] is not True):
                raise ValueError("Không kích hoạt đúng Motion 3.")
            np.testing.assert_array_equal(lips_a,lips_b)
        if args.case and not minh:
            for report in (left,right):
                motion=report["motion_v3"]
                if args.case=="bottle":
                    if motion["grasp"]["kind"] not in ("beauty","bottle"):
                        raise ValueError("Chưa nhận diện tay cầm chai.")
                elif motion.get("phone_action",{}).get("action")!=args.case:
                    raise ValueError("Thiếu động tác điện thoại cần so sánh.")
        if (not minh and joints_a is None) or joints_b is None:
            raise ValueError("Thiếu chuyển động thân và cổ.")
        metrics = dict(before=left, trial=right, settings=trial,
                       joints_rad=None if minh else compare_tracks(joints_a, joints_b),
                       lips=compare_tracks(lips_a, lips_b))
        if args.motion3:
            metrics["baseline_settings"] = baseline
        metrics.update(exports(work, out, left["frames"], PROFILES[args.quality][0], args.shirt, minh))
        write(out/"checks.json", metrics)
    print(out)


if __name__ == "__main__":
    main()
