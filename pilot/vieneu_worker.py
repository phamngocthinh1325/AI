"""Standalone CPU worker for the Linh Studio offline voice pilot.

Call in a fresh Python process. --root contains the local packages/ and cache/
directories prepared for VieNeu 3.9.0. --lines is a UTF-8 JSON array of four
review sentences. The destination is a new folder, published only on success.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import wave

RATE = 48000
MODEL = "pnnbao-ump/VieNeu-TTS-v3-Turbo"


def offline_guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Không cho phép kết nối mạng trong lúc tạo giọng.")


def prepare(root):
    sys.addaudithook(offline_guard)
    root = root.resolve(strict=True)
    if (root / "packages").is_dir():
        sys.path.insert(0, str(root / "packages"))
    hub = root / "cache" / "hub"
    for name in (MODEL, "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"):
        if not (hub / ("models--" + name.replace("/", "--")) / "snapshots").is_dir():
            raise FileNotFoundError(f"Thiếu trọng số ngoại tuyến {name}.")
    os.environ.update(
        HF_HOME=str(hub.parent), HF_HUB_CACHE=str(hub), HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    from vieneu import Vieneu
    model = Vieneu(mode="v3turbo", backend="onnx", device="cpu",
                   precision="int8", threads=3, max_batch_size=1)
    if model.sample_rate != RATE:
        raise ValueError("Cần bộ đọc VieNeu Turbo 48 kHz.")
    return model


def render_line(model, text, voice, seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    samples = np.asarray(model.infer(text, voice=voice, temperature=0.8),
                         dtype=np.float32).ravel()
    if not 0.3 * RATE < len(samples) < 60 * RATE or not np.isfinite(samples).all():
        raise ValueError("Định dạng âm thanh trả về không hợp lệ.")
    peak = float(np.abs(samples).max())
    if peak < 0.005 or np.mean(samples ** 2) < 1e-6:
        raise ValueError("Không có tín hiệu tiếng nói rõ.")
    if (np.abs(samples) >= 0.999).mean() > 0.001:
        raise ValueError("Giọng bị cắt đỉnh.")
    return np.rint(samples * (32767 * min(1.0, 0.88 / peak))).astype("<i2").tobytes()


def clock(sample):
    seconds, ms = divmod((sample * 1000 + RATE // 2) // RATE, 1000)
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours:02}:{minutes:02}:{seconds%60:02},{ms:03}"


def wav(path, samples):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes(samples)


def pilot(model, lines, voice, out, seed=46):
    if voice not in {item[1] for item in model.list_preset_voices()}:
        raise ValueError("Chọn giọng có sẵn trong VieNeu.")
    if (not isinstance(lines, list) or len(lines) != 4
            or not all(isinstance(s, str) and 1 <= len(s.strip()) <= 300
                       and s.isprintable() for s in lines)):
        raise ValueError("Cần bốn câu thoại, mỗi câu từ 1 đến 300 ký tự.")
    if out.exists():
        raise FileExistsError("Chọn thư mục mới để giữ nguyên kết quả trước.")
    clips = []
    cues = []
    scenes = []
    offset = 0
    for i, text in enumerate(lines, 1):
        started = time.monotonic()
        line_seed = seed + i
        pcm = render_line(model, text, voice, line_seed)
        count = len(pcm) // 2
        end = offset + count
        print(i, count / RATE, "s", text, flush=True)
        if not 3 * RATE <= count <= 5 * RATE:
            raise ValueError(f"Kiểm tra độ dài câu {i}, cần 3–5 giây.")
        cues.append(f"{i}\n{clock(offset)} --> {clock(end)}\n{text}\n\n")
        scenes.append(dict(id=i, line=text, start=offset / RATE, end=end / RATE,
                           samples=count, seed=line_seed,
                           elapsed_seconds=round(time.monotonic() - started, 3)))
        clips.append(pcm)
        offset = end
    if not 15 * RATE <= offset <= 20 * RATE:
        raise ValueError("Cần điều chỉnh lời để đủ 15–20 giây.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        audio = stage / "voice.wav"
        wav(audio, b"".join(clips))
        for i, clip in enumerate(clips, 1):
            wav(stage / f"scene{i}.wav", clip)
        (stage / "voice.srt").write_text("".join(cues), encoding="utf-8", newline="\n")
        info = dict(voice=voice, model=MODEL, device="cpu", format="ONNX INT8", rate=RATE,
                    duration=offset / RATE, scenes=scenes, api_cost_usd=0,
                    sha256=hashlib.sha256(audio.read_bytes()).hexdigest())
        (stage / "voice.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
        stage.rename(out)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice", default="Đoan Trang")
    parser.add_argument("--seed", type=int, default=46)
    args = parser.parse_args()
    data = json.loads(args.lines.read_text(encoding="utf-8-sig"))
    result = pilot(prepare(args.root), data, args.voice, args.out, args.seed)
    print("Thời lượng", result["duration"], "giây")
