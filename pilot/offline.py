"""Isolated offline trial. No web server or changes to the legacy render modes.

The caller provides local references and approves a specific still (by SHA256)
before video generation. Files in this cache are candidates, never published
as completed jobs. Run with python -m pilot.offline --help.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from io import BytesIO
from math import ceil
import json
import os
import subprocess
import tempfile
import time

from PIL import Image

from checkpoints import atomic, checksum, read, write
from resources import check_ram, gpu

VRAM_GIB = 3.2
BASE = Path(__file__).resolve().parents[1]
IMAGE = ("flux-2-klein-4b-Q4_0.gguf", "klein-vae.safetensors", "Qwen3-4B-Q4_K_M.gguf")
VIDEO = ("Wan2.2-TI2V-5B-Q4_K_M.gguf", "wan2.2_vae.safetensors", "umt5-xxl-encoder-Q4_K_M.gguf")
NEGATIVE = ("distorted logo, extra limbs, duplicated products, broken hands, change of outfit, "
            "identity change, facial distortion, flicker, camera shake, watermark, subtitles, text overlay")


def image_size(path):
    with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
        if getattr(image, "is_animated", False) or image.width * image.height > 24_000_000:
            raise ValueError("Cần ảnh tĩnh tối đa 24 triệu điểm ảnh.")
        if min(image.size) < 64:
            raise ValueError("Ảnh quá nhỏ.")
        image.load()
        return image.size


@contextmanager
def gpu_slot(path):
    # Windows kernel releases this lock even when Python is killed.
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Đang có lượt thử dùng GPU. Thử lại sau.") from exc
        yield


def verify_clip(path, frames, size, fps=None):
    from pilot.retime import inspect
    return inspect(path, frames, size, fps)


def build(stage, refs, prompt, seed, size, frames, approved, *, negative=None, vram=VRAM_GIB, ram=1.6):
    if negative is not None and (stage != "motion" or not negative.strip() or
                                 len(negative)>450 or any(c in negative for c in "<>\x00")):
        raise ValueError("Kiểm tra lời nhắc loại trừ.")
    if not 1 <= vram <= 16 or not .5 <= ram <= 16:
        raise ValueError("Kiểm tra giới hạn bộ nhớ.")
    if stage not in ("still", "motion") or not prompt.strip() or len(prompt) > 2600:
        raise ValueError("Kiểm tra loại cảnh và mô tả.")
    if any(c in prompt for c in "<>\x00"):
        raise ValueError("Không dùng chỉ thị tải tài nguyên trong prompt.")
    if not 1 <= len(refs) <= 6:
        raise ValueError("Cần ảnh nhân vật và tối đa 5 ảnh sản phẩm.")
    if stage == "motion":
        if len(refs) != 1 or not approved or approved != checksum(refs[0]):
            raise ValueError("Cần duyệt đúng ảnh đầu cảnh trước khi chạy Wan.")
        if not 5 <= frames <= 121 or (frames-1) % 4:
            raise ValueError("Wan cần 4n + 1 khung, tối đa 121 khung cho một lần thử.")
    for ref in refs:
        image_size(ref)
    grid = 32 if stage == "motion" else 16
    if any(v % grid or not 128 <= v <= 1280 for v in size) or size[0] >= size[1]:
        raise ValueError("Kích thước thiếu căn lưới hoặc không phải khung dọc.")
    common = ["--backend", "cuda0", "--params-backend", "disk", "--max-vram", str(vram),
              "--max-ram", str(ram), "--attn-type", "flash", "--threads", "5",
              "--vae-tiling", "--vae-tile-overlap", "0.20", "--vae-tile-size", "128x128" if stage == "motion" else "256x256",
              "-W", str(size[0]), "-H", str(size[1]), "--sampling-method", "euler",
              "--disable-image-metadata", "-s", str(seed), "-p", prompt]
    if stage == "motion":
        return [*common, "-M", "vid_gen", "--cfg-scale", "5", "--steps", "20",
                "--flow-shift", "3", "--video-frames", str(frames), "--fps", "16",
                "--temporal-tiling", "--batched-cfg", "off", "-n", negative or NEGATIVE]
    return [*common, "--steps", "4", "--cfg-scale", "1.0"]


def run(stage, refs, prompt, seed, size, frames, approved, models, cache, *,
        negative=None, vram=VRAM_GIB, ram=1.6, minutes=45):
    refs = [p.resolve(strict=True) for p in refs]
    models = models.resolve(strict=True)
    if not .1 <= minutes <= 45:
        raise ValueError("Ngân sách thời gian không hợp lệ.")
    args = build(stage, refs, prompt, seed, size, frames, approved,
                 negative=negative, vram=vram, ram=ram)
    motion = stage == "motion"
    weights = [models / name for name in (VIDEO if motion else IMAGE)]
    exe = models / "cuda" / "sd-cli.exe"
    for required in (exe, *weights):
        if not required.is_file():
            raise FileNotFoundError(f"Thiếu tệp cục bộ {required.name}")
    cfg = dict(stage=stage, args=args, refs=list(map(checksum, refs)), models={
        p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in [exe, *weights]})
    if motion and cfg["refs"] != [approved]:
        raise ValueError("Ảnh đầu cảnh đã đổi sau khi duyệt.")
    key = sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (key + (".avi" if motion else ".png"))
    manifest = out.with_suffix(".json")
    # A different output cache must not bypass the single GPU limit.
    with gpu_slot(models / "pilot.lock"):
        if out.is_file() and manifest.is_file():
            try:
                meta = read(manifest)
                if meta["config"] == cfg and meta["sha256"] == checksum(out):
                    if motion:
                        verify_clip(out, frames, size, 16)
                    return out, meta, True
            except (KeyError, ValueError, OSError):
                pass
        check_ram()
        device = gpu()
        if not device or "free_vram_mb" not in device:
            raise RuntimeError("Chưa đọc được VRAM của GPU NVIDIA. Kiểm tra nvidia-smi.")
        required_mb = ceil(vram * 1024)
        if device["free_vram_mb"] < required_mb:
            raise RuntimeError(f"GPU còn dưới {required_mb} MiB trống. Tạm dừng trước khi nạp model.")
        started = time.monotonic()
        with tempfile.TemporaryDirectory(dir=cache) as td:
            folder = Path(td)
            result = folder / ("candidate" + out.suffix)
            cmd = [str(exe), "--diffusion-model", str(weights[0]), "--vae", str(weights[1]),
                   "--t5xxl" if motion else "--llm", str(weights[2]), *args]
            for i, ref in enumerate(refs):
                local = folder / f"ref{i}.png"
                # Validate exactly the immutable bytes decoded for sd-cli.
                with ref.open("rb") as source:
                    raw = source.read(32 * 1024 * 1024 + 1)
                if len(raw) > 32 * 1024 * 1024:
                    raise ValueError("Mỗi ảnh tham chiếu tối đa 32 MiB.")
                if sha256(raw).hexdigest() != cfg["refs"][i]:
                    raise ValueError("Ảnh tham chiếu đã đổi trước khi dựng.")
                with Image.open(BytesIO(raw)) as im:
                    im.convert("RGB").save(local)
                cmd.extend(["-i" if motion else "-r", local.name])
            cmd.extend(["-o", result.name])
            log = cache / (key + ".log")
            with log.open("wb") as target:
                subprocess.run(cmd, shell=False, cwd=folder, stdout=target, stderr=subprocess.STDOUT,
                               timeout=min(minutes * 60, 2700 if motion else 450), check=True)
            if motion:
                verify_clip(result, frames, size, 16)
            elif image_size(result) != size:
                raise ValueError("Ảnh xuất không đúng kích thước.")
            if list(map(checksum, refs)) != cfg["refs"]:
                raise ValueError("Ảnh tham chiếu đã đổi khi đang dựng.")
            atomic(out, lambda handle: handle.write(result.read_bytes()))
            meta = dict(config=cfg, sha256=checksum(out), api_cost_usd=0,
                        state="awaiting_review", elapsed_s=round(time.monotonic()-started, 2))
            write(manifest, meta)
            return out, meta, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("still", "motion"))
    parser.add_argument("--ref", type=Path, action="append", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--approved", help="SHA256 của keyframe đã xem và duyệt")
    parser.add_argument("--seed", type=int, default=5497)
    parser.add_argument("--frames", type=int, default=65)
    parser.add_argument("--size", type=int, nargs=2)
    parser.add_argument("--models", type=Path, default=BASE / "models" / "generative")
    parser.add_argument("--cache", type=Path, default=BASE / "output" / "pilot" / "cache")
    a = parser.parse_args()
    size = tuple(a.size or ((288, 512) if a.stage == "motion" else (432, 768)))
    out, meta, reused = run(a.stage, a.ref, a.prompt, a.seed, size, a.frames, a.approved,
                            a.models, a.cache)
    print(out, meta["sha256"], "cache" if reused else meta["elapsed_s"], meta["state"])


if __name__ == "__main__":
    main()
