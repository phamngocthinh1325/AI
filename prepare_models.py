"""Download pinned model weights for local inference. No user data is sent."""

from hashlib import sha1, sha256
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import tempfile

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/fec14c5593f04daee96577858146fbe02efa85b3/vi/vi_VN/vais1000/medium/"
PORTRAIT = "https://huggingface.co/warmshao/FasterLivePortrait/resolve/eb937f4bec7186598df2d1f68e1ddbb488ae1de5/liveportrait_onnx/"
PORTRAIT_FILES = {
    "face_features.onnx": (PORTRAIT+"appearance_feature_extractor.onnx", 3355896, "d070afccca7f528ffb0ef5052b21588b42225a996661833f7bdede562d1ab921"),
    "face_pose.onnx": (PORTRAIT+"motion_extractor.onnx", 112648514, "219a46174297b2b411bb3c5dce48d3a8c8e07a9d82120a0da21f49f58b67fca6"),
    "face_lips.onnx": (PORTRAIT+"stitching_lip.onnx", 150609, "101d7025cafdc199b6108c4841c7cdee88451787b01d319a1374b3c78344bf72"),
    "face_eyes.onnx": (PORTRAIT+"stitching_eye.onnx", 580926, "b9a2086c4d757c9be71b9b290d020678406da6a33c6247252c4bb0aeeff48afc"),
    "face_decoder.onnx": (PORTRAIT+"warping_spade.onnx", 421233096, "b0e7a566db8fba690c23523bcd2faa4f0d13f05418db84a779397a851062ad69"),
}
MINH = ("https://huggingface.co/vnhellboy/vietnamese-piper-voices/resolve/"
        "df2a53e0b5c8039d17e642cc8d80fa03d59374b7/vits-piper-vi_VN-diemdam-medium/"
        "vi_VN-diemdam-medium")
MINH_FILES = {
    "minh.onnx": (MINH+".onnx",63516182,"821096ee1f6d424fd9d1a0ff83fd851637e5ff880e8aaf3c5b53be87269a6e26"),
    "minh.onnx.json": (MINH+".onnx.json",5033,"9e2439fb19b654d5e6288eeb872506f5ad3fbed3ee25d3ac9117b1ed449cf46d"),
}
FILES = {
    **MINH_FILES,
    **PORTRAIT_FILES,
    "depth.onnx": ("https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx", 27258801, "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"),
    "u2netp.onnx": ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx", 4574861, "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"),
    "image.onnx": (CLIP + "onnx/vision_model_quantized.onnx", 89117001, "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"),
    "text.onnx": (CLIP + "onnx/text_model_quantized.onnx", 64504507, "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a"),
    "tokenizer.json": (CLIP + "tokenizer.json", 2224119, "bc1f77d20440541dd073ebae6f6c401087c7d34e"),
    "vi.onnx": (PIPER + "vi_VN-vais1000-medium.onnx", 63221984, "0567643f67b8329a46b3f0b549befc58e1e7e21ef558677768068d23a41d8471"),
    "vi.onnx.json": (PIPER + "vi_VN-vais1000-medium.onnx.json", 6197, "69c398d741f9797dd41ed1f8c6a222d1dca912ef"),
    "VOICE_CARD.txt": (PIPER + "MODEL_CARD", 538, "f43ee8680e4a14a8f2b8967d9511c868ab0cdbb9"),
}


def verify(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    # The small files have Git blob IDs and the weights have LFS SHA-256 IDs.
    digest = sha256() if len(expected) == 64 else sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def download(name):
    url, size, expected = FILES[name]
    dest = MODELS / name
    if verify(dest, size, expected):
        return
    print("Downloading", name, flush=True)
    with tempfile.NamedTemporaryFile(dir=MODELS, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(url, timeout=90) as response, temp.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 512), b""):
                output.write(block)
                if output.tell() > size:
                    raise ValueError(name)
        if not verify(temp, size, expected):
            raise ValueError(f"Checksum mismatch: {name}")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    print("Verified", name, flush=True)


def check_local():
    """Interactive startup is offline. Installation is a separate explicit step."""
    missing = [name for name, (url, size, digest) in FILES.items()
               if name not in PORTRAIT_FILES and name not in MINH_FILES and not verify(MODELS/name, size, digest)]
    if missing:
        raise RuntimeError("Thiếu mô hình trên máy. Hãy chạy python prepare_models.py để cài đặt. "
                           + ", ".join(missing))
    for file in ("expressions.npz", "articulation.npz", "dialogue.npz", "head_geometry.npz"):
        if not (ROOT/"assets"/file).is_file():
            raise RuntimeError("Thiếu dữ liệu khuôn mặt trong assets/" + file)


def prepare(portrait=False, *, minh=False):
    MODELS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, [name for name in FILES
                                 if (portrait or name not in PORTRAIT_FILES)
                                 and (minh or name not in MINH_FILES)]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--minh", action="store_true",help="Include the optional male Vietnamese voice")
    prepare(minh=parser.parse_args().minh)
