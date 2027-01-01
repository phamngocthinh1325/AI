"""Conditioned reach model. No training dependencies in the renderer."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
TYPES = ("bottle", "cup", "bar", "box", "dice", "plank")
POINTS = np.linspace(0., 1., 61)
# Offline residual on reach_best, trained by pilot.train_aperture.
# Only this evaluated candidate is enabled. See assets/GRASP_LICENSE.txt.
ADAPTIVE_SHA256 = "85140fcda3ebf5dba55fad110dc0082396639be483e0620a5049fc87cfc873ba"
TRIAL_SHA256 = "eb9d23879d3e85280e24ce18551a02141029dd9449b365761a8c9cef1df457b9"


def inputs(kind):
    t = POINTS
    return np.column_stack([t, np.sin(np.pi*t), np.cos(np.pi*t),
                            *[np.full_like(t, float(kind == label)) for label in TYPES]])


def infer(x, weights):
    w, b, v, offset = weights
    return np.tanh(x @ w + b) @ v + offset


def selected():
    # A process setting: pickup, filming and the journal cache tracks or versions.
    name = os.getenv("LINH_REACH_MODEL")
    return name if name in ("base", "trial", "adaptive") else "best"


def _trial_source(path, digest):
    # Check the exact bytes we decode, including when a valid but different
    # NPZ was copied accidentally. Do not silently use the pad preset instead.
    try:
        with path.open("rb") as handle:
            data = handle.read(64 * 1024)
        if len(data) == 64 * 1024 or sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected reach trial checksum")
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Thiếu hoặc sai tệp assets/{path.name}. Khôi phục đúng tệp hoặc "
            "đặt LINH_REACH_MODEL=best rồi khởi động lại Linh Studio."
        ) from exc
    return BytesIO(data)


@lru_cache(maxsize=4)
def load(name):
    path = ROOT / "assets" / ("reach_" + name + ".npz")
    digest = {"trial": TRIAL_SHA256, "adaptive": ADAPTIVE_SHA256}.get(name)
    source = _trial_source(path, digest) if digest else path
    with np.load(source, allow_pickle=False) as z:
        weights = tuple(z[k] for k in ("w", "b", "v", "offset"))
        if not all(np.isfinite(a).all() for a in weights):
            raise ValueError("Trọng số cầm nắm không hợp lệ.")
        return weights


def trajectory(kind):
    name = selected()
    # Only the two families which passed the locked regression use the adapter.
    if name == "adaptive" and kind not in ("bottle", "box"):
        name = "best"
    curve = infer(inputs(kind), load(name))
    if curve.shape != (61, 6) or not np.isfinite(curve).all():
        raise ValueError("Dữ liệu chuyển động không hợp lệ.")
    # Anchor the measured approach to both endpoints and suppress reversals.
    for j in range(2):
        u = np.maximum.accumulate(curve[:, j])
        if u[-1]-u[0] < .65:
            raise ValueError("Tầm với không đủ để chạm sản phẩm.")
        curve[:, j] = (u-u[0])/(u[-1]-u[0])
    # Aperture residuals (units of 5cm) are applied to individual finger joints.
    curve[:, 2:] -= curve[-1, 2:].copy()
    return curve.clip(-1., 1.)
