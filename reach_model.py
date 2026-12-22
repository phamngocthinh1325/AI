"""Conditioned reach model. No training dependencies in the renderer."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
TYPES = ("bottle", "cup", "bar", "box", "dice", "plank")
POINTS = np.linspace(0., 1., 61)


def inputs(kind):
    t = POINTS
    return np.column_stack([t, np.sin(np.pi*t), np.cos(np.pi*t),
                            *[np.full_like(t, float(kind == label)) for label in TYPES]])


def infer(x, weights):
    w, b, v, offset = weights
    return np.tanh(x @ w + b) @ v + offset


def selected():
    return "base" if os.getenv("LINH_REACH_MODEL") == "base" else "best"


@lru_cache(maxsize=2)
def load(name):
    with np.load(ROOT/"assets"/("reach_"+name+".npz"), allow_pickle=False) as z:
        weights = tuple(z[k] for k in ("w","b","v","offset"))
        if not all(np.isfinite(a).all() for a in weights):
            raise ValueError("Trọng số cầm nắm không hợp lệ.")
        return weights


def trajectory(kind):
    curve = infer(inputs(kind), load(selected()))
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
