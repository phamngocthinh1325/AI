"""Flat-object approach learned on human reaches. No stroke or ear labels.

See pilot/train_phone_reach.py and assets/GRASP_LICENSE.txt. Only the new
phone actions consume this head; the six original grasp families are untouched.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import comb, isfinite
from pathlib import Path

import numpy as np

from reach_model import POINTS, infer, inputs

ASSET = Path(__file__).resolve().parent / "assets" / "phone_reach.npz"
SHA256 = "71324f0ebb92fff8547dbf9fb908cf382081ef1de6bc2f3730feaf424da72b6f"
SHARED = ASSET.with_name("phone_reach_shared.npz")
SHARED_SHA256 = "f7b6d5011a3d71fafb701f3eb0ef3287a74941745c306e9ad38906e96e82bcfa"
FINGERS = ASSET.with_name("phone_fingers.npz")
FINGER_SHA256 = "95d4279fbbb1e8dd9e52079425d79eb7cc9188791d641260ec59420f68f60421"
MOTION = ASSET.with_name("phone_motion.npz")
MOTION_SHA256 = "fe905079dacae1bf7d9264030a9b4a00792bcc4bb7a6f84156b6d72a0f2226f0"
KEYS = ("w", "b", "v", "offset")
SHAPES = ((9, 40), (40,), (40, 6), (6,))
_ORDER = np.arange(len(POINTS))
_COEFF = np.array([comb(60, int(k)) for k in _ORDER], dtype=float)


def basis(t):
    """Degree-60 Bernstein basis shared by training and real-time inference."""
    return _COEFF * t**_ORDER * (1.-t)**_ORDER[::-1]


def controls(weights):
    if len(weights) != len(SHAPES) or any(
            w.shape != shape or not np.isfinite(w).all() for w, shape in zip(weights, SHAPES)):
        raise ValueError("Sai kích thước hoặc giá trị trọng số chuyển động điện thoại.")
    curve = infer(inputs("plank"), weights)
    progress = np.maximum.accumulate(curve[:, :2], axis=0)
    span = progress[-1]-progress[0]
    if not np.isfinite(curve).all() or np.min(span) < .65:
        raise ValueError("Tầm với điện thoại không đủ để chạm vào sản phẩm.")
    curve[:, :2] = (progress-progress[0])/span
    curve[:, 2:] -= curve[-1, 2:].copy()
    # Triple end knots give zero velocity and acceleration at rest and
    # contact. A monotone control polygon keeps both progress values monotone.
    curve[:3] = curve[0]
    curve[-3:] = curve[-1]
    return curve.clip(-1., 1.)


def read(path, digest=SHA256):
    try:
        with path.open("rb") as stream:
            raw = stream.read(65536)
        if len(raw) == 65536 or sha256(raw).hexdigest() != digest:
            raise ValueError("Sai mã kiểm tra.")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            return controls(tuple(z[k] for k in KEYS))
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError("Thiếu hoặc sai trọng số tiếp cận điện thoại.") from exc


@lru_cache(maxsize=4)
def _curve(shared, fingers, motion=False):
    if motion:
        result = read(MOTION, MOTION_SHA256)
    elif fingers:
        result = read(FINGERS, FINGER_SHA256)
    else:
        result = read(SHARED, SHARED_SHA256) if shared else read(ASSET)
    result.flags.writeable = False
    return result


@lru_cache(maxsize=512)
def phase(t, *, shared=False, fingers=False, motion=False):
    """Return palm and wrist progress, then 4 aperture offsets in 5 cm units."""
    t = float(t)
    if not isfinite(t):
        raise ValueError("Mốc thời gian không hợp lệ.")
    out = basis(min(1., max(0., t))) @ _curve(shared, fingers, motion)
    return tuple(map(float, out.clip(-1., 1.)))
