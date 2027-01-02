"""Causal hair bending distilled from a four-link model. No video or identity data."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("assets")/"hair_bend.npz"
DIGEST = "3fd53259c6fa34dec73b676af96a669d3c032b54bbd481d465753d1a4806188f"
STEP = .57  # link length in mouth widths
HISTORY = 24
GRAVITY = 9.81/.05  # assumed scale for virtual portraits


def enabled():
    return os.getenv("LINH_HAIR", "chain") == "chain"


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as f:
            raw = f.read(8192)
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected hair model")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            w = data["kernel"]
        if w.shape != (HISTORY*2, 4) or not np.isfinite(w).all():
            raise ValueError("Invalid hair weights")
        w.flags.writeable = False
        return w
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số tóc. Khôi phục assets/hair_bend.npz "
                           "hoặc đặt LINH_HAIR=legacy rồi khởi động lại.") from exc


def drivers(head, joints, carry):
    """30 Hz. Project both roots, including opposite motion during yaw."""
    roll = head[:,2] + .51*joints[:,2] + .49*joints[:,5]
    yaw = head[:,1] + .5*joints[:,4]
    dx = carry - .91*np.sin(head[:,2]) - 1.22*joints[:,2] - .94*joints[:,5]
    lateral = 1.53*(np.cos(yaw)*np.cos(roll)-1.)
    roots = dx[:,None] + lateral[:,None]*np.array([-1., 1.])
    a = np.diff(roots, n=2, axis=0, prepend=np.repeat(roots[:1], 2, axis=0))
    force = np.clip(-a*(900./GRAVITY), -.38, .38)
    return np.stack((np.broadcast_to(roll[:,None], force.shape), force), axis=2)


def features(x):
    # No motion between takes or look-ahead into an interrupted render.
    past = np.maximum(np.arange(len(x))[:,None]-np.arange(HISTORY), 0)
    return x[past].transpose(0,2,1,3).reshape(len(x), 2, HISTORY*2)


def infer(x, kernel):
    angles = (features(x) @ kernel).clip(-.24, .24)
    # Bound the excursion away from the static root on sharp input changes.
    return x[:,:,:1]+np.clip(angles-x[:,:,:1], -.19, .19)


def offsets(head, joints, carry):
    return infer(drivers(head, joints, carry), weights()) - head[:,None,2:3]
