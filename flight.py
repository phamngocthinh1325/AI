"""Velocity profiles for point-to-point wrist motion, on normalized time."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
import numpy as np

MODEL = Path(__file__).resolve().parent/"assets"/"flight.npz"
SHA256 = "344a6a8f6a6ee8848b3d1a0d5fc9d4c00c3eb79d7d5b38b8b1baf926e25d6732"
DEGREE = 12
POWERS = np.arange(DEGREE+1)
COEFF = np.array([comb(DEGREE,k) for k in POWERS])
# Elevate the quintic minimum-jerk trajectory to the same Bernstein degree.
PRIOR = np.array([sum(comb(5,j)*comb(DEGREE-5,i-j) for j in (3,4,5)
                      if 0<=i-j<=DEGREE-5)/comb(DEGREE,i) for i in POWERS])


def basis(u):
    t = np.clip(np.asarray(u,dtype=float),0.,1.)[...,None]
    return COEFF*t**POWERS*(1.-t)**POWERS[::-1]


def features(duration):
    x = (np.clip(duration,8./30.,1.)-.5)/.4
    return np.stack((np.ones_like(x),x,x*x),axis=-1)


def polygon(duration, weights):
    # Monotone polygon bounds speed direction analytically. Three equal
    # endpoint knots enforce zero velocity and acceleration at contact.
    delta = features(duration) @ weights
    y = np.broadcast_to(PRIOR,delta.shape[:-1]+PRIOR.shape).copy()
    y[...,3:-3] += delta
    return np.maximum.accumulate(y.clip(0.,1.),axis=-1)


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as f:
            raw=f.read(8192)
        if len(raw)==8192 or sha256(raw).hexdigest()!=SHA256:
            raise ValueError("Weight mismatch")
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            w=z["weights"]
        if w.shape!=(3,7) or not np.isfinite(w).all():
            raise ValueError("Invalid profile")
        w.flags.writeable=False
        return w
    except (ValueError,KeyError,OSError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số chuyển động cổ tay assets/flight.npz.") from exc


def progress(u, duration):
    """Scalar or vector of elapsed fractions. Duration is in seconds."""
    if not np.isfinite(duration) or duration<=0 or not np.isfinite(u).all():
        raise ValueError("Mốc di chuyển cổ tay không hợp lệ.")
    result = np.clip(basis(u) @ polygon(float(duration),weights()),0.,1.)
    return float(result) if result.ndim==0 else result
