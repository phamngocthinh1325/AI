"""Opt-in action clocks for Motion 3. Measured head progress is learned separately."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
import os

import numpy as np

MODEL=Path(__file__).with_name("assets")/"turn_timing.npz"
DIGEST="dda1c53f8919e3aea78fae54cbd1b6ef1835a2f8dcacb86e4d9cd40baface5b3"
DEGREE=12
POWERS=np.arange(DEGREE+1)
BINOM=np.array([comb(DEGREE,int(i)) for i in POWERS])
# Elevate the quintic reference exactly. The first and last three
# controls remain fixed to enforce zero speed and acceleration.
PRIOR=np.array([sum(comb(5,i)*comb(DEGREE-5,j-i) for i in range(3,6)
                    if 0<=j-i<=DEGREE-5)/comb(DEGREE,j) for j in range(DEGREE+1)])


def enabled():
    return os.getenv("LINH_ACTIONS")=="3"


def basis(u):
    u=np.asarray(u,float).clip(0.,1.)[...,None]
    return BINOM*u**POWERS*(1.-u)**POWERS[::-1]


def features(axis,duration,extent):
    return np.array([1., (duration-.65)/.55, axis==0, axis==1,
                     (abs(extent)-.19)/.24, np.sign(extent) if axis==0 else 0.])


def controls(x,w):
    delta=x@w
    points=np.broadcast_to(PRIOR,delta.shape[:-1]+PRIOR.shape).copy()
    points[...,3:-3]+=delta
    return np.maximum.accumulate(points.clip(0.,1.),axis=-1)


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as f:
            raw=f.read(8192)
        if sha256(raw).hexdigest()!=DIGEST or len(raw)==8192:
            raise ValueError("Digest")
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            w=z["weights"]
        if w.shape!=(6,7) or not np.isfinite(w).all():
            raise ValueError("Invalid timing matrix")
        return w
    except (OSError,KeyError,ValueError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số nhịp đầu turn_timing.npz.") from exc


def retime(head):
    """Retime whole turns at 30 Hz. Keep extrema, rests and unsupported moves."""
    out=np.array(head,dtype=float,copy=True)
    for axis,x in enumerate(np.asarray(head).T):
        slopes=np.sign(np.diff(x))
        # Split at both ends of a rest so a stationary segment stays still.
        knots=np.r_[0,np.flatnonzero(np.diff(slopes))+1,len(x)-1]
        for a,b in zip(knots,knots[1:]):
            n=b-a
            span=x[b]-x[a]
            if not 8<=n<=39 or not .045<=abs(span)<=.72:
                continue
            p=controls(features(axis,n/30.,span),weights())
            target=x[a]+span*(basis(np.arange(1,n)/n)@p)
            # Retain acoustic micro-timing. Bound the contribution if
            # the candidate would increase the largest per-frame change.
            peak=np.max(abs(np.diff(x[a:b+1])))
            for mix in (.65,.40,.20):
                y=x[a+1:b]+mix*(target-x[a+1:b])
                if np.max(abs(np.diff(np.r_[x[a],y,x[b]])))<=1.04*peak:
                    out[a+1:b,axis]=y
                    break
    return out
