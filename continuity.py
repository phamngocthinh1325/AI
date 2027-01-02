"""Finite support, zero phase motion residuals. No per-render filter state."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

import numpy as np

MODEL=Path(__file__).with_name("assets")/"continuity.npz"
DIGEST="e8cbe9254bb965c2d0b9bd828706853d808051a8c2c5ec2e942917e6e2eb8aed"
GROUPS=("head","chest","neck","wrist")
RADIUS=6
# Maximum per-axis correction in radians, except wrist in arm lengths.
CAP=np.array([.009,.0045,.006,.008])


def enabled():
    return os.environ.get("LINH_CONTINUITY","1")!="0"


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as f:
            raw=f.read(8192)
        if len(raw)==8192 or sha256(raw).hexdigest()!=DIGEST:
            raise ValueError("checksum")
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            w=z["kernel"]
        if w.shape!=(len(GROUPS),RADIUS) or not np.isfinite(w).all():
            raise ValueError("shape")
        w.setflags(write=False)
        return w
    except (OSError,ValueError,KeyError) as exc:
        raise RuntimeError("Thiếu hoặc sai assets/continuity.npz. Khôi phục trọng số hoặc đặt LINH_CONTINUITY=0.") from exc


def descriptors(x):
    # Even pairs cancel constant velocity. Linear extrapolation avoids
    # artificially braking the movement at the limits of the recording.
    n=len(x)
    i=np.arange(n)[:,None]
    lag=np.arange(1,RADIUS+1)
    plus,minus=i+lag,i-lag
    future=x[plus.clip(0,n-1)]+np.maximum(0,plus-n+1)[...,None]*(x[-1]-x[-2])
    past=x[minus.clip(0,n-1)]+np.maximum(0,-minus)[...,None]*(x[0]-x[1])
    return .5*((future-x[:,None])+(past-x[:,None]))


def correct(x,group,kernel=None):
    x=np.asarray(x,dtype="f8")
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Quỹ đạo chuyển động không hợp lệ.")
    if len(x)<3:
        return x.copy()
    i=GROUPS.index(group)
    w=weights()[i] if kernel is None else kernel
    delta=np.einsum("tka,k->ta",descriptors(x),w)
    # Never smear an exact three-sample hold or an end point. Taper the
    # residual at the local range instead of injecting ringing in pauses.
    d=np.abs(np.diff(x,axis=0))
    radius=np.zeros_like(x)
    radius[1:-1]=np.maximum(d[1:],d[:-1])
    bound=np.minimum(CAP[i],radius)
    stable=x+np.clip(delta,-bound,bound)
    if kernel is None and residual_enabled():
        # Single projection onto the bounds below. Clipping every stage
        # independently would create a new cusp at direction reversals.
        predicted=stable+np.einsum("tka,k->ta",descriptors(stable),residual_weights()[i])
        return project_motion(x,stable,predicted,group)
    return stable


def sample_track(series,frame):
    """Cubic Hermite interpolation with a monotone limiter, in frame units."""
    frame=min(len(series)-1.,max(0.,frame))
    i=int(frame)
    u=frame-i
    if u<1.e-9:
        return series[i]
    a,b=series[i:i+2]
    slope=b-a
    def tangent(x,y):
        mask=(x*y)>0.
        return np.divide(2.*x*y,x+y,out=np.zeros_like(slope,dtype=float),where=mask)
    start=tangent(a-series[i-1],slope) if i else slope
    end=tangent(slope,series[i+2]-b) if i+2<len(series) else slope
    return a+u*(start+u*(3.*slope-2.*start-end+u*(start+end-2.*slope)))


def condition_secondary(samples):
    """Short anticipation windows. Keep blink, grip and mouth gates untouched."""
    for key,window in (("posture",[1,6,15,20,15,6,1]),("carry",[1,4,6,4,1]),
                       ("gaze",[1,6,1]),("affect",[1,4,6,4,1]),("warmth",[1,4,6,4,1])):
        x=np.asarray([item[key] for item in samples],dtype=float)
        h=len(window)//2
        values=np.pad(x.reshape(len(x),-1),((h,h),(0,0)),mode="edge")
        y=sum(weight*values[i:i+len(x)] for i,weight in enumerate(window))/sum(window)
        for item,value in zip(samples,y):
            item[key]=tuple(value) if x.ndim>1 else float(value[0])


def at(samples,outputs,frame):
    """Interpolate between cached frame poses at sub-frame shutter times."""
    t=float(np.clip(frame,0,len(samples)-1))
    nearest=round(t)
    if abs(t-nearest)<1e-8:
        return dict(samples[nearest]),outputs[nearest]
    left=max(0,int(t)-1)
    poses=samples[left:int(t)+3]
    result={}
    for key in poses[0]:
        seq=np.array([pose[key] for pose in poses],dtype=float)
        value=sample_track(seq,t-left)
        result[key]=tuple(value) if seq.ndim>1 else float(value)
    return result,sample_track(outputs,t)


RESIDUAL_DIGEST = "111898584066048dd046814b779380cce7366e2b77c4bf42243848f7098883b1"


def residual_enabled():
    return os.environ.get("LINH_CONTINUITY")=="residual"


@lru_cache(maxsize=1)
def residual_weights():
    path=MODEL.with_name("studio_residual.npz")
    try:
        with path.open("rb") as stream:
            raw=stream.read(8192)
        if sha256(raw).hexdigest()!=RESIDUAL_DIGEST:
            raise ValueError("digest")
        with np.load(BytesIO(raw),allow_pickle=False) as data:
            w=data["kernel"]
        if w.shape!=(len(GROUPS),RADIUS) or not np.isfinite(w).all():
            raise ValueError("shape")
        w.setflags(write=False)
        return w
    except (OSError,KeyError,ValueError) as exc:
        raise RuntimeError("Thiếu trọng số phụ hợp lệ. Đặt LINH_CONTINUITY=1 để dùng bản ổn định.") from exc


def project_motion(raw, stable, predicted, group):
    """Bounded proximal projection, with an axis-wise fallback to the old rig.

    Minimise deviation from the learned path plus squared third differences.
    The spectral norm of D3.T D3 is bounded by 64 for any track length.
    """
    if len(raw)<7:
        return stable.copy()
    index=GROUPS.index(group)
    strength=(.15,.17,.14,.11)[index]
    step=1./(1.+64.*strength)
    d=abs(np.diff(raw,axis=0))
    radius=np.zeros_like(raw)
    radius[1:-1]=np.minimum(CAP[index],np.maximum(d[1:],d[:-1]))
    low,high=raw-radius,raw+radius
    u=np.clip(predicted,low,high)
    for _ in range(12):
        third=strength*np.diff(u,n=3,axis=0)
        grad=u-predicted
        grad[:-3]-=third
        grad[1:-2]+=3*third
        grad[2:-1]-=3*third
        grad[3:]+=third
        u=np.clip(u-step*grad,low,high)
    def energy(x):
        return np.sum(np.diff(x,n=3,axis=0)**2,axis=0)
    spread=np.std(stable,axis=0)
    accept=(energy(u)<energy(stable)) & (abs(np.std(u,axis=0)-spread)<=.01*spread)
    return np.where(accept,u,stable)
