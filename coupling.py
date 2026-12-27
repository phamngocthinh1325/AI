"""Offline upper-body coupling. Runtime inputs are in radians at video rate."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import numpy as np

MODEL=Path(__file__).with_name("assets")/"coupling.npz"
TRIAL=MODEL.with_name("coupling_trial.npz")
TRIAL_SHA256="c783485f5e498580e81371982021df328950a47f06e31554d5dd6419c14c17e5"
OFFSETS=(-10,-5,-2,0,2,5,10)


def features(signal):
    ids=np.arange(len(signal))
    return np.concatenate([signal[np.clip(ids+offset,0,len(ids)-1)] for offset in OFFSETS],1)


def selected():
    return "trial" if os.getenv("LINH_BODY_MODEL") == "trial" else "base"


def _trial_source():
    # Verify the same bytes we decode, before opening the archive.
    try:
        with TRIAL.open("rb") as handle:
            raw = handle.read(16384)
        if len(raw) == 16384 or sha256(raw).hexdigest() != TRIAL_SHA256:
            raise ValueError("Unexpected coupling trial checksum")
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            "Thiếu hoặc sai tệp assets/coupling_trial.npz. Hãy khôi phục đúng tệp "
            "hoặc đặt LINH_BODY_MODEL=base và khởi động lại Linh Studio."
        ) from exc
    return BytesIO(raw)


@lru_cache(maxsize=2)
def weights(name=None):
    if (name or selected()) == "trial":
        source = _trial_source()
    else:
        if not MODEL.is_file():
            raise RuntimeError("Thiếu assets/coupling.npz. Hãy khôi phục mô hình chuyển động từ dự án.")
        source = MODEL
    with np.load(source,allow_pickle=False) as z:
        matrix=z["matrix"]
        if matrix.shape!=(len(OFFSETS)*5,6) or not np.isfinite(matrix).all():
            raise RuntimeError("Dữ liệu chuyển động cổ và vai không hợp lệ.")
        return matrix


def follow(head,arms):
    """Predict chest and lower-neck rotations. Taper mesh motion near its limits."""
    signal=np.column_stack((head,arms))
    y=features(signal)@weights(selected())
    limits=np.array([.074,.092,.072,.122,.139,.13])
    return limits*np.tanh(y/limits)


def spring(target,hz,damping=.82):
    # Four substeps per frame. A ponytail, bun and dangling earring have
    # different moments of inertia. Filter absolute motion before subtraction.
    omega=2.*np.pi*hz
    position=np.array(target[0],float)
    velocity=np.zeros_like(position)
    samples=[]
    for goal in target:
        for _ in range(4):
            accel=omega**2*(goal-position)-2.*omega*damping*velocity
            velocity+=accel/120.
            position+=velocity/120.
        samples.append(position.copy())
    return np.asarray(samples)



class Follow:
    """One continuous track and its inertial response, shared across all angles."""
    def __init__(self,performance,expressions,fps=30):
        self.rate=fps
        self.samples=[performance.sample(i/fps,ex) for i,ex in enumerate(expressions)]
        self.attachments=[]
        # Retarget the learned response at its native 30 fps.
        t=np.arange(len(self.samples))/fps
        base=np.arange(0,len(self.samples)/fps,1/30)
        def convert(values,at,source):
            return np.column_stack([np.interp(at,source,x) for x in np.array(values).T])
        head=convert([item["turn"] for item in self.samples],base,t)
        lift=convert([[.37*item["hand"][0],.08*item["beat"]] for item in self.samples],base,t)
        joint=follow(head,lift)
        # Keep the bun near the crown. Loose strands trail longer and
        # earrings act like small pendulums at the base of each ear.
        slopes=np.column_stack((head[:,2]+.22*head[:,1],head[:,0],head[:,1]))
        bun=spring(slopes,3.7,.80)-slopes
        hair=spring(slopes,2.65,.70)-slopes
        drop=spring(slopes,3.35,.46)-slopes
        secondary=np.column_stack((bun[:,0],bun[:,1],hair[:,0]+.43*hair[:,2],drop[:,0]))
        self.outputs=convert(np.column_stack((joint,secondary)),t,base)

    def sample(self,time):
        i=int(np.clip(round(time*self.rate),0,len(self.samples)-1))
        pose=dict(self.samples[i])
        joint=self.outputs[i]
        pose.update(chest=tuple(joint[:3]),cervical=tuple(joint[3:6]),lag=tuple(joint[6:]))
        return pose
