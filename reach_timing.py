"""Optional duration calibration, only for planned reaches and the ear pad."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import numpy as np
from reach_model import ROOT, POINTS, inputs, load

KINDS = ("bottle","box","bar","cup")
MODEL = ROOT/"assets"/"reach_timing.npz"
DIGEST = "61014992bacdfb3958bba335d2ffd9da8efb97196840c2490dab093a9e76be53"


def basis(kind):
    # Freeze the deployed feature layer. Subtract the endpoint chord to
    # preserve exact start and end contact independent of the residual.
    w,b,_,_=load("best")
    h=np.tanh(inputs(kind)@w+b)
    x=h-h[:1]-POINTS[:,None]*(h[-1:]-h[:1])
    x[[0,-1]]=0.
    return x


def shift(kind, source, weights):
    result=source.copy()
    result[:,:2]+=basis(kind)@weights
    if (not np.isfinite(result).all() or np.min(np.diff(result[:,:2],axis=0)) < -1.e-10
            or abs(result[:,:2]).max()>1.0000000001):
        raise ValueError("Quỹ đạo tiếp cận không hợp lệ.")
    return result


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as stream:
            raw=stream.read(16384)
        if len(raw)==16384 or sha256(raw).hexdigest()!=DIGEST:
            raise ValueError("Wrong reach model")
        with np.load(BytesIO(raw),allow_pickle=False) as data:
            w=data["weights"]
            if w.shape!=(len(KINDS),40,2) or not np.isfinite(w).all():
                raise ValueError("Wrong reach weights")
            return w
    except (KeyError, OSError, ValueError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số assets/reach_timing.npz.") from exc


def adapt(kind, source):
    if kind not in KINDS:
        return source
    beta=weights()[KINDS.index(kind)]
    return shift(kind,source,beta) if np.any(beta) else source