"""Timing of a single, already planned forearm excursion at the presenter desk."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
import numpy as np

MODEL = Path(__file__).with_name("assets") / "forearm.npz"
DIGEST = "80529cdbed8761bcd07407417b2c9e85a8938b1e3550c2721bd159ffa0ba1a1c"
DEGREE = 10
BINOMIAL = np.array([comb(DEGREE,i) for i in range(DEGREE+1)])
# The degree-elevated minimum-jerk baseline is an exact neutral prior.
REST = np.array([sum(comb(5,i)*comb(5,k-i) for i in range(3,6) if 0<=k-i<=5)
                 / comb(DEGREE,k) for k in range(DEGREE+1)])


def basis(time):
    t = np.asarray(time, float).clip(0.,1.)[...,None]
    power = np.arange(DEGREE+1)
    return BINOMIAL*t**power*(1.-t)**(DEGREE-power)


def condition(direction, duration, span):
    return np.array([1.,direction,(duration-.68)/.5,(span-.65)/.55])


def polygon(x, weights):
    # Only interior control points are learnable. Clamp slopes through a
    # monotone control polygon and retain zero speed at both endpoints.
    correction = np.asarray(x) @ weights
    points = np.broadcast_to(REST,correction.shape[:-1]+REST.shape).copy()
    points[...,2:-2] += correction
    return np.maximum.accumulate(points.clip(0.,1.),axis=-1)


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as f:
            raw=f.read(8192)
        if len(raw)==8192 or sha256(raw).hexdigest()!=DIGEST:
            raise ValueError("Unexpected forearm model")
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            w=z["weights"]
        if w.shape != (4,7) or not np.isfinite(w).all():
            raise ValueError("Invalid shape")
        return w
    except (KeyError,OSError,ValueError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số nâng tay assets/forearm.npz.") from exc


def timing(t, start, end, up, span):
    duration=end-start
    if not .22<=duration<=1.42 or not .2<=span<=1.95:
        raise ValueError("Động tác nằm ngoài phạm vi đã hiệu chỉnh.")
    x=condition(1. if up else -1.,duration,span)
    return basis((np.asarray(t)-start)/duration) @ polygon(x,weights())


def relaxed_track(times, beats, listening=()):
    """Schedule a raised open palm only for a phrase with a clear purpose.

    The speaker's intent sets the peaks. The CMU fit supplies progression
    between those anchors. Neither dataset nor model identifies the words.
    """
    raised=np.zeros(len(times))
    for beat in beats:
        if beat.intent not in ("return", "introduce", "detail"):
            continue
        at=beat.time
        rise=.63 if beat.intent!="return" else .79
        fall=.82 if beat.intent!="return" else .69
        stop=max(at+.10,beat.end-.06)
        i,j=np.searchsorted(times,(at-rise,stop+fall))
        t=times[i:j]
        weight=min(1.,.24+beat.strength)
        a=timing(t,at-rise,at,True,.34)
        b=timing(t,stop,stop+fall,False,.34)
        # Blend overlap without a maximum's abrupt change in slope.
        raised[i:j]+=(1.-raised[i:j])*weight*(a-b)
    for at in listening:
        i,j=np.searchsorted(times,(at-.75,at+2.68))
        t=times[i:j]
        raised[i:j]*=1.-timing(t,at-.75,at,False,.34)+timing(t,at+1.93,at+2.68,True,.34)
    return np.clip(1.-raised,0.,1.)
