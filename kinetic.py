"""Motion 2. Retarget a learned joint trajectory to speech and carry anchors."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import numpy as np

MODEL = Path(__file__).with_name("assets")/"kinetic.npz"
SHA = "c47aaf3650793e5833e5a39e3aa92cc5a590ca70e1a5642ddae712bcc7b2c557"
DIM, STEP, LENGTH = 9, 6, 19
ANCHORS = np.arange(0, LENGTH, STEP)


def enabled():
    return os.getenv("LINH_KINETIC") == "1"


@lru_cache(maxsize=1)
def decoder():
    try:
        with MODEL.open("rb") as f:
            raw = f.read(65536)
        if len(raw) == 65536 or sha256(raw).hexdigest() != SHA:
            raise ValueError("Model mismatch")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            w = z["decoder"]
        if w.shape != (len(ANCHORS)*DIM, LENGTH*DIM) or not np.isfinite(w).all():
            raise ValueError("Invalid decoder")
        return w
    except (KeyError, ValueError, OSError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số chuyển động assets/kinetic.npz.") from exc


def predict(keys, matrix):
    # Offset equivariance. Each dimension is a rotation in radians or the
    # displacement of a wrist relative to its shoulder in arm-length units.
    origin = keys.mean(1, keepdims=True)
    z = (keys-origin).reshape(len(keys), -1) @ matrix
    return z.reshape(-1,LENGTH,DIM) + origin


def reconstruct(signal, matrix):
    """Fuse overlapping full-pose predictions. No model state crosses calls."""
    if signal.shape[1:] != (DIM,) or not len(signal) or not np.isfinite(signal).all():
        raise ValueError("Tín hiệu chuyển động không hợp lệ.")
    # Sample one pose every six frames. Smooth weights meet at zero slope,
    # including at the start/end of a speech segment.
    n = len(signal)
    starts = np.arange(-2*STEP, n, STEP)
    ids = starts[:,None]+ANCHORS
    predicted = predict(signal[np.clip(ids,0,n-1)], matrix)
    window = np.hanning(LENGTH)[:,None]
    out = np.zeros((n+4*STEP,DIM))
    for i in range(3):
        group = predicted[i::3,:-1]*window[:-1]
        flat = group.reshape(-1,DIM)
        j = i*STEP
        stop = min(len(out), j+len(flat))
        out[j:stop] += flat[:stop-j]
    return out[2*STEP:2*STEP+n]*(2./3.)

def speech_plan(times, strength, beats, intensity, quiet):
    """Sparse movement goals. Kinematic data contains no audio labels."""
    level = np.interp(times*100., np.arange(len(strength)), strength)
    # Phrase emphasis keeps its own timing even after the insert. A pause
    # decays to a settled hold, not a synthetic breathing loop.
    emphasis = np.zeros_like(times)
    for beat in beats:
        at = beat.time
        i,j = np.searchsorted(times,(at-.85,beat.end+1.))
        t = times[i:j]-at
        weight = {"detail":1., "introduce":.92, "return":.78}.get(beat.intent,.56)
        width = np.where(t<0., .255, .34+.22*(beat.end-at))
        emphasis[i:j] += weight*beat.strength*np.exp(-.5*((t+.07)/width)**2)
    # Short symmetric FIR before sampling 5 Hz goals. Use edge padding
    # even on a one-frame recording.
    window = np.hanning(15)
    energy = np.convolve(np.pad(level,7,mode="edge"), window/window.sum(),"valid")
    return intensity*np.column_stack((energy,emphasis))*(1.-.64*quiet[:,None])


def perform(head, lift, plan):
    """9D joint posterior shared by the head, shoulders and carried object."""
    energy,accent=plan.T
    drive=.51*energy+.68*accent
    goals=np.empty((len(head),DIM))
    goals[:,:3]=head
    # Built in the shoulder frame. Both sides can receive the phone. The
    # load transfer and the ear constraint are applied by the action clock.
    for col,side,sign in ((3,0,1.),(6,1,-1.)):
        goals[:,col]=.46*head[:,1]+sign*(.052*accent-.023*energy)
        goals[:,col+1]=.105*drive+.24*head[:,0]+.24*lift[:,side]
        goals[:,col+2]=.082*accent+.032*energy+.24*head[:,2]*sign
    # Average the six offsets of the key grid, so moving an SRT cue by
    # one frame does not change the apparent beat or introduce a 5 Hz tick.
    curve=np.zeros_like(goals)
    for offset in range(STEP):
        padded=np.pad(goals,((offset,STEP),(0,0)),mode="edge")
        curve+=reconstruct(padded,decoder())[offset:offset+len(head)]/STEP
    turn=np.clip(curve[:,:3],[-.195,-.189,-.099],[.195,.189,.099])
    arms=curve[:,3:].reshape(-1,2,3)
    # Combine with the deliberate lift only once. Apply the same small
    # secondary shoulder response before torso prediction and hair lag.
    load=lift+.65*(arms[:,:,1]-.24*lift)
    return turn,load,arms.reshape(-1,6)


def carry(tr, path, index, left, steady=False):
    """Attach the product and hand to one bounded wrist-relative transform."""
    start=0 if left else 3
    i=max(0,min(index,len(path)-1))
    x,y,z=path[i,start:start+3]
    side=1. if left else -1.
    gain=.46 if steady else 1.
    result=list(tr)
    result[0]+=gain*15.*np.tanh(x*13.)
    result[1]-=gain*27.*np.tanh(y*9.)
    # Rigid scale and shared orientation. Apply BEFORE the calibrated
    # ear-contact transform, so the earpiece cannot slip during contact.
    size=1.+gain*.036*np.tanh(z*11.)
    result[2]*=size
    result[3]*=size
    result[5]+=gain*.076*np.tanh((x+side*z*.5)*10.)
    result[6]+=gain*.085*np.tanh((x-.65*side*y)*9.)
    # Load along the forearm redistributes pressure between the pads.
    # These are constrained rig responses, not measured human grip forces.
    for digit,delay in enumerate((0,1,2,3)):
        j=max(i-delay,0)
        lo,hi=max(0,j-2),min(len(path)-1,j+2)
        height=path[j,start+1]
        velocity=(path[hi,start+1]-path[lo,start+1])*30./max(1,hi-lo)
        pressure=np.tanh(6.*height+velocity*(.63-.13*digit)+z*(3.-digit))
        result[13+digit]=float(np.clip(result[13+digit]+gain*(.23+.043*digit)*pressure,-1.,1.))
    return tuple(map(float,result))
