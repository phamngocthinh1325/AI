"""Reproduce the accepted head without touching holdout files. Run after training."""
import argparse
from pathlib import Path
import json
import numpy as np
from pilot import train_aperture as source
from pilot import train_phone_fingers as finger
import phone_reach as phone


def score(controls):
    # Compare fixed pre-existing motion schedules on a 30 Hz output clock,
    # sweeping fractional frame offsets. No ground truth for these gestures.
    def reach(x):
        return np.stack([phone.basis(float(s)) for s in x.clip(0.,1.)]) @ controls
    t=(np.arange(-60,121)[None,:]+np.arange(30)[:,None]/30.)/30.
    stamp=t.reshape(-1)
    # Project relative to the device so the measurement isolates the
    # part driven by the model. Use phone_actions.py as of 52e10b6.
    incoming=reach((stamp+.91)/.96)[:,:2]
    outgoing=reach(1.-(stamp-.43)/1.04)[:,:2]
    ear=np.minimum(reach((stamp+.14)/1.03)[:,:2],reach((2.45-stamp)/.95)[:,:2])
    screen=reach(np.minimum((stamp+.97)/1.02,(1.67-stamp)/.82))[:,:2]
    if not np.allclose(np.maximum(incoming[:,0],outgoing[:,0]),1.,atol=1.e-12):
        raise ValueError("No hand attached")
    if not np.allclose(screen[(stamp>=.12)&(stamp<=.79)],1.,atol=1.e-12):
        raise ValueError("Contact not stable")
    if not np.allclose(ear[(stamp>=.9)&(stamp<=1.5)],1.,atol=1.e-12):
        raise ValueError("Contact not stable")
    out={}
    for name, path in (("incoming",incoming),("outgoing",outgoing),("ear",ear),("screen",screen)):
        track=path.reshape(*t.shape,2)
        d3=np.diff(track,n=3,axis=1)
        out[name]=dict(phase_rms_d3=float((d3**2).mean()**.5),max_abs_d3=float(abs(d3).max()))
    return out


def verify(folder, repeat):
    report=json.loads((folder/"historical.json").read_bytes())
    if source.digest(folder/"selection.json")!=report["lock"]:
        raise ValueError("Invalid lock")
    for run in (folder,repeat):
        if source.digest(run/"locked.npz")!=json.loads((run/"selection.json").read_bytes())["locked_sha256"]:
            raise ValueError("Bad candidate")
    if source.digest(folder/"locked.npz")!=source.digest(repeat/"locked.npz"):
        raise ValueError("Training was not reproducible")
    ref=phone.read(phone.FINGERS,phone.FINGER_SHA256)
    new=phone.read(folder/"phone_motion.npz",report["candidate_sha256"])
    base=finger.restore(phone.FINGERS,phone.FINGER_SHA256)
    trial=finger.restore(repeat/"locked.npz",source.digest(repeat/"locked.npz"))
    deployed=finger.restore(folder/"phone_motion.npz",report["candidate_sha256"])
    np.testing.assert_array_equal(deployed[2][:,2:],base[2][:,2:])
    np.testing.assert_array_equal(deployed[2][:,:2],trial[2][:,:2])
    np.testing.assert_array_equal(ref[:,2:],new[:,2:])
    for side in (new[:3],new[-3:]):
        np.testing.assert_array_equal(np.diff(side,axis=0),np.zeros((2,6)))
    basis=np.stack([phone.basis(t) for t in np.linspace(0.,1.,1001)])
    samples=basis@new
    if np.diff(samples[:,:2],axis=0).min()<-1.e-13:
        raise ValueError("Approach reversal")
    change=abs(samples-basis@ref).max(0)
    result=dict(baseline=score(ref),accepted=score(new),max_delta=change.tolist(),reproducible=True,
                locked_sha256=source.digest(repeat/"locked.npz"),candidate_sha256=report["candidate_sha256"])
    print(json.dumps(result,indent=2))
    source.dump(folder/"verification.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("repeat",type=Path)
    args=parser.parse_args()
    verify(args.folder,args.repeat)
