"""Train relative left FingerBase-Y motion from verified forearm trajectories."""
import argparse
import json
from io import BytesIO
import numpy as np
import re
from pathlib import Path
from hashlib import sha256
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from pilot.train_body import DIGESTS

TAPS = (-6,-3,-1,0,1,3,6)
LIMIT = .17  # radians around the hand's local y axis


def transient(values):
    """Subtract the local posture over a short gesture on the 30 Hz timeline."""
    x = np.asarray(values,float)
    kernel = np.exp(-.5*(np.arange(-24,25)/8.)**2)
    kernel /= kernel.sum()
    pad = np.pad(x,24,mode='edge')
    return x - np.convolve(pad, kernel, 'valid')


def features(arm):
    arm = np.asarray(arm,float)
    if arm.ndim!=2 or arm.shape[1]!=3 or not len(arm) or not np.isfinite(arm).all():
        raise ValueError("Invalid arm orientation")
    x = np.column_stack([transient(v) for v in arm.T])
    ids = np.arange(len(x))[:,None]+TAPS
    return x[ids.clip(0,len(x)-1)].reshape(len(x),-1)


def predict(matrix,w):
    correction = LIMIT*np.tanh((matrix@w)/LIMIT)
    # A short latency-free antialias filter at the motion sample rate.
    return np.convolve(np.pad(correction,2,mode='edge'),np.array([1.,4.,6.,4.,1.])/16.,'valid')


def read(folder,actor):
    """Only the free left hand. Never mirror its local Euler angle to the other side."""
    result=[]
    for n,digest in enumerate(DIGESTS[actor],8):
        data=(folder/f'{actor}_{n:02d}.bvh').read_bytes()
        if sha256(data).hexdigest()!=digest:
            raise ValueError("Unexpected data")
        header,motion=data.decode('ascii').split("MOTION")
        joints=re.findall(r"(?:ROOT|JOINT)\s+(\w+)",header)
        rows=np.loadtxt(motion.strip().splitlines()[2:])[:,3:].reshape(-1,len(joints),3)
        def bone(name):
            return Rotation.from_euler('ZYX',rows[:,joints.index("Left"+name)],degrees=True)
        arm=bone('Shoulder')*bone('Arm')*bone('ForeArm')
        forearm=arm.apply([1.,0.,0.])
        y=np.radians(rows[:,joints.index('LeftFingerBase'),1])
        signals=np.column_stack((forearm,y))
        if not np.isfinite(signals).all():
            raise ValueError("Non-finite data")
        clip=gaussian_filter1d(signals,2.,axis=0,mode="nearest")[::4]
        result.append((features(clip[:,:3]), transient(clip[:,3])))
    return result


def fit(clips,axes,ridge,vel):
    pick=np.tile(np.isin(np.arange(3),axes),len(TAPS))
    weights=np.zeros(len(pick))
    H=ridge*np.eye(pick.sum())
    b=np.zeros(pick.sum())
    for x,y in clips:
        a=x[:,pick]
        da,dy=np.diff(a,axis=0),np.diff(y)
        H+=(a.T@a+vel*da.T@da)/(len(a)*len(clips))
        b+=(a.T@y+vel*da.T@dy)/(len(a)*len(clips))
    weights[pick]=np.linalg.solve(H,b)
    return weights


def score(clip,w):
    x,y=clip
    delta=np.degrees(predict(x,w)-y)
    return [np.mean(abs(np.diff(delta,n=k))) for k in (0,1,3)]


def stats(refs,rows):
    ref=np.asarray(refs)
    cur=np.asarray(rows)
    ratio=cur/ref
    gain=100.*(1.-cur.mean(0)/ref.mean(0))
    wins=int(np.sum(ratio[:,0]<1.))
    ok=(gain[0]>=3. and gain[1]>=0 and gain[2]>=-1. and wins>=3 and
        np.all(ratio<=[1.10,1.08,1.04]))
    return dict(before=ref.tolist(),after=cur.tolist(),gain_pct=gain.tolist(),
                wins=wins,passed=bool(ok))


def select(clips):
    refs=[score(c,np.zeros(len(TAPS)*3)) for c in clips]
    grid=[]
    for axes in ([0],[1],[0,1],[0,1,2]):
        for ridge in (.002,.008,.032,.128,.512):
            for vel in (0.,3.,15.,60.):
                rows=[score(c,fit(clips[:i]+clips[i+1:],axes,ridge,vel)) for i,c in enumerate(clips)]
                grid.append(dict(axes=axes,ridge=ridge,vel=vel,**stats(refs,rows)))
    passed=[g for g in grid if g["passed"]]
    choice=max(passed,key=lambda r:sum(r["gain_pct"]),default=None)
    return grid,choice

def main(folder,output):
    output.mkdir(exist_ok=False)
    groups=read(folder,18)
    grid,choice=select(groups)
    report=dict(actor=18,folds=4,lengths=[len(y) for _,y in groups],
                source_sha256=DIGESTS[18],target="LeftFingerBase Y dynamic, 30 Hz",
                metrics=["angle_abs_deg","delta_abs_deg","third_diff_abs_deg"],
                selected=choice,grid=grid)
    path=output/"palm_response.npz"
    if choice:
        w=fit(groups,choice["axes"],choice["ridge"],choice["vel"])
        np.savez_compressed(path,weights=w)
        report["sha256"]=sha256(path.read_bytes()).hexdigest()
    lock=output/"selection.json"
    lock.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(sum(g["passed"] for g in grid), "passed CV",choice,flush=True)
    if not choice:
        return
    print("selection SHA-256", sha256(lock.read_bytes()).hexdigest())


def historical(folder,output,digest):
    """Explicitly opt into an evaluation of one frozen selection on actor 19."""
    raw=(output/"selection.json").read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Selection checksum mismatch")
    report=json.loads(raw)
    if report['actor']!=18 or not report.get("selected"):
        raise ValueError("Missing validated fit")
    target=output/"historical.json"
    if target.exists():
        raise FileExistsError(target)
    blob=(output/"palm_response.npz").read_bytes()
    if sha256(blob).hexdigest()!=report['sha256']:
        raise ValueError("Weights checksum mismatch")
    with np.load(BytesIO(blob),allow_pickle=False) as z:
        w=z["weights"]
    if w.shape!=(3*len(TAPS),) or not np.isfinite(w).all():
        raise ValueError("Invalid weights")
    test=read(folder,19)
    result=stats([score(c,np.zeros_like(w)) for c in test],
                 [score(c,w) for c in test])
    result.update(actor=19,selection_sha256=digest,sha256=report["sha256"],
                  lengths=[len(y) for _,y in test],source_sha256=DIGESTS[19])
    with target.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
    print("Regression",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--historical",metavar="SELECTION_SHA256")
    args=cli.parse_args()
    if args.historical:
        historical(args.folder,args.output,args.historical)
    else:
        main(args.folder,args.output)
