"""Fit head timing from verified 120 Hz CMU recordings. No speech labels."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from gesture_timing import basis, features, controls, PRIOR
from pilot.train_body import DIGESTS
from pilot.train_kinetic import measured

U=np.linspace(0.,1.,61)
B=basis(U)
REF=B@PRIOR


def windows(folder,subject):
    rows=[]
    for take,d in enumerate(DIGESTS[subject],8):
        raw=measured(folder/f"{subject}_{take:02d}.bvh",d)[:,:3]
        for axis,curve in enumerate(gaussian_filter1d(raw,1.7,axis=0,mode="nearest").T):
            ids=np.sort(np.r_[find_peaks(curve,prominence=.036,distance=7)[0],
                              find_peaks(-curve,prominence=.036,distance=7)[0]])
            for start,end in zip(ids,ids[1:]):
                v=curve[start:end+1]
                length=end-start
                extent=v[-1]-v[0]
                if not 8<=length<=39 or not .045<=abs(extent)<=.72:
                    continue
                path=(v-v[0])/extent
                if abs(np.diff(raw[start:end+1,axis])).max()>.125 or np.abs(np.diff(path)).sum()>1.18:
                    continue
                rows.append((take,features(axis,length/30.,extent),
                             np.interp(U,np.linspace(0.,1.,len(v)),path)))
    ids,x,targets=map(np.stack,zip(*rows))
    if len(np.unique(ids))<3 or len(ids)<36 or not np.isfinite(targets).all():
        raise ValueError("Not enough clean head moves")
    return ids,x,targets


def fit(x,y,n,ridge,penalty):
    # Ridge regularization in coefficient space plus acceleration cost.
    w=np.zeros((6,7))
    design=B[:,3:-3]
    d=np.diff(design,2,axis=0)*120.
    gram=np.kron(x[:,:n].T@x[:,:n],design.T@design+penalty*d.T@d)
    target=x[:,:n].T@(y-REF)@design
    w[:n]=np.linalg.solve(gram+ridge*len(x)*np.eye(n*7),target.ravel()).reshape(n,7)
    return w


def score(y,estimate):
    return [float(np.abs(np.diff(y-estimate,n=i,axis=1)*60.**i).mean()) for i in (0,1,2)]


def compare(ids,y,pred):
    ref,new=score(y,REF),score(y,pred)
    ratio=np.array(new)/ref
    by_take={str(i):score(y[ids==i],pred[ids==i])[0]/score(y[ids==i],REF)[0] for i in np.unique(ids)}
    passed=bool(ratio[0]<.98 and ratio[1]<1. and ratio[2]<1.025 and max(by_take.values())<1.08)
    return dict(reference=ref,candidate=new,ratio=ratio.tolist(),by_take=by_take,
                passed=passed,score=float(ratio@[.6,.35,.05]))


def run(folder,out,lock):
    record=out/"selection.json"
    model=out/"turn_timing.npz"
    if lock:
        if (out/"historical.json").exists() or sha256(record.read_bytes()).hexdigest()!=lock:
            raise ValueError("Wrong selection or already evaluated")
        data=json.loads(record.read_bytes())
        digest=sha256(model.read_bytes()).hexdigest()
        if not data["selected"]["passed"] or data["sha256"]!=digest:
            raise ValueError("Invalid candidate")
        with np.load(model,allow_pickle=False) as z:
            w=z["weights"]
        ids,x,y=windows(folder,19)
        stats=compare(ids,y,controls(x,w)@B.T)
        result=dict(actor=19,count=len(ids),lock=lock,sha256=digest,**stats)
        (out/"historical.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(result)
        return
    out.mkdir(exist_ok=False,parents=True)
    ids,x,y=windows(folder,18)
    grid=[]
    for n in (1,2,4,5,6):
        for ridge in (.02,.12,.6,2.,6.,12.):
            for penalty in (0.,.05,.25,.8):
                pred=np.empty_like(y)
                for scene in np.unique(ids):
                    m=ids==scene
                    w=fit(x[~m],y[~m],n,ridge,penalty)
                    pred[m]=controls(x[m],w)@B.T
                grid.append(dict(config=(n,ridge,penalty),**compare(ids,y,pred)))
    best=min((c for c in grid if c["passed"]),key=lambda c:c["score"],default=None)
    data=dict(actor=18,count=len(ids),candidates=grid,selected=best)
    if best:
        np.savez_compressed(model,weights=fit(x,y,*best["config"]))
        data["sha256"]=sha256(model.read_bytes()).hexdigest()
    record.write_text(json.dumps(data,indent=2),encoding="utf8")
    print(len(ids),sum(c["passed"] for c in grid),best or min(grid,key=lambda c:c["score"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--historical")
    args=cli.parse_args()
    run(args.folder,args.out,args.historical)
