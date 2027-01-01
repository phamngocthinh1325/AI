"""CMU forearm timing. Cross-validate whole scenes before historical checks."""
from pathlib import Path
import argparse
import re
import json
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from pilot.train_body import DIGESTS
from forearm import condition, basis, REST, polygon

T=np.linspace(0.,1.,61)
B=basis(T)
BASE=B@REST


def motions(folder, person):
    parts=[]
    for j, digest in enumerate(DIGESTS[person],8):
        raw=(folder/f"{person}_{j:02d}.bvh").read_bytes()
        if sha256(raw).hexdigest()!=digest:
            raise ValueError("BVH checksum mismatch")
        skeleton, values=raw.decode("ascii").replace("\r","").split("MOTION")
        joints=re.findall(r"(?:ROOT|JOINT)\s+(\w+)",skeleton)
        rows=np.loadtxt(values.strip().splitlines()[2:])[:,3:].reshape(-1,len(joints),3)
        for part,sign in (("Left",1),("Right",-1)):
            arm,fore=[Rotation.from_euler("ZYX",rows[:,joints.index(part+s)],degrees=True)
                      for s in ("Arm","ForeArm")]
            y=gaussian_filter1d((arm*fore).apply([sign,0,0])[:,1],6.,mode="nearest")
            extrema=sorted([0,len(y)-1,*find_peaks(y,prominence=.17,distance=36)[0],
                            *find_peaks(-y,prominence=.17,distance=36)[0]])
            for a,b in zip(extrema,extrema[1:]):
                length=b-a
                delta=y[b]-y[a]
                if 27<=length<=170 and abs(delta)>.2:
                    track=(y[a:b+1]-y[a])/delta
                    parts.append((j,condition(np.sign(delta),length/120.,abs(delta)),
                                  np.interp(T,np.linspace(0.,1.,len(track)),track)))
    scenes,x,y=map(np.stack,zip(*parts))
    if len(np.unique(scenes))!=4 or not np.isfinite(y).all():
        raise ValueError("Incomplete or invalid targets.")
    return scenes,x,y


def fit(x,y,n,ridge):
    d=(x[:,:n,None,None]*B[None,None,:,2:-2]).transpose(0,2,1,3).reshape(-1,n*7)
    z=(y-BASE).reshape(-1)
    w=np.zeros((4,7))
    w[:n]=np.linalg.solve(d.T@d+len(x)*ridge*np.eye(n*7), d.T@z).reshape(n,7)
    return w


def assess(x,y,estimate):
    stats={}
    for title,keep in (("all",np.ones(len(y),bool)),("up",x[:,1]>0),("down",x[:,1]<0)):
        delta=(estimate-y)[keep]
        stats[title]=dict(count=int(sum(keep)),mae_pct=float(abs(delta).mean()*100.),
                          speed=float(abs(np.diff(delta,axis=1)).mean()*60.))
    return stats


def passed(old,new):
    return (new["all"]["mae_pct"]<=.98*old["all"]["mae_pct"] and
            all(new[k]["mae_pct"] <= old[k]["mae_pct"] and
                new[k]["speed"] <= 1.035*old[k]["speed"] for k in old))


def train(folder,out):
    out.mkdir(exist_ok=False)
    ids,x,y=motions(folder,18)
    ref=assess(x,y,BASE)
    grid=[]
    for n in range(1,5):
        for ridge in (.01,.04,.16,.64,2.56,10.24):
            pred=np.empty_like(y)
            for j in np.unique(ids):
                mask=ids==j
                w=fit(x[~mask],y[~mask],n,ridge)
                pred[mask]=polygon(x[mask],w)@B.T
            val=assess(x,y,pred)
            grid.append(dict(inputs=n,ridge=ridge,metrics=val,passed=passed(ref,val)))
    best=min((g for g in grid if g["passed"]),key=lambda g:g["metrics"]["all"]["mae_pct"],default=None)
    record=dict(actor=18,counts=np.bincount(ids)[8:].tolist(),reference=ref,selected=best,grid=grid)
    if best:
        weights=fit(x,y,best["inputs"],best["ridge"])
        np.savez_compressed(out/"forearm.npz",weights=weights)
        record["sha256"]=sha256((out/"forearm.npz").read_bytes()).hexdigest()
    lock=out/"selection.json"
    lock.write_text(json.dumps(record,indent=2),encoding="utf8")
    print("Locked validation",ref,best,flush=True)
    if best is None:
        return
    digest=sha256(lock.read_bytes()).hexdigest()
    ids,x,y=motions(folder,19)
    ref=assess(x,y,BASE)
    trial=assess(x,y,polygon(x,weights)@B.T)
    history=dict(actor=19,selection_sha256=digest,sha256=record["sha256"],
                 reference=ref,trial=trial,passed=passed(ref,trial))
    (out/"historical.json").write_text(json.dumps(history,indent=2),encoding="utf8")
    print("Regression",history)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    train(args.folder,args.output)
