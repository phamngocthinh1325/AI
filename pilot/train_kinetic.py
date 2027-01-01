"""Learn 30 Hz head and wrist motion from four measured CMU takes.

Use actor 18 for selection. The previously seen actor 19 is for a single
regression check of the frozen candidate. No video, face or speech training.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from kinetic import ANCHORS, LENGTH, DIM, STEP, reconstruct
from pilot.train_body import DIGESTS


def measured(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError(path.name)
    rig, frames = data.decode("ascii").split("MOTION")
    names = re.findall(r"(?:ROOT|JOINT)\s+(\w+)",rig)
    lines = frames.strip().splitlines()
    if abs(float(lines[1].split(":")[1])*120-1.) > .001:
        raise ValueError("Expected 120 Hz motion")
    values = np.loadtxt(lines[2:])[:,3:].reshape(-1,len(names),3)
    def bone(name):
        return Rotation.from_euler("ZYX",values[:,names.index(name)],degrees=True)
    spine = bone("LowerBack")*bone("Spine")*bone("Spine1")
    head = spine*bone("Neck")*bone("Neck1")*bone("Head")
    rotations = (head*head.mean().inv()).as_rotvec()
    channels = [rotations]
    for side,sign in (("Left",1.),("Right",-1.)):
        upper = bone(side+"Shoulder")*bone(side+"Arm")
        fore = upper*bone(side+"ForeArm")
        # Use the actual link lengths. The CMU rest bones are on local X.
        def length(joint):
            pat=r"JOINT\s+"+side+joint+r"\s+\{\s+OFFSET\s+([-0-9.]+)"
            return abs(float(re.search(pat,rig)[1]))
        a,b = length("ForeArm"),length("Hand")
        limb = upper.apply([sign*a,0,0])+fore.apply([sign*b,0,0])
        channels.append(limb/(a+b))
    # Filter capture chatter before downsampling. Do not use an estimate
    # from actor 19 to set cutoffs or scale.
    x = gaussian_filter1d(np.column_stack(channels), 3.5, axis=0, mode="nearest")[::4]
    if not np.isfinite(x).all() or len(x)<LENGTH:
        raise ValueError("Invalid measured motion")
    return x


def load(root, actor):
    return [measured(root/f"{actor}_{i:02}.bvh",h)
            for i,h in enumerate(DIGESTS[actor],8)]


def patches(clips):
    data=[]
    for x in clips:
        w=x[np.arange(len(x)-LENGTH+1)[:,None]+np.arange(LENGTH)]
        # Drop tracking jumps, keep brisk actions. Reflect training only.
        speed=np.abs(np.diff(w,axis=1)).max(1)
        valid=(speed[:,:3].max(1)<.125)&(speed[:,3:].max(1)<.145)
        w=w[valid]
        data.extend((w,w[:,:,[0,1,2,6,7,8,3,4,5]]*[1,-1,-1,-1,1,1,-1,1,1]))
    x=np.concatenate(data)
    if len(x)<100:
        raise ValueError("Insufficient clean trajectories")
    return x-x[:,ANCHORS].mean(1,keepdims=True)


def pca(clips):
    x=patches(clips)
    scale=np.maximum(x.std((0,1)),.01)
    z=(x/scale).reshape(len(x),-1)
    eigen,u=np.linalg.eigh(z.T@z/len(z))
    return u[:,::-1]*np.sqrt(np.maximum(eigen[::-1],0.)), scale,len(z)


def fit(stats,rank,ridge,smooth):
    # Conditional expectation under a low-rank Gaussian motion prior.
    # The analytic posterior is compiled to a small CPU matrix, no SVD
    # or SciPy dependency at inference. Penalize roughness in the decoder.
    u,scale,_=stats
    modes=u[:,:rank]
    obs=modes.reshape(LENGTH,DIM,-1)[ANCHORS].reshape(-1,rank)
    coeff=np.linalg.solve(obs@obs.T+ridge*np.eye(len(obs)),obs)
    result=(coeff@modes.T).reshape(len(obs),LENGTH,DIM)
    d2=np.diff(np.eye(LENGTH),n=2,axis=0)
    kernel=np.linalg.inv(np.eye(LENGTH)+smooth*d2.T@d2)
    result=np.einsum("ij,bjk->bik",kernel,result)*scale
    return (result.reshape(len(obs),-1)/np.tile(scale,len(ANCHORS))[:,None]).astype("f4")


def aligned_scores(clips,w):
    rows=[]
    for x in clips:
        # No edge extrapolation in the score. Test all complete intervals.
        n=1+((len(x)-1)//STEP)*STEP
        x=x[:n]
        if w is None:
            y=np.array([np.interp(np.arange(n),np.arange(0,n,STEP),v[::STEP]) for v in x.T]).T
        else:
            y=reconstruct(x,w)
        rows.append([[np.abs(np.diff(y[:,sl]-x[:,sl],n=k,axis=0)).mean()
                      for k in (0,1,2,3)] for sl in (slice(0,3),slice(3,9))])
    return np.array(rows)


def scores(clips,w):
    # Average all grid alignments instead of picking a favorable start frame.
    return np.mean([aligned_scores([x[i:] for x in clips],w) for i in range(STEP)],0)


def compare(ref,trial):
    ratio=trial.mean(0)/ref.mean(0)
    ok=bool((ratio[:,:2]<=1.).all() and (ratio[:,2:]<.98).all()
            and (trial[:,:,0]<=ref[:,:,0]*1.12).all())
    return dict(reference=ref.mean(0).tolist(),trial=trial.mean(0).tolist(),
                ratio=ratio.tolist(),per_clip=(trial/ref).tolist(),passed=ok,
                score=float(ratio.mean(0)@[.45,.35,.15,.05]))


def train(root,out):
    started=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    clips=load(root,18)
    splits=[pca(clips[:i]+clips[i+1:]) for i in range(len(clips))]
    ref=scores(clips,None)
    grid=[]
    for rank in (18,27,36,54,90,153):
        for ridge in (.001,.01,.05,.2):
            for smooth in (1.,6.,20.,60.):
                args=(rank,ridge,smooth)
                row=np.concatenate([scores([c],fit(s,*args)) for c,s in zip(clips,splits)])
                grid.append(dict(params=args,**compare(ref,row)))
    best=min((g for g in grid if g['passed']),key=lambda g:g["score"],default=None)
    record=dict(actor=18,grid=grid,selected=best,samples=list(map(len,clips)),
                channels=["head_xyz_rad","wrists_xyz_per_arm_length"],
                metrics=["mae","velocity_mae","acceleration_mae","jerk_mae"])
    if best:
        stats=pca(clips)
        w=fit(stats,*best["params"])
        record["mirrored_patches"]=stats[2]
        model=out/"kinetic.npz"
        np.savez_compressed(model,decoder=w)
        record["sha256"]=sha256(model.read_bytes()).hexdigest()
    record["seconds"]=perf_counter()-started
    (out/"selection.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print("Accepted",sum(g['passed'] for g in grid),best or min(grid,key=lambda g:g["score"]))


def historical(root,out,lock):
    raw=(out/"selection.json").read_bytes()
    record=json.loads(raw)
    data=out/"kinetic.npz"
    if (sha256(raw).hexdigest()!=lock or not record["selected"]["passed"] or
            sha256(data.read_bytes()).hexdigest()!=record["sha256"]):
        raise ValueError("Check selection and model digest")
    with np.load(data,allow_pickle=False) as z:
        w=z["decoder"]
    clips=load(root,19)
    result=dict(actor=19,lock=lock,sha256=record["sha256"],samples=list(map(len,clips)),
                **compare(scores(clips,None),scores(clips,w)))
    with (out/"historical.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical")
    args=p.parse_args()
    if args.historical:
        historical(args.data,args.output,args.historical)
    else:
        train(args.data,args.output)
