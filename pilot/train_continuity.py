"""Train bounded symmetric temporal filters using verified CMU trajectories.

Run once to select on actor 18. Pass --check SHA256_OF_selection.json to
measure the frozen model once on actor 19. The corruptions are synthetic.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import monotonic

import numpy as np

from continuity import GROUPS, RADIUS, CAP, correct, descriptors
from pilot.train_kinetic import load
from pilot.train_body import dataset


def amplitude(x,group):
    # The raw captures include dramatic, full-range actions. Match scale to
    # the measured pre-upgrade studio rig before perturbing the trajectory.
    # Constants frozen from the independent shirt presentation, not actor 19.
    # Attenuate one-frame capture chatter before injecting KNOWN errors.
    # Reference is the retargeted studio path, not unfiltered CMU motion.
    from scipy.ndimage import gaussian_filter1d
    clean=gaussian_filter1d(x,1.2,axis=0,mode="nearest")
    centered=clean-clean.mean(0)
    target=dict(head=.032,chest=.010,neck=.015,wrist=.017)[group]
    return centered*min(1.,target/max(1.e-8,centered.std()))


def clips(root,actor):
    series=load(root,actor)
    joints=dataset(root,actor)
    return {key:[amplitude(column,key) for column in columns] for key,columns in zip(
        GROUPS,zip(*[(x[:,:3],y[:,:3],y[:,3:],x[:,3:]) for x,(_,y) in zip(series,joints)]))}


def samples(x,group,seed):
    rng=np.random.default_rng(seed)
    sigma=CAP[GROUPS.index(group)]*.28
    # Three corruption mechanisms, as well as clean angular motion.
    jitter=rng.standard_normal(x.shape)*sigma
    spikes=(rng.uniform(size=(len(x),1))<.07)*rng.normal(size=x.shape)*sigma*2.4
    noisy=x+rng.normal(size=x.shape)*(.42*sigma)
    holes=rng.uniform(size=len(x)-2)<.13
    noisy[1:-1][holes]=(.5*(noisy[2:]+noisy[:-2]))[holes]
    return [x,x+jitter,x+spikes,noisy]


def normal_equations(x,cases):
    inputs,labels=[],[]
    for seen in cases:
        f=descriptors(seen)[1:-1].transpose(0,2,1).reshape(-1,RADIUS)
        y=(x-seen)[1:-1].ravel()
        inputs.append(f)
        labels.append(y)
    a,b=np.vstack(inputs),np.concatenate(labels)
    return a.T@a,a.T@b


def fit(rows,radius,ridge):
    gram=sum(r[0] for r in rows)[:radius,:radius]
    rhs=sum(r[1] for r in rows)[:radius]
    w=np.linalg.solve(gram+len(rows)*ridge*np.eye(radius),rhs)
    return np.pad(w,(0,RADIUS-radius)).astype("f4")


def score(x,seen,group,w):
    trial=[correct(s,group,w) if w is not None else s for s in seen]
    err=np.stack(trial)-x[None]
    scores=[float(np.mean(np.abs(np.diff(err,n=k,axis=1)))) for k in range(4)]
    clean_range=np.linalg.norm(trial[0]-trial[0].mean(0))/max(1e-9,np.linalg.norm(x-x.mean(0)))
    return np.array([*scores,clean_range])


def measure(raw,trial):
    ratio=trial.mean(0)[:4]/raw.mean(0)[:4]
    return dict(error_ratio=ratio.tolist(),mean_error=trial.mean(0)[:4].tolist(),
                range_on_clean=trial[:,4].tolist(),score=float(ratio@[.44,.29,.18,.09]),
                passed=bool((ratio<1.).all() and (ratio[2:]<.90).all()
                    and (abs(trial[:,4]-1.)<.02).all() and (trial[:,0]<raw[:,0]*1.05).all()))


def evaluate(data,actor,locked=None):
    rows=[]
    models=[]
    for g,group in enumerate(GROUPS):
        seq=data[group]
        corrupt=[samples(x,group,actor*1000+100*g+i) for i,x in enumerate(seq)]
        def test(ws):
            return np.stack([score(x,s,group,w) for x,s,w in zip(seq,corrupt,ws)])
        base=test([None]*len(seq))
        simple=test([np.array([.5,0,0,0,0,0])]*len(seq))
        info=dict(group=group,raw=base.mean(0)[:4].tolist(),binomial=measure(base,simple))
        if locked is None:
            stats=[normal_equations(x,c) for x,c in zip(seq,corrupt)]
            grid=[]
            for args in product((2,3,4,5,6),(.000001,.0001,.001,.01)):
                ws=[fit(stats[:i]+stats[i+1:],*args) for i in range(len(seq))]
                grid.append(dict(params=args,**measure(base,test(ws))))
            best=min([v for v in grid if v["passed"]] or grid,key=lambda v:v["score"])
            models.append(fit(stats,*best["params"]))
            info["candidates"]=len(grid)
        else:
            models.append(locked[g])
            best=measure(base,test([locked[g]]*len(seq)))
        info["candidate"]=best
        rows.append(info)
    return np.stack(models),rows


def run(data,out,lock=None):
    start=monotonic()
    frozen=None
    if lock:
        selection=(out/"selection.json").read_bytes()
        raw=(out/"continuity.npz").read_bytes()
        known=json.loads(selection)
        if sha256(selection).hexdigest()!=lock or not known["passed"] or sha256(raw).hexdigest()!=known["model"]:
            raise ValueError("Invalid model or selection")
        with np.load(out/"continuity.npz",allow_pickle=False) as z:
            frozen=z["kernel"]
    else:
        out.mkdir(exist_ok=False,parents=True)
    actor=19 if lock else 18
    signals=clips(data,actor)
    matrix,rows=evaluate(signals,actor,frozen)
    passed=all(row["candidate"]["passed"] for row in rows)
    if not lock:
        np.savez_compressed(out/"continuity.npz",kernel=matrix)
    result=dict(actor=actor,selection=lock,model=sha256((out/"continuity.npz").read_bytes()).hexdigest(),
                frames=list(map(len,signals["head"])),fps=30,passed=passed,
                evaluation="historical regression" if lock else "whole-take cross validation",
                inputs=["clean","gaussian jitter","impulses","missing samples"],
                metrics=["position_mae","velocity_mae","acceleration_mae","jerk_mae"],
                units="radians or wrist displacements in arm lengths per frame",groups=rows,
                seconds=round(monotonic()-start,3))
    path=out/("regression.json" if lock else "selection.json")
    with path.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for row in rows:
        c=row["candidate"]
        print(row["group"],c["passed"],c.get("params"),np.round(c["error_ratio"],3),
              "simple",np.round(row["binomial"]["error_ratio"],3),"clean",np.round(c["range_on_clean"],4))
    print("result",passed,result["model"],"report",sha256(path.read_bytes()).hexdigest())
    if not passed:
        raise RuntimeError("Không dùng ứng viên này.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--check")
    args=p.parse_args()
    run(args.data,args.output,args.check)
