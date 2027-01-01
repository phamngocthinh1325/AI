"""Fit additive endpoint timing controls for the existing Motion 2 phone grasp.

python -B -m pilot.train_phone_timing GRIP_CSV_DIR NEW_OUTPUT
python -B -m pilot.train_phone_timing GRIP_CSV_DIR NEW_OUTPUT --historical SELECTION_SHA256

Train and validate on different people. Only the final locked gate ever opens
historical test files. There are no separate ear, stroke or transfer labels.
"""
import argparse
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter
if __name__=="__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"

import numpy as np
import reach_model as reach
import phone_reach as phone
from pilot import train_aperture as source, train_phone_aux as aux
from pilot.train_phone_reach import PROJECT, subset

# Same 30-fps sample clocks as hands, swipe and ear_contact in phone_actions.
DURATIONS=(.96,1.04,1.02,.82,1.03,.95)
PARAMS=("span","ridge","speed","jerk","huber","gain")
GRID=list(product((6,9,12),(.003,.01,.03),(1.,2.,4.),(.015,.03,.05,.1),(.005,.02)))
GAINS=(.25,.5,.75,1.)



def camera(duration):
    t=np.arange(-3,int(np.ceil(30.*duration))+4)/(30.*duration)
    return np.stack([phone.basis(float(np.clip(u,0.,1.))) for u in t])


RENDER=tuple(camera(d) for d in DURATIONS)


def rms(a):
    return float(np.mean(a*a)**.5)


def difference(x):
    return np.diff(np.pad(x,((3,3),(0,0)),mode="edge"),n=3,axis=0)


def target(data):
    ids,y=subset(data)
    users,index,n=np.unique(ids,return_inverse=True,return_counts=True)
    return ids,y[:,:,:2],1./(len(users)*n[index])


def score(c,group):
    ids,y,w=group
    pred=PROJECT @ c
    diff=abs(y-pred)*100.
    velocity=abs(np.diff(y-pred,axis=1))*60.
    by_actor={str(i):[float(diff[ids==i].mean()),float(velocity[ids==i].mean())]
              for i in np.unique(ids)}
    progress=np.average(diff.mean(1),axis=0,weights=w)
    cam=[rms(np.diff(p@c,3,axis=0)) for p in RENDER]
    return dict(n=len(y),by_actor=by_actor,mae_pct=float(progress.mean()),palm_pct=float(progress[0]),
                wrist_pct=float(progress[1]),speed=float(np.average(velocity.mean((1,2)),weights=w)),
                jerk60=rms(difference(pred)),jerk30=rms(difference(pred[::2])),
                peak=float(np.diff(pred,axis=0).max()*60.),delay=float(abs(pred[:,0]-pred[:,1]).max()),
                clocks=cam)


def fit(c,group,span,ridge,speed,jerk,huber):
    """Endpoint residual. Freeze triple knots at both ends and the whole middle."""
    _,y,weight=group
    indices=np.r_[3:3+span,-3-span:-3]
    X=PROJECT[:,indices]
    ref=PROJECT@c
    D=np.diff(X,axis=0)
    j=np.vstack([difference(PROJECT[::2]), 4.*difference(PROJECT)])
    J=j[:,indices]
    lam=ridge*np.eye(len(indices))+jerk*J.T@J
    error=y-ref
    b=-jerk*J.T@j@c
    velocity=np.diff(error,axis=1)
    beta=np.zeros_like(c)
    for k in range(2):
        for _ in range(7):
            phi=weight[:,None]/len(X)
            phi=phi*np.minimum(1.,huber/np.maximum(abs(error[:,:,k]-X@beta[indices,k]),1.e-10))
            gram=X.T@(phi.sum(0)[:,None]*X)
            nu=weight[:,None]*speed*np.minimum(1.,.001/np.maximum(abs(velocity[:,:,k]-D@beta[indices,k]),1.e-10))
            gram+=D.T@(nu.sum(0)[:,None]*D)
            rhs=b[:,k]+X.T@(phi*error[:,:,k]).sum(0)+D.T@(nu*velocity[:,:,k]).sum(0)
            beta[indices,k]=np.linalg.solve(lam+gram,rhs)
    from scipy.optimize import isotonic_regression
    return np.column_stack([isotonic_regression(v).x for v in np.clip(c+beta,0.,1.).T])-c


def gate(old,new):
    veto=[]
    for k,ratio in (("mae_pct",1.),("speed",1.),("jerk30",.97),("jerk60",.97),("peak",1.025)):
        if new[k]>=old[k]*ratio:
            veto.append(k)
    if max(b/a for a,b in zip(old["clocks"],new["clocks"]))>.98:
        veto.append("camera")
    if new["delay"]>.018:
        veto.append("delay")
    for i,s in new["by_actor"].items():
        if s[0]>old["by_actor"][i][0]+.01 or s[1]>old["by_actor"][i][1]+.0005:
            veto.append("subject_"+i)
    return veto


def search(c,training,validation):
    before,old=score(c,training),score(c,validation)
    logs,choices=[],[]
    for params in GRID:
        beta=fit(c,training,*params)
        for gain in GAINS:
            trial=c+gain*beta
            if np.diff(trial,axis=0).min()<-1.e-12:
                continue
            new=score(trial,validation)
            learning=score(trial,training)
            failed=gate(old,new)
            for k in ("mae_pct","speed"):
                if learning[k]>before[k]:
                    failed.append("training_"+k)
            loss=sum(a*new[k]/old[k] for k,a in (("mae_pct",3.),("speed",1.),("jerk30",.04)))
            logs.append(dict(params=(*params,gain),validation=new,train=learning,failed=failed,loss=loss))
            if not failed:
                choices.append((loss,len(logs)-1,beta*gain))
    return logs,choices

def base():
    return phone.read(phone.MOTION,phone.MOTION_SHA256)[:,:2]


def train(folder,out):
    out.mkdir(exist_ok=False,parents=True)
    started=perf_counter()
    manifest=json.loads((reach.ROOT/"assets/reach_data.json").read_bytes())
    seen=set()
    training=target(aux.load(folder,"train",manifest,seen))
    validation=target(aux.load(folder,"validation",manifest,seen))
    c=base()
    logs,choices=search(c,training,validation)
    record=dict(model=phone.MOTION_SHA256,split=source.SPLIT,commit=manifest["commit"],
                params=PARAMS,test_read=False,train=score(c,training),validation=score(c,validation),
                runs=logs,passing=len(choices))
    if choices:
        _,i,beta=min(choices,key=lambda t:t[0])
        np.savez_compressed(out/"locked.npz",delta=beta)
        record.update(chosen=i,sha256=source.digest(out/"locked.npz"))
    record.update(seconds=perf_counter()-started)
    source.dump(out/"selection.json",record)
    print(len(choices),"of",len(logs),"passed. Lock",source.digest(out/"selection.json"))
    if choices:
        print(logs[i])


def historical(folder,out,lock):
    if (out/"historical.json").exists() or (out/"phone_timing.npz").exists():
        raise FileExistsError(out)
    if not __debug__ or source.digest(out/"selection.json")!=lock:
        raise ValueError("Wrong lock or disabled assertions")
    record=json.loads((out/"selection.json").read_bytes())
    if ("chosen" not in record or record["split"]!=source.SPLIT or
            record["model"]!=phone.MOTION_SHA256 or source.digest(out/"locked.npz")!=record["sha256"]):
        raise ValueError("Input mismatch")
    row=record["runs"][record["chosen"]]
    if row["failed"] or gate(record["validation"],row["validation"]):
        raise ValueError("Invalid selection")
    c=base()
    with np.load(out/"locked.npz",allow_pickle=False) as stream:
        delta=stream["delta"]
    if (delta.shape!=c.shape or not np.isfinite(delta).all() or delta[:3].any() or
            delta[-3:].any() or delta[15:-15].any() or np.diff(c+delta,axis=0).min()<-1.e-12):
        raise ValueError("Invalid timing correction")
    groups,commit=source.load_data(folder,reach.ROOT)
    if commit!=record["commit"]:
        raise ValueError("Changed dataset")
    test=target(groups["test"])
    old,new=score(c,test),score(c+delta,test)
    veto=gate(old,new)
    result=dict(lock=lock,baseline=old,candidate=new,veto=veto,accepted=not veto,
                changes=int(np.count_nonzero(delta)),max_delta=float(abs(PROJECT@delta).max()))
    if not veto:
        with (out/"phone_timing.npz").open("xb") as f:
            f.write((out/"locked.npz").read_bytes())
        result.update(sha256=source.digest(out/"phone_timing.npz"))
    source.dump(out/"historical.json",result)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--historical")
    args=p.parse_args()
    if args.historical:
        historical(args.folder,args.out,args.historical)
    else:
        train(args.folder,args.out)