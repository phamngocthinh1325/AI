"""Fit timing through each actual renderer clock using Grasp-Dataset records.

python -B -m pilot.train_reach_timing CSV_DIR NEW_OUTPUT
python -B -m pilot.train_reach_timing CSV_DIR NEW_OUTPUT --historical SHA256_OF_SELECTION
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
from motion import ease
from pickup import _travel
from phone_reach import basis
from pilot import train_aperture as source
from pilot import train_phone_aux as data
import reach_model as reach
from reach_timing import KINDS, basis as hidden, shift

GRID=list(product((.00001,.0003,.01),(20.,200.,2000.,20000.),(.2,3.),(.025,None)))
GAINS=(.25,.5,.75,1.)
ASSETS=("reach_best.npz","reach_adaptive.npz")


def reference(kind):
    # Explicitly select Motion 2, including its locked adaptive aperture.
    from unittest.mock import patch
    with patch.dict(os.environ,LINH_REACH_MODEL="adaptive",LINH_KINETIC="1"):
        return reach.trajectory(kind)


def projection(kind,base,n):
    t=np.linspace(0.,1.,n+1)
    if kind=="cup":
        # filming.pad_motion uses a minimum jerk clock, linear interpolation
        # and distinct blends. Score both phases on their own aligned clock.
        u=np.array(list(map(ease,t)))
        m=np.stack([np.interp(u,reach.POINTS,v) for v in np.eye(61)],axis=1)
        hand=.45*u+.55*(m@base[:,0])
        wrist=.5*(u+m@base[:,1])-.1*(m@base[:,2])*u*(1.-u)
        return (.55*m,.5*m), np.column_stack((hand,wrist))
    m=np.stack([basis(_travel(v,0.,1.)) for v in t])
    return (m,m),m@base[:,:2]


def target(group,kind):
    user,label,y,_=group
    which=label==reach.TYPES.index(kind)
    user=user[which]
    ids,owners,counts=np.unique(user,return_inverse=True,return_counts=True)
    if counts.min()<3 or len(ids)!=len(np.unique(group[0])):
        raise ValueError("Insufficient trials")
    return user,y[which,:,:2],1./(len(ids)*counts[owners])


def fit(kind,train,base,ridge,jerk,speed,huber):
    _,y,w=train
    matrices,z=projection(kind,base,60)
    h=hidden(kind)
    beta=np.zeros((h.shape[1],2))
    for k in range(2):
        X=matrices[k]@h
        D=np.diff(X,axis=0)
        J=np.diff(np.pad(X,((3,3),(0,0)),mode="edge"),3,axis=0)
        penalty=ridge*np.eye(len(beta))+speed*D.T@D+jerk*J.T@J
        err=y[:,:,k]-z[:,k]
        bias=speed*D.T@np.average(np.diff(err,axis=1),axis=0,weights=w)
        bias-=jerk*J.T@np.diff(np.pad(z[:,k],3,mode="edge"),3)
        for _ in range(1 if huber is None else 8):
            phi=w[:,None]/len(z)
            if huber:
                phi=phi*np.minimum(1.,huber/np.maximum(abs(err-X@beta[:,k]),1.e-10))
            gram=X.T@(phi.sum(0)[:,None]*X)
            beta[:,k]=np.linalg.solve(gram+penalty,X.T@(phi*err).sum(0)+bias)
    return beta


def jerk(p):
    return float((np.diff(np.pad(p,((3,3),(0,0)),mode="edge"),3,axis=0)**2).mean()**.5)


def score(kind,group,curve):
    ids,y,w=group
    z=projection(kind,curve,60)[1]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite progress")
    error=abs(y-z)*100.
    by_user={str(i):float(error[ids==i].mean()) for i in np.unique(ids)}
    speed=abs(np.diff(y-z,axis=1))*60.
    return dict(n=len(y),by_user=by_user,mae_pct=float(np.average(error.mean((1,2)),weights=w)),
                velocity=float(np.average(speed.mean((1,2)),weights=w)),
                peak=float(np.diff(z,axis=0).max()*60.),delay=float(abs(z[:,0]-z[:,1]).max()),
                jerk60=jerk(z),jerk30=jerk(z[::2]),jerk20=jerk(z[::3]))


def gate(old,new):
    failures=[]
    for k,m in (("mae_pct",.995),("velocity",.995),("peak",1.02),
                ("jerk60",.97),("jerk30",.97),("jerk20",.97)):
        if new[k]>m*old[k]:
            failures.append(k)
    if new["delay"]>max(.02,old["delay"]*1.15):
        failures.append("delay")
    if any(v>old["by_user"][k]+.02 for k,v in new["by_user"].items()):
        failures.append("individual")
    return failures


def loss(old,new):
    return sum(a*new[k]/old[k] for k,a in (("mae_pct",.45),("velocity",.35),("jerk30",.2)))


def train(folder,out):
    out.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    manifest=json.loads((reach.ROOT/"assets/reach_data.json").read_bytes())
    seen=set()
    training=data.load(folder,"train",manifest,seen)
    val=data.load(folder,"validation",manifest,seen)
    refs={n:source.digest(reach.ROOT/"assets"/n) for n in ASSETS}
    record=dict(commit=manifest["commit"],split=source.SPLIT,refs=refs,
                param_names=["ridge","jerk","speed","huber","gain"],test_read=False,
                runs={},chosen={},base={},base_train={})
    candidate=np.zeros((len(KINDS),40,2))
    for idx,kind in enumerate(KINDS):
        base=reference(kind)
        learning,validation=target(training,kind),target(val,kind)
        old=record["base"][kind]=score(kind,validation,base)
        before=record["base_train"][kind]=score(kind,learning,base)
        rows=record["runs"][kind]=[]
        choices=[]
        for params in GRID:
            beta=fit(kind,learning,base,*params)
            for gain in GAINS:
                try:
                    curve=shift(kind,base,gain*beta)
                except ValueError:
                    continue
                new=score(kind,validation,curve)
                train_result=score(kind,learning,curve)
                failed=gate(old,new)
                for key in ("mae_pct","velocity"):
                    if train_result[key]>before[key]:
                        failed.append("training_"+key)
                cost=loss(old,new)
                rows.append(dict(params=(*params,gain),validation=new,train=train_result,
                                 failed=failed,loss=cost))
                if not failed:
                    choices.append((cost,len(rows)-1,gain*beta))
        if choices:
            _,i,candidate[idx]=min(choices,key=lambda row:row[0])
            record["chosen"][kind]=i
        print(kind,len(rows),len(choices),old,flush=True)
    if record["chosen"]:
        np.savez_compressed(out/"locked.npz",weights=candidate)
        record["locked"]=source.digest(out/"locked.npz")
    record["seconds"]=perf_counter()-start
    source.dump(out/"selection.json",record)
    print("Selected",record["chosen"],"lock",source.digest(out/"selection.json"))


def historical(folder,out,lock):
    if not __debug__ or source.digest(out/"selection.json")!=lock:
        raise ValueError("Wrong lock or disabled input checks")
    if (out/"historical.json").exists() or (out/"reach_timing.npz").exists():
        raise FileExistsError(out)
    record=json.loads((out/"selection.json").read_bytes())
    if (not record["chosen"] or source.digest(out/"locked.npz")!=record["locked"]
            or record["refs"]!={n:source.digest(reach.ROOT/"assets"/n) for n in ASSETS}):
        raise ValueError("Changed assets")
    with np.load(out/"locked.npz",allow_pickle=False) as z:
        candidate=z["weights"]
    groups,commit=source.load_data(folder,reach.ROOT)
    if commit!=record["commit"] or record["split"]!=source.SPLIT:
        raise ValueError("Dataset changed")
    result=dict(lock=lock,reference={},trial={},accepted=[],veto={})
    released=np.zeros_like(candidate)
    for name,i in record["chosen"].items():
        if record["runs"][name][i]["failed"]:
            raise ValueError("Ineligible candidate")
        idx=KINDS.index(name)
        y=target(groups["test"],name)
        base=reference(name)
        old=result["reference"][name]=score(name,y,base)
        new=result["trial"][name]=score(name,y,shift(name,base,candidate[idx]))
        failure=gate(old,new)
        if not failure:
            result["accepted"].append(name)
            released[idx]=candidate[idx]
        else:
            result["veto"][name]=failure
    result["passed"]=bool(result["accepted"])
    if result["passed"]:
        np.savez_compressed(out/"reach_timing.npz",weights=released)
        result["sha256"]=source.digest(out/"reach_timing.npz")
    source.dump(out/"historical.json",result)
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--historical")
    args=parser.parse_args()
    if args.historical:
        historical(args.folder,args.out,args.historical)
    else:
        train(args.folder,args.out)