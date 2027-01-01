"""Compare Motion 2/3 paths on the same 30 Hz clock. No video quality score."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import launch
from motion import scheduled_action
from filming import pad_motion
import phone_actions as phone
import pickup
from test_pickup import silhouette
from action_plan import schedule


def sample(config,offset):
    curves={}
    times=(np.arange(-45,90)+offset)/30.
    with patch.dict(os.environ,launch.MOTION_MODELS,LINH_KINETIC="1",LINH_ACTIONS=config):
        for key in ("point","ear","collar"):
            shot=SimpleNamespace(gesture=13 if key=="ear" else 1,interaction=key)
            words=[(1.,1.24,"nhìn" if key=="point" else "chạm")]
            action=scheduled_action(shot,0,3.4,SimpleNamespace(words=words),"friendly")
            f=pad_motion if key=="ear" else lambda a,t:(a.hold(t),a.hold(t,-.055))
            curves[key]=[f(action,t+1.) for t in times]
        curves["transfer_xy"]=[phone.adjust([0.,0.,175.,380.,.5,0.,0.],
                                  {"action":"transfer"},t,False)[:2] for t in times]
        for hand,kind in enumerate(("outgoing","incoming")):
            curves[kind]=[phone.hands(t)[hand][:2] for t in times]
        curves["swipe_uvz"]=[phone.swipe(t,[0,-1])[:3] for t in times]
        curves["listen"]=[phone.ear_contact(t) for t in times]
        for kind in ("watch","beauty","case","handle"):
            piece=silhouette(kind)
            geo=pickup.geometry(piece,kind)
            p=pickup.plan_grasp(piece,kind)
            if config=="3":
                p=schedule(p,[(1.45,1.65,"cầm"),(2.2,2.4,"xoay")],0.,4.6)
            path=np.array([pickup.pose(kind,geo,u,p) for u in (np.arange(-3,142)+offset)/138.])
            active=path[:,12]>.001
            if (not active.any() or abs(path[active,8:10]).max()>1.e-6 or
                    np.min(path[active,11])<.999 or np.ptp(path[:,2]/path[:,3])>1.e-6):
                raise AssertionError("Mất tiếp xúc hoặc sai tỷ lệ "+kind)
            curves[kind+"_xy"]=path[:,:2]+path[:,8:10]
            curves[kind+"_object"]=path[:,:2]
    return curves


def metrics(path):
    x=np.asarray(path)
    if not np.isfinite(x).all():
        raise ValueError("Invalid path")
    d3=np.diff(x,n=3,axis=0)
    return np.array([np.linalg.norm(np.diff(x,axis=0),axis=1).max(),
                     np.sqrt(np.mean(d3**2)), abs(d3).max()])


def compare():
    # Sample 16 possible cue alignments within a frame, at fixed fps.
    runs={}
    for key,mode in (("A","0"),("B","3")):
        paths=[sample(mode,i/16) for i in range(16)]
        runs[key]={name:np.stack([metrics(p[name]) for p in paths]) for name in paths[0]}
    report={}
    for name,x in runs["A"].items():
        y=runs["B"][name]
        a,b=x.mean(axis=0),y.mean(axis=0)
        unit=("px_720" if name.endswith(("_xy","_object")) else
              "device_uvz" if name=="swipe_uvz" else "fraction")
        report[name]=dict(unit=unit,A=a.tolist(),B=b.tolist(),change_pct=((b/a-1.)*100.).tolist(),
                          offsets_with_lower_rms=int(sum(y[:,1]<x[:,1])))
    return dict(fps=30,offsets=16,columns=["peak_step","rms_d3","peak_abs_d3"],paths=report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with args.output.open("x",encoding="utf8") as f:
        json.dump(compare(),f,indent=2,allow_nan=False)
