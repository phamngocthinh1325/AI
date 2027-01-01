"""Learn wrist arc-length timing from preverified CMU positions.

Evaluate only between local velocity minima. These trajectories are relative
to the shoulder and have no product, speech or contact labels. Minima are
not necessarily full stops. The rig imposes a full stop at both ends.
"""
from pathlib import Path
import numpy as np
import argparse
from hashlib import sha256
from math import comb
import json
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from pilot.train_kinetic import load
from flight import basis, polygon, features, PRIOR, DEGREE
T=np.linspace(0.,1.,61)
def events(root, actor):
    ids, all_x, all_y = [], [], []
    for scene,samples in enumerate(load(root,actor),8):
        for start in (3,6):
            x=samples[:,start:start+3]
            filtered=gaussian_filter1d(x,1.5,axis=0,mode='nearest')
            speed=np.linalg.norm(np.gradient(filtered,axis=0),axis=1)
            lows=find_peaks(-speed,distance=7,prominence=.004)[0]
            for a,b in zip(lows,lows[1:]):
                if not 8<=b-a<=48:
                    continue
                window=filtered[a:b+1]
                diff=np.diff(window,axis=0)
                end=window[-1]-window[0]
                dist=np.linalg.norm(end)
                path=np.r_[0,np.linalg.norm(diff,axis=1).cumsum()]
                if dist<.12 or dist<.60*path[-1] or abs(np.diff(x[a:b+1],axis=0)).max()>.16:
                    continue
                arc=path/path[-1]
                ids.append(scene)
                all_x.append([(b-a)/30.,dist,dist/path[-1],end[1]/dist])
                all_y.append(np.interp(T,np.linspace(0.,1.,len(window)),arc))
    if len(set(ids))!=4 or not np.isfinite(all_y).all():
        raise ValueError("Missing or invalid 3D wrist segments")
    return np.array(ids),np.array(all_x)[:,0],np.array(all_y)

B=basis(T)
BASE=B@PRIOR


def derivative(order):
    # Analytic normalized derivatives, including the boundary values.
    n=DEGREE-order
    t=np.linspace(0.,1.,241)[:,None]
    idx=np.arange(n+1)
    kernel=t**idx*(1.-t)**idx[::-1]*[comb(n,i) for i in idx]
    return np.prod(np.arange(n+1,DEGREE+1))*kernel@np.diff(np.eye(DEGREE+1),n=order,axis=0)


SPEED,ACC,JERK=(derivative(i) for i in range(1,4))
AREA=np.ones(len(JERK))/(len(JERK)-1)
AREA[[0,-1]]*=.5


def fit(duration,y,n,ridge,penalty):
    # The cross term with the quintic is zero for the integrated squared
    # jerk objective because all boundary derivatives through order 2 match.
    phi=features(duration)[:,:n]
    data=B[:,3:-3]
    smooth=JERK[:,3:-3]
    gram=data.T@data/len(B)+penalty*smooth.T@(AREA[:,None]*smooth)/720.
    system=np.kron(phi.T@phi/len(y),gram)+ridge*np.eye(n*data.shape[1])
    rhs=phi.T@(y-BASE)@data/(len(y)*len(B))
    weights=np.zeros((3,data.shape[1]))
    weights[:n]=np.linalg.solve(system,rhs.ravel()).reshape(n,-1)
    return weights


def errors(y, yhat):
    d=y-yhat
    return dict(n=len(y),mae_pct=100.*np.mean(abs(d)),
                speed_mae=np.mean(abs(np.diff(d,axis=1)))*60.,
                acceleration_mae=np.mean(abs(np.diff(d,2,axis=1)))*3600.)


def profile(w):
    # Sweep all runtime durations, not just those in the reference recordings.
    p=polygon(np.linspace(8./30.,1.,151),w)
    speed=p@SPEED.T
    acc=p@ACC.T
    jerk=p@JERK.T
    return dict(peak_speed=speed.max(),min_speed=speed.min(),
                peak_acceleration=abs(acc).max(),peak_jerk=abs(jerk).max(),
                max_rms_jerk=float(np.sqrt((jerk**2@AREA).max())),
                endpoints=float(max(abs(acc[:,[0,-1]]).max(),abs(speed[:,[0,-1]]).max())))


def assess(scene,y,yhat):
    return {k:errors(y[mask],yhat[mask]) for k,mask in
            [("all",np.ones(len(y),bool))]+[(str(int(i)),scene==i) for i in np.unique(scene)]}


def accepted(old,new,checks):
    return bool(new["all"]["mae_pct"]<=.98*old["all"]["mae_pct"] and
                new["all"]["speed_mae"]<=old["all"]["speed_mae"] and
                new["all"]["acceleration_mae"]<=1.035*old["all"]["acceleration_mae"] and
                all(new[k]["mae_pct"]<=1.06*old[k]["mae_pct"] for k in old) and
                sum(new[k]["mae_pct"]<old[k]["mae_pct"] for k in old if k!="all")>=3 and
                all(c["peak_speed"]<1.91 and c["min_speed"]>=-1.e-9 and
                    c["max_rms_jerk"]<1.12*np.sqrt(720.) and c["peak_jerk"]<91. and
                    c["peak_acceleration"]<7. and c["endpoints"]<1.e-9 for c in checks))


def train(folder,out):
    out.mkdir(exist_ok=False)
    scene,sec,y=events(folder,18)
    old=assess(scene,y,np.broadcast_to(BASE,y.shape))
    grid=[]
    for n in (1,2,3):
        for ridge in (.0001,.001,.01,.1):
            for penalty in (.0003,.001,.002,.004,.008,.016,.032,.064):
                pred=np.empty_like(y)
                profiles=[]
                for i in np.unique(scene):
                    mask=scene==i
                    w=fit(sec[~mask],y[~mask],n,ridge,penalty)
                    profiles.append(profile(w))
                    pred[mask]=polygon(sec[mask],w)@B.T
                w=fit(sec,y,n,ridge,penalty)
                stats=assess(scene,y,pred)
                profiles.append(profile(w))
                score=sum(stats["all"][k]/old["all"][k] for k in ("mae_pct","speed_mae"))
                grid.append(dict(params=[n,ridge,penalty],score=score,metrics=stats,
                                 profile=profiles[-1],passed=accepted(old,stats,profiles)))
    best=min((g for g in grid if g["passed"]),key=lambda g:g["score"],default=None)
    record=dict(actor=18,reference=old,prior=profile(np.zeros((3,7))),grid=grid,selected=best)
    if best:
        outpath=out/"flight.npz"
        np.savez_compressed(outpath,weights=fit(sec,y,*best["params"]))
        record["sha256"]=sha256(outpath.read_bytes()).hexdigest()
    lock=out/"selection.json"
    lock.write_text(json.dumps(record,indent=2),encoding="utf8")
    print("Validation",sum(g["passed"] for g in grid),"of",len(grid),old["all"],best)
    print("Lock",sha256(lock.read_bytes()).hexdigest())


def historical(folder,out,lock):
    raw=(out/"selection.json").read_bytes()
    if sha256(raw).hexdigest()!=lock or (out/"historical.json").exists():
        raise ValueError("Check selection or repeated evaluation")
    record=json.loads(raw)
    path=out/"flight.npz"
    if not record["selected"]["passed"] or sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
        raise ValueError("Check selected profile")
    with np.load(path,allow_pickle=False) as z:
        w=z["weights"]
    scene,sec,y=events(folder,19)
    old=assess(scene,y,np.broadcast_to(BASE,y.shape))
    new=assess(scene,y,polygon(sec,w)@B.T)
    stats=dict(actor=19,selection_sha256=lock,sha256=record["sha256"],reference=old,trial=new,
               passed=accepted(old,new,[profile(w)]))
    with (out/"historical.json").open("x",encoding="utf8") as f:
        json.dump(stats,f,indent=2)
    print("Historical", stats)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--historical")
    args=cli.parse_args()
    if args.historical:
        historical(args.folder,args.out,args.historical)
    else:
        train(args.folder,args.out)
