"""Distil bending on checksum-verified motion. Targets are simulated, not observed hair."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import hair_motion as hm
from coupling import lock_motion
from pilot.train_body import dataset
from pilot.train_continuity import amplitude


def simulate(x):
    """Small-angle suspended chain under gravity and root acceleration.

    Relative torsional stiffness decreases towards the tips. Exact state
    transition for piecewise constant loading, initial static equilibrium.
    The physical parameters are design assumptions, not fitted hair data.
    """
    length = hm.STEP
    links = np.tril(np.ones((4,4)))*length
    mass = links.T @ links
    radius = links.sum(0)*hm.GRAVITY
    bend = np.eye(4)-np.eye(4,k=-1)
    stiffness = np.array([2400., 900., 480., 180.])
    k = np.diag(radius) + bend.T @ np.diag(stiffness) @ bend
    damping = 9.*mass + .016*k
    force = np.column_stack(([stiffness[0],0,0,0],radius))
    A = np.zeros((10,10))
    A[:4,4:8] = np.eye(4)
    A[4:8,:] = np.linalg.solve(mass, np.column_stack((-k,-damping,force)))
    transition = expm(A/30.)
    state = np.zeros((2,10))
    state[:,:4] = x[0] @ np.linalg.solve(k,force).T
    track = []
    for sample in x:
        state[:,8:] = sample
        state = state @ transition.T
        track.append(state[:,:4].copy())
    return np.stack(track)


def records(folder,actor):
    for idx,(raw,bones) in enumerate(dataset(folder, actor),8):
        head = amplitude(raw[:,:3],"head")
        torso = np.column_stack((amplitude(bones[:,:3],"chest"),amplitude(bones[:,3:],"neck")))
        carry = np.zeros(len(head))
        x = hm.drivers(head,torso,carry)
        goal = simulate(x)
        if not np.isfinite(goal).all():
            raise ValueError("Bad simulation")
        yield f"{actor}_{idx:02}",x,goal,head,lock_motion(head,torso,carry)


def fit(rows, ridge):
    a = np.vstack([hm.features(x).reshape(-1,hm.HISTORY*2) for _,x,*_ in rows])
    b = np.vstack([goal.reshape(-1,4) for _,_,goal,*_ in rows])
    return np.linalg.solve(a.T@a+ridge*np.eye(a.shape[1]),a.T@b).astype("f4")


def positions(angles):
    return hm.STEP*np.cumsum(np.sin(angles),axis=-1)


def score(rows, kernel):
    def rms(a):
        return float(np.sqrt(np.mean(np.square(a))))
    out = {}
    for key,x,goal,head,lag in rows:
        y = positions(goal)
        pred = positions(hm.infer(x,kernel))
        t = np.arange(1,5)/4
        loose = t*t*(3.-2.*t)
        old = hm.STEP*4*t*np.sin(head[:,None,2:3]*(1.-.76*loose))
        old = old + lag[:,None,None]*np.array([.90,1.10])[None,:,None]*loose
        rigid = hm.STEP*4*t*np.sin(head[:,None,2:3])
        data = dict(frames=len(x))
        for name,values in (("legacy",old),("rigid",rigid),("chain",pred)):
            error = values-y
            data[name] = dict(position=rms(error), tip=rms(error[:,:,-1]),
                              velocity=rms(np.diff(error,axis=0)),
                              acceleration=rms(np.diff(error,n=2,axis=0)))
        out[key] = data
    return out


def main(folder,dest):
    if dest.exists():
        raise FileExistsError(dest)
    takes = list(records(folder,18))
    train, valid = takes[:3], takes[3:]
    trials = []
    for ridge in (1e-8,1e-6,1e-4,.001,.01):
        w = fit(train, ridge)
        e = score(valid,w)[valid[0][0]]["chain"]
        trials.append((e["tip"]+e["velocity"]+e["acceleration"],ridge))
    _,ridge = min(trials)
    w = fit(train,ridge)
    dest.mkdir(parents=True)
    path = dest/"hair_bend.npz"
    np.savez(path,kernel=w)
    # Historical actor 19 is evaluated only after model selection and saving.
    held = score(list(records(folder,19)),w)
    ok = all(d["chain"][k]<d["legacy"][k] for d in held.values()
             for k in ("tip","position","velocity","acceleration"))
    report = dict(sha256=sha256(path.read_bytes()).hexdigest(), labels="synthetic 4-link model",
                  unit="mouth widths, per frame for derivatives", fps=30,
                  training={name:len(x) for name,x,*_ in train}, ridge=ridge,
                  validation_grid=trials, validation=score(valid,w), regression=held, passed=ok)
    (dest/"hair_fit.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print(report["sha256"], report["training"], ridge, ok)
    for name,data in held.items():
        print(name, data["frames"], {k:round(data["chain"][k]/data["legacy"][k],4)
                                     for k in data["chain"]})
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    main(args.folder,args.dest)
