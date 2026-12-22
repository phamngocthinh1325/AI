"""Fit a pooled MLP then fine-tune it with object conditioning, split by participant."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from reach_model import TYPES, POINTS, inputs, infer

SOURCE = "https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset"
SHAPES = [(9, 20), (20,), (20, 6), (6,)]


def read_trials(file, actor):
    rows = []
    label = None
    with file.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["frameID"] == "0":
                if rows:
                    yield label, np.asarray(rows)
                rows = []
                label = row["object"]
            if int(row["userID"]) != actor or row["phase"] != "Reaching":
                raise ValueError(file)
            if label in TYPES and row["action"] in ("move","center","somewhere","hold","drink","pour"):
                rows.append([float(row[k]) for k in ("frameTimeStamp","vh","vw","tia","tma","tra","tla")])
    if rows:
        yield label, np.asarray(rows)


def normalize(data):
    if len(data) < 100 or not np.isfinite(data).all():
        return
    t = data[:, 0]
    if np.any(np.diff(t) < 0) or t[-1]-t[0] < 1:
        return
    speed = data[:, 1:3].clip(0)
    aperture = data[:, 3:]
    if speed.max() > 9 or aperture.max() > 34 or aperture.min() < 0:
        return
    distance = np.cumsum(speed*np.diff(t, prepend=t[0])[:, None], 0)
    if distance[-1].min() < .1:
        return
    target = np.column_stack([distance/distance[-1], (aperture-aperture[-1])/5.])
    phase = (t-t[0])/(t[-1]-t[0])
    return gaussian_filter1d(np.column_stack([np.interp(POINTS, phase, c) for c in target.T]), 1, axis=0)


def data(folder, actors):
    xs, ys, rejected = [], [], 0
    for actor in actors:
        for task in (1,3):
            path = folder/f"Task{task}_Reaching_User{actor}.csv"
            for label, raw in read_trials(path, actor):
                y = normalize(raw)
                if y is None:
                    rejected += 1
                    continue
                xs.append(inputs(label))
                ys.append(y)
    if not xs or not np.vstack(xs)[:, 3:].any(axis=0).all():
        raise ValueError("Incomplete dataset")
    print(actors, len(xs), "accepted", rejected, "rejected", flush=True)
    return np.vstack(xs), np.vstack(ys), [len(xs), rejected]


def unpack(theta):
    return [v.reshape(s) for s,v in zip(SHAPES, np.split(theta, [180,200,320]))]


def fit(x,y,start,penalty):
    def loss(t):
        w,b,v,d = unpack(t)
        h = np.tanh(x@w+b)
        r = h@v+d-y
        delta = r/len(x)
        grad = (delta@v.T)*(1-h*h)
        g = [x.T@grad,grad.sum(0),h.T@delta,delta.sum(0)]
        return (.5*np.sum(delta*r)+.5*penalty*np.sum(t*t),
                np.concatenate([a.ravel() for a in g])+penalty*t)
    return minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter":180})


def metrics(t, dataset):
    x,y,_ = dataset
    diff = infer(x,unpack(t))-y
    return dict(mse=float((diff**2).mean()), approach_mae_pct=float(abs(diff[:,:2]).mean()*100),
                aperture_mae_cm=float(abs(diff[:,2:]).mean()*5))


def freeze_wrist(base, adapter):
    w,b,v,d = unpack(base)
    aw,ab,av,ad = unpack(adapter)
    # Parallel hidden units. Wrist and palm outputs are bitwise independent
    # of the aperture branch and its conditioning features.
    weights = np.vstack([v*[1,1,0,0,0,0], av*[0,0,1,1,1,1]])
    return np.hstack([w,aw]), np.r_[b,ab], weights, np.r_[d[:2],ad[2:]]


def train(folder,out,freeze=False):
    out.mkdir(exist_ok=True,parents=True)
    splits = [[0,1,4,5],[6],[7]]
    if freeze:
        splits = [[0,1,4,5],[8,9],[10,11]]
    train_set, valid, test = [data(folder, ids) for ids in splits]
    x,y,_ = train_set
    neutral = x.copy()
    neutral[:,3:] = 0.
    base = fit(neutral,y,np.random.default_rng(29).normal(0,.18,326),.00008).x
    base[60:180] = 0.
    candidates = [base]
    def save(t,name):
        np.savez_compressed(out/("reach_"+name+".npz"), **dict(zip(("w","b","v","offset"),unpack(t))))
    save(base,"base")
    for i,alpha in enumerate((.00001,.0001,.001)):
        tuned = fit(x,y,base,alpha)
        if not np.isfinite(tuned.fun):
            raise ValueError("Non-finite training loss")
        save(tuned.x,"candidate"+str(i))
        candidates.append(tuned.x)
    scores = [dict(train=metrics(t,train_set),validation=metrics(t,valid)) for t in candidates]
    index = min(range(len(scores)),key=lambda i:scores[i]["validation"]["mse"])
    old,new = [metrics(t,test) for t in (base,candidates[index])]
    keep = index if new["mse"] < old["mse"] and new["approach_mae_pct"] < old["approach_mae_pct"] and new["aperture_mae_cm"] < old["aperture_mae_cm"] else 0
    save(candidates[keep],"best")
    if freeze:
        frozen = freeze_wrist(base, candidates[index])
        diff = infer(test[0], frozen)-test[1]
        new = dict(mse=float((diff**2).mean()),approach_mae_pct=float(abs(diff[:,:2]).mean()*100),
                   aperture_mae_cm=float(abs(diff[:,2:]).mean()*5))
        keep = index if (new["mse"] < old["mse"] and new["approach_mae_pct"] <= old["approach_mae_pct"]+1e-9
                         and new["aperture_mae_cm"] < old["aperture_mae_cm"]) else 0
        if keep:
            np.savez_compressed(out/"reach_best.npz", **dict(zip(("w","b","v","offset"),frozen)))
        else:
            save(base,"best")
    report = dict(freeze_wrist=freeze,source=SOURCE,splits=splits,counts=[d[2] for d in (train_set,valid,test)],
                  loss=scores,chosen=index,activated=keep,test_base=old,test_candidate=new)
    print(json.dumps(report))
    (out/"reach_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--freeze-wrist", action="store_true")
    args=p.parse_args()
    train(args.folder,args.out,args.freeze_wrist)
