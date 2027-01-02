"""One robust endpoint residual family, selected only on actor 18.

Run with python -B -m pilot.train_drape_residual PATH_TO_BVH NEW_OUT [--regression]
Requires Linh Studio repository and dependencies on PYTHONPATH.
"""
import argparse
from itertools import product
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from drape import retarget
from pilot.train_drape import clips


def design(x):
    # Share both arms. Smooth, centered features vanish at rest, including all
    # history taps. A repeated neutral track has exactly zero predicted motion.
    lift = x[:, 3:]
    times = np.arange(len(lift))
    taps = [lift[np.clip(times+k, 0, len(lift)-1)] - lift for k in (-5, -2, 2, 5)]
    return np.stack([lift, lift**2, lift*np.sqrt(.01 + lift**2), *taps], axis=-1)


def fit(sets, config):
    delta, ridge, deriv = config
    xs, ys = [], []
    for x,y in sets:
        f = design(x)
        r = y-x[:,3:]
        if deriv:
            f = np.concatenate([f, np.diff(f,axis=0)*deriv],axis=0)
            r = np.concatenate([r, np.diff(r,axis=0)*deriv],axis=0)
        xs.append(f.reshape(-1,f.shape[-1]))
        ys.append(r.ravel())
    a, b = np.vstack(xs), np.concatenate(ys)
    beta = np.zeros(a.shape[1])
    penalty = len(a)*ridge*np.eye(a.shape[1])
    for _ in range(10):
        w = np.minimum(1., delta/np.maximum(abs(a@beta-b),1e-9))
        aw = a.T*w
        beta = np.linalg.solve(aw@a+penalty, aw@b)
    return beta.astype("f4")


def predict(x, beta):
    return x[:,3:]+.18*np.tanh((design(x)@beta)/.18)


def evaluate(clip, beta):
    x,y=clip
    rows=[]
    for p in (x[:,3:], predict(x,beta)):
        raw = np.degrees(p-y)
        sleeve = np.degrees(retarget(p)-retarget(y))
        rows.append([abs(raw).mean(),abs(np.diff(raw,axis=0)).mean(),
                     abs(sleeve).mean(),abs(np.diff(sleeve,axis=0)).mean()])
    return np.array(rows)


def eligible(scores):
    baseline, candidate = scores.mean(axis=0)
    return bool(np.all(candidate < baseline) and np.all(scores[:,1,2] < scores[:,0,2]*1.10))


def select(data):
    tested=[]
    for c in product((.02,.06,.15), (.0001,.001,.01,.1), (0.,2.,6.,12.)):
        scores = np.array([evaluate(clip,fit(data[:i]+data[i+1:],c)) for i,clip in enumerate(data)])
        baseline, candidate = scores.mean(axis=0)
        score = float(np.mean(candidate/baseline))
        tested.append((not eligible(scores), score, c, scores))
    return min(tested,key=lambda item:item[:2])


def run(folder, dest, allow):
    dest.mkdir(exist_ok=False)
    train = clips(folder,18)
    rejected, score, c, cv = select(train)
    beta = fit(train,c)
    np.savez_compressed(dest/'residual.npz',beta=beta)
    digest = sha256((dest/'residual.npz').read_bytes()).hexdigest()
    report = dict(huber_ridge_deriv=c, weights_sha256=digest,
                  rows=['direct','residual'], cols=['arm_deg','arm_delta_deg','sleeve_deg','sleeve_delta_deg'],
                  actor18_mean=cv.mean(axis=0).tolist(), actor18_cv=cv.tolist(), actor18_pass=not rejected)
    print(c,score,digest,beta,cv.mean(axis=0),cv[:,1,2]/cv[:,0,2],not rejected,sep='\n')
    if allow and not rejected:
        val = clips(folder,19)
        regression = np.array([evaluate(clip,beta) for clip in val])
        report.update(actor19_mean=regression.mean(axis=0).tolist(),actor19_regression=regression.tolist(),
                      actor19_pass=eligible(regression))
        print(regression.mean(axis=0),regression[:,1,2]/regression[:,0,2],eligible(regression),sep='\n')
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bvh',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--regression',action='store_true')
    opts = parser.parse_args()
    run(opts.bvh,opts.output,opts.regression)