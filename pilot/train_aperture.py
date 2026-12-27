"""Fit and evaluate a CPU-only, additive residual on four grip-aperture outputs.
Run from the project root: python -B -m pilot.train_aperture DATA NEW_RESULTS_DIR [--gl]
Requires the 20 local CSVs listed in assets/reach_data.json, NumPy, SciPy and
the project test dependencies. Dataset license: assets/GRASP_LICENSE.txt.
Writes only to a fresh external results directory. Does not install weights.
The historical test subjects have already been evaluated on earlier models.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import time

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep the training checks enabled.")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / ".deps"))

import numpy as np

SPLIT = {"train": [0, 1, 4, 5, 6, 7], "validation": [8, 9], "test": [10, 11]}
FIELDS = ("w", "b", "v", "offset")
# Fixed before any validation or test scoring. Delta in cm (None = squared loss).
GRID = [(d, lam) for d in (.35, 1.25, None) for lam in (.0003, .003, .03)]
NAMES = ('index','middle','ring','little')

def dump(path, data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def load_data(path, root):
    from download_reach import verified
    from train_reach import read_trials, normalize
    from reach_model import TYPES
    manifest = json.loads((root/'assets'/'reach_data.json').read_bytes())
    members = [a for ids in SPLIT.values() for a in ids]
    assert len(members) == len(set(members))
    taken = set()
    groups = {}
    for part, ids in SPLIT.items():
        records = []
        counts = Counter()
        rejected = Counter()
        for actor in ids:
            for task in (1,3):
                file=path/f'Task{task}_Reaching_User{actor}.csv'
                with file.open('rb') as f:
                    verified(f,manifest['files'][file.name],file.name)
                for label, raw in read_trials(file, actor):
                    y=normalize(raw)
                    if y is None:
                        rejected[actor]+=1
                        continue
                    # No identical normalized movement in any partition.
                    key=sha256(y.astype('<f8').tobytes()).hexdigest()
                    if key in taken: raise ValueError('duplicated trajectory')
                    taken.add(key)
                    counts[actor] += 1
                    records.append((actor,TYPES.index(label),y))
        assert set(counts)==set(ids)
        actors,labels,Y=[np.stack(group) for group in zip(*records)]
        assert Y.shape==(len(records),61,6) and np.isfinite(Y).all()
        assert set(labels)==set(range(len(TYPES)))
        groups[part]=(actors,labels,Y,dict(n=len(records),N_by_actor=dict(counts),rejected=dict(rejected)))
    return groups, manifest['commit']

def raw_pred(weights):
    import reach_model as r
    return np.stack([r.infer(r.inputs(k),weights) for k in r.TYPES])

def render_pred(p):
    x=p.copy()
    a=np.maximum.accumulate(x[:,:,:2],axis=1)
    x[:,:,:2]=(a-a[:,0:1])/(a[:,-1:]-a[:,0:1])
    x[:,:,2:]-=x[:,-1:,2:].copy()
    return x.clip(-1,1)

def fit(baseline,train,delta_cm,lam, *, gains=None):
    """Tanh features for time gated to one grasp family. IRLS estimates just
    the four outputs in cm, then converts to the model's 5 cm units.
    Other existing weights and the first two output columns are frozen.
    """
    import reach_model as r
    actors,labels,Y,_=train
    base=raw_pred(baseline)
    knots=np.linspace(.05,.95,9)
    n=len(knots)
    k=len(r.TYPES)
    W=np.zeros((9,n*k))
    b=np.zeros(n*k)
    V=np.zeros((n*k,6))
    slope=7.
    for j,kind in enumerate(r.TYPES):
        sl=slice(n*j,n*(j+1))
        W[0,sl]=slope
        W[3+j,sl]=36.
        b[sl]=-slope*knots-36.
        H=np.tanh(r.inputs(kind)@W[:,sl]+b[sl])+1.
        # Difference from time=1. The correction approaches 0 exactly at contact.
        # A class-only intercept column fixes each endpoint in the exported net.
        F=H-H[-1]
        idx=labels==j
        residual=(Y[idx,:,2:]-base[j,:,2:])*5.
        subjects,inv,cnt=np.unique(actors[idx],return_counts=True,return_inverse=True)
        sample=1./(len(subjects)*cnt[inv]*len(F))
        # Penalize adjacent changes to constrain high-frequency variation.
        penalty=lam*np.eye(n)+.8*np.diff(F,2,axis=0).T@np.diff(F,2,axis=0)
        for d in range(4):
            y=residual[:,:,d]
            beta=np.zeros(n)
            for _ in range(1 if delta_cm is None else 15):
                diff=F@beta-y
                w=sample[:,None]
                if delta_cm is not None:
                    w=w*np.minimum(1.,delta_cm/np.maximum(abs(diff),1.e-12))
                else:
                    w=np.broadcast_to(w,y.shape)
                beta=np.linalg.solve(F.T@(w.sum(0)[:,None]*F)+penalty,F.T@(w*y).sum(0))
            V[sl,2+d]=beta/5.
        if gains is not None:
            # Recompute the endpoint intercepts below after scaling each family.
            V[sl,2:]*=gains[j]
    gateW=np.zeros((9,k))
    gateW[3:]=40*np.eye(k)
    gateB=np.full(k,-20.)
    gateV=np.zeros((k,6))
    for j,kind in enumerate(r.TYPES):
        x=r.inputs(kind)
        gateV[j]=-((np.tanh(x[-1]@W+b)+1)@V)/2.
    a,c,v,d=baseline
    weights=(np.hstack((a,W,gateW)),np.r_[c,b,gateB],
             np.vstack((v,V,gateV)),d+V.sum(0)+gateV.sum(0))
    diff=raw_pred(weights)-base
    np.testing.assert_allclose(diff[:,:,:2],0.,atol=1.e-11)
    np.testing.assert_allclose(diff[:,-1,:],0.,atol=1.e-11)
    assert all(np.isfinite(x).all() for x in weights)
    return weights

def objective(pred,set_):
    # Equal actor weight. Use all six proxy types. Match both the raw
    # predicted aperture and the anchored/clipped signals used by pickup.
    actors,labels,Y,_=set_
    raw=abs(pred[labels,:,2:]-Y[:,:,2:])*5.
    anchored=abs(render_pred(pred)[labels,:,2:]-Y[:,:,2:])*5.
    return float(np.mean([(.5*raw[a==actors]+.5*anchored[a==actors]).mean()
                          for a in np.unique(actors)]))

def evaluate(pred,set_):
    import reach_model as r
    actors,labels,Y,_=set_
    delta=pred[labels]-Y
    raw=abs(delta[:,:,2:])*5.
    anchored=abs(render_pred(pred)[labels,:,2:]-Y[:,:,2:])*5.
    return dict(raw_mae_cm=float(raw.mean()),anchored_mae_cm=float(anchored.mean()),
        mse=float((delta**2).mean()),approach_mae_pct=float(abs(delta[:,:,:2]).mean()*100),
        score_cm=objective(pred,set_),
        actor_mae_cm={str(k):float(raw[actors==k].mean()) for k in np.unique(actors)},
        object_mae_cm={k:float(raw[labels==i].mean()) for i,k in enumerate(r.TYPES)},
        anchored_object_mae_cm={k:float(anchored[labels==i].mean()) for i,k in enumerate(r.TYPES)},
        finger_mae_cm={k:float(raw[:,:,i].mean()) for i,k in enumerate(NAMES)})

@contextmanager
def use_model(model):
    import reach_model as r
    import pickup
    old=r.load
    pickup.profile.cache_clear()
    r.load=lambda name: model
    try: yield
    finally:
        r.load=old
        pickup.profile.cache_clear()

def controls(model):
    from pickup import plan_grasp, pose, geometry
    from test_pickup import CASES,silhouette
    import reach_model as r
    with use_model(model):
        np.testing.assert_allclose(np.stack([r.trajectory(k) for k in r.TYPES]),
            render_pred(raw_pred(model)),atol=1.e-11)
        samples={}
        for k in CASES:
            piece=silhouette(k)
            g=plan_grasp(piece,k)
            assert g['accepted']
            geo=geometry(piece,k)
            for name,grasp in [('planned',g),('legacy',None)]:
                a=np.array([pose(k,geo,s,grasp) for s in np.linspace(0,1,301)])
                assert np.isfinite(a).all()
                np.testing.assert_allclose(a[a[:,12]>.001,13:],0.,atol=1.e-10)
                samples[k+'_'+name]=a
        return samples

def diff_controls(baseline,chosen):
    result={}
    before=controls(baseline)
    after=controls(chosen)
    for k,v in before.items():
        delta=after[k]-v
        assert np.allclose(delta[:,:13],0.,atol=1.e-10)
        result[k]=dict(frames=len(v),non_digit_max_abs=float(abs(delta[:,:13]).max()),
                 digit_max_cm=float(abs(delta[:,13:]).max()*5),
                 held_digit_max_cm=float(abs(delta[v[:,12]>.001,13:]).max()*5))
    return result

def gl_checks(model):
    import unittest
    from io import StringIO
    from test_grasp_v3 import GraspPlanning
    from test_pickup import PickupTests
    from scenes import Camera
    with use_model(model):
        cam=Camera((720,1280))
        try: info={k:cam.ctx.info.get(k) for k in ('GL_RENDERER','GL_VENDOR','GL_VERSION')}
        finally: cam.close()
        suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                                  for cls in (GraspPlanning,PickupTests))
        out=StringIO()
        r=unittest.TextTestRunner(stream=out,verbosity=2).run(suite)
        return dict(gl=info,n=r.testsRun,passed=r.wasSuccessful(),skipped=len(r.skipped),log=out.getvalue())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--gl',action='store_true')
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    folder=args.output.resolve()
    if folder.is_relative_to(root): raise SystemExit('For safety use a fresh directory outside the project')
    folder.mkdir(parents=True,exist_ok=False)
    import reach_model as r
    import scipy
    tic=time.monotonic()
    data,commit=load_data(args.dataset,root)
    baseline=r.load('best')
    basepred=raw_pred(baseline)
    all_scores=[]
    models=[]
    for delta,lam in GRID:
        w=fit(baseline,data['train'],delta,lam)
        models.append(w)
        y=raw_pred(w)
        all_scores.append(dict(delta_cm=delta,ridge=lam,train=objective(y,data['train']),
                               validation=objective(y,data['validation'])))
    i=min(range(len(GRID)),key=lambda j:all_scores[j]['validation'])
    model=models[i]
    chk=folder/'reach_aperture_trial.npz'
    np.savez_compressed(chk,**dict(zip(FIELDS,model)))
    with np.load(chk,allow_pickle=False) as npz:
        frozen=tuple(npz[k] for k in FIELDS)
    selection=dict(status='offline_candidate_only',baseline_sha256=digest(root/'assets/reach_best.npz'),
                 dataset_commit=commit,split=SPLIT,shapes=[list(a.shape) for a in frozen],
                 score='50% raw + 50% anchored and clipped MAE cm, equal weight for each subject',
                 baseline_validation=objective(basepred,data['validation']),
                 grid=all_scores,selected_index=i,weights_sha256=digest(chk),
                 train_and_load_s=round(time.monotonic()-tic,3))
    dump(folder/'selection.json',selection)  # selection is frozen before evaluating test
    pred=raw_pred(frozen)
    details={}
    for k,part in data.items():
        orig,new=evaluate(basepred,part),evaluate(pred,part)
        changes={}
        for group in ['object_mae_cm','anchored_object_mae_cm','actor_mae_cm','finger_mae_cm']:
            changes[group]={name:value-orig[group][name] for name,value in new[group].items()}
        details[k]=dict(split=part[-1],shipped=orig,candidate=new,changes=changes)
        print(k,part[-1],orig['raw_mae_cm'],new['raw_mae_cm'],orig['anchored_mae_cm'],new['anchored_mae_cm'],flush=True)
    report=dict(selection=selection,metrics=details,versions=dict(python=sys.version,scipy=scipy.__version__,numpy=np.__version__),
                note='Subjects 10/11 were used for the historical model. This is a regression test, not a fresh population or evidence of video realism.')
    dump(folder/'metrics.json',report)
    result=diff_controls(baseline,frozen)
    dump(folder/'controls.json',result)
    print('contact verified, controls',len(result),flush=True)
    if args.gl:
        results=gl_checks(frozen)
        dump(folder/'gl_checks.json',results)
        print(results,flush=True)
        if not results['passed']: raise SystemExit(2)

if __name__=='__main__': main()
