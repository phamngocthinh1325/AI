"""Learn reach dynamics through the deployed Bernstein interpolation.

python -B -m pilot.train_phone_motion VERIFIED_CSV_DIR NEW_OUTPUT
python -B -m pilot.train_phone_motion VERIFIED_CSV_DIR NEW_OUTPUT --historical LOCK_SHA256

Use a previously frozen split by subject. This learns reaching only. The
dataset has no take-over, phone-to-ear or touchscreen strokes. The two
output groups are independent. Historical regression may only veto each
whole group and keep its deployed values. No runtime model is overwritten.
"""
import argparse
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"

import numpy as np
import phone_reach as phone
import reach_model as reach
from pilot import train_aperture as source
from pilot import train_phone_aux as aux
from pilot import train_phone_fingers as finger
from pilot.train_phone_reach import PROJECT, subset

NAME = "phone_motion.npz"
GROUPS = {"approach": range(2), "aperture": range(2,6)}
# Shape-conditional transfer only on timing. Speed curves are normalized
# separately per trial. Ratio is the weight of one flat trial compared to
# one bar or dice trial. The four apertures use flat trials exclusively.
PARAMS = ("flat_weight", "power", "ridge", "jerk", "slope", "bandwidth")
GRID = {
    "approach": list(product((1., 2., 3., 4., 5.), (0,), (.00003,.0003), (1.,2.,3.),
                             (1.,3.), (.01,.04,None))),
    "aperture": list(product((1.,), (2,4,8), (.0003,.003), (1.5,3.,4.5,6.),
                             (0.,), (.10,.25))),
}


def fit(base, data, channels, flat_weight, power, ridge, jerk, slope, bandwidth):
    """Fit in the runtime basis, penalizing final jerk including rest frames."""
    people, labels, y, _ = data
    target = reach.TYPES.index("plank")
    shapes = [target] if 0 not in channels else [target,reach.TYPES.index("bar"),reach.TYPES.index("dice")]
    take = np.isin(labels,shapes)
    people, labels, y = people[take], labels[take], y[take]
    actors, ids = np.unique(people, return_inverse=True)
    relative = np.where(labels==target, flat_weight, 1.)
    count = np.bincount(ids,weights=relative)
    weight = relative/(count[ids]*len(actors)*len(reach.POINTS))
    w, b, v, offset = base
    hidden = np.tanh(reach.inputs("plank") @ w+b)
    estimated = hidden @ v+offset
    vector = hidden[-1]-hidden[0]
    null = np.eye(len(vector))-np.outer(vector, vector)/(vector @ vector)
    prior = PROJECT @ phone.controls(base)
    updated = v.copy()
    for k in channels:
        if k < 2:
            # The nullspace update leaves the raw span unchanged.
            f = (hidden-hidden[0]) @ null/(estimated[-1,k]-estimated[0,k])
        else:
            f = hidden-hidden[-1]
        f[:3], f[-3:] = f[0], f[-1]
        x = PROJECT @ f
        z = prior[:,k]
        d3 = np.diff(np.pad(x, ((3,3),(0,0)), mode="edge"), n=3, axis=0)
        j = np.diff(np.pad(z, 3, mode="edge"), n=3)
        wt = reach.POINTS**power
        penalty = (ridge*np.eye(len(vector)) + jerk*d3.T @ d3 +
                   x.T @ ((1.-wt)[:,None]*x)/len(x))
        residual = y[:,:,k]-z
        dx, dr = np.diff(x, axis=0), np.diff(residual, axis=1)
        penalty += slope*dx.T @ dx
        rhs = slope*dx.T @ np.average(dr, axis=0, weights=weight) - jerk*d3.T @ j
        delta = np.zeros(len(vector))
        for _ in range(1 if bandwidth is None else 12):
            phi = weight[:,None]*wt
            if bandwidth is not None:
                phi = phi*np.minimum(1., bandwidth/np.maximum(abs(residual-x @ delta), 1.e-12))
            gram = x.T @ (phi.sum(0)[:,None]*x)
            delta = np.linalg.solve(gram+penalty, rhs+x.T @ (phi*residual).sum(0))
        updated[:,k] += null @ delta if k < 2 else delta
    return w,b,updated,offset


def rms(x):
    return float(np.mean(x*x)**.5)


def evaluate(weights, data):
    pred = PROJECT @ phone.controls(weights)
    people,y = data
    result = finger.evaluate(weights, data)
    v = abs(np.diff(y-pred,axis=1))*60.
    speed = np.stack([v[people==actor].mean(axis=(0,1)) for actor in np.unique(people)]).mean(0)
    d3 = np.diff(np.pad(pred, ((3,3),(0,0)),mode='edge'),n=3,axis=0)
    result.update(phase_speed=float(speed[:2].mean()), digit_speed_cm=float(speed[2:].mean()*5.),
                  approach_jerk=rms(d3[:,:2]), aperture_jerk_cm=rms(d3[:,2:]*5.),
                  internal_jerk=rms(d3[3:-3,:2]))
    phases=np.linspace(0.,1.,31)
    video=np.stack([phone.basis(t) for t in phases]) @ phone.controls(weights)
    j3=np.diff(np.pad(video, ((3,3),(0,0)),mode='edge'),n=3,axis=0)
    result.update(approach_30=rms(j3[:,:2]), aperture_30_cm=rms(j3[:,2:]*5.),
                  speed_peak=float(np.max(np.diff(video[:,:2],axis=0))*30.),
                  max_joint_delay=float(abs(video[:,1]-video[:,0]).max()))
    return result



def gate(group, old, new):
    # Same vetoes at selection and independent regression. Allow small
    # actor variation, but never buy smoothness by freezing a hand.
    failed=[]
    if group=="approach":
        if new["approach_pct"] > old["approach_pct"] + .01:
            failed.append("progress")
        for field in ("wrist_pct","palm_pct"):
            if new[field] > old[field]+.025:
                failed.append(field)
        if new["phase_speed"] > old["phase_speed"]:
            failed.append("speed")
        if new["speed_peak"] > 1.06*old["speed_peak"] or new["max_joint_delay"] > .018:
            failed.append("trajectory")
        index, tolerance = 0,.035
        jerk_fields = ("approach_jerk","approach_30","internal_jerk")
        ratio = .95
    else:
        if new["aperture_cm"] > old["aperture_cm"]-.002:
            failed.append("aperture")
        if new["last_third_cm"] > old["last_third_cm"]-.005:
            failed.append("contact")
        if new["digit_speed_cm"] > old["digit_speed_cm"]:
            failed.append("speed")
        for k, error in new["digit_cm"].items():
            if error > old["digit_cm"][k]+.015:
                failed.append(k)
        index, tolerance = 1,.006
        jerk_fields = ("aperture_jerk_cm","aperture_30_cm","third_difference_rms_cm")
        ratio = .90
    for field in jerk_fields:
        if new[field] > ratio*old[field]:
            failed.append(field)
    for k, errors in old["by_actor"].items():
        if new["by_actor"][k][index] > errors[index] + tolerance:
            failed.append("actor_"+k)
    return failed


def loss(group, old, new):
    # Validation only. Progress error, velocity error and jerk normalized
    # to the deployed model. Preserve the final third of finger closure.
    if group=="approach":
        terms={"approach_pct":1., "phase_speed":.5, "approach_30":.04}
    else:
        terms={"aperture_cm":1., "last_third_cm":.35, "digit_speed_cm":.3, "aperture_30_cm":.025}
    return sum(scale*new[k]/old[k] for k,scale in terms.items())


def reference():
    return finger.restore(phone.FINGERS, phone.FINGER_SHA256)


def train(folder, out):
    out.mkdir(exist_ok=False,parents=True)
    started = perf_counter()
    base = reference()
    manifest = json.loads((reach.ROOT/"assets/reach_data.json").read_bytes())
    seen=set()
    training=aux.load(folder,"train",manifest,seen)
    flat=subset(training)
    val=subset(aux.load(folder,"validation",manifest,seen))
    old=evaluate(base,val)
    within=evaluate(base,flat)
    candidate=tuple(x.copy() for x in base)
    record=dict(reference_sha256=phone.FINGER_SHA256,params=PARAMS,
                dataset=manifest["commit"],split=source.SPLIT,train_counts=training[3],
                training_base=within,validation_base=old,test_read=False,runs={},chosen={})
    for group, channels in GROUPS.items():
        scores=[]
        choices=[]
        for params in GRID[group]:
            trial=fit(base,training,channels,*params)
            new=evaluate(trial,val)
            checks=gate(group,old,new)
            # Reject changes that hurt flat-object training accuracy by
            # over 0.5%, even if they appear to help both validation actors.
            train_score=evaluate(trial,flat)
            for key in (("approach_pct","phase_speed") if group=="approach" else ("aperture_cm","digit_speed_cm")):
                if train_score[key]>1.005*within[key]:
                    checks.append("training_"+key)
            objective=loss(group,old,new)
            scores.append(dict(params=params,validation=new,failed=checks,objective=objective))
            if not checks:
                choices.append((objective, len(scores)-1, trial))
        record["runs"][group]=scores
        print(group,len(choices),"of",len(scores),"eligible",flush=True)
        if choices:
            _, i, best=min(choices,key=lambda row:row[0])
            record["chosen"][group]=i
            candidate[2][:,channels]=best[2][:,channels]
    if record["chosen"]:
        np.savez_compressed(out/"locked.npz",**dict(zip(phone.KEYS,candidate)))
        record.update(locked_sha256=source.digest(out/"locked.npz"),
                      training=evaluate(candidate,flat),validation=evaluate(candidate,val))
    record["seconds"]=perf_counter()-started
    source.dump(out/"selection.json",record)
    print("Selected",record["chosen"], "Lock",source.digest(out/"selection.json"))


def historical(folder,out,lock):
    if not __debug__:
        raise ValueError("Use normal Python assertions for dataset validation")
    if (out/"historical.json").exists() or (out/NAME).exists():
        raise FileExistsError(out)
    if source.digest(out/"selection.json")!=lock:
        raise ValueError("Wrong selection lock")
    record=json.loads((out/"selection.json").read_bytes())
    if not record["chosen"] or record["reference_sha256"]!=phone.FINGER_SHA256:
        raise ValueError("Missing selection or changed reference")
    base=reference()
    trial=finger.restore(out/"locked.npz",record["locked_sha256"])
    for i in (0,1,3):
        np.testing.assert_array_equal(base[i],trial[i])
    for group,i in record["chosen"].items():
        if record["runs"][group][i]["failed"] or gate(group,record["validation_base"],record["validation"]):
            raise ValueError("Ineligible group")
    groups,commit=source.load_data(folder,reach.ROOT)
    if record["dataset"]!=commit or record["split"]!=source.SPLIT:
        raise ValueError("Dataset changed")
    test=subset(groups["test"])
    ref=evaluate(base,test)
    score=evaluate(trial,test)
    veto={group:gate(group,ref,score) for group in record["chosen"]}
    accepted=[group for group,issues in veto.items() if not issues]
    result=dict(reference=ref,locked=score,veto=veto,passed=bool(accepted),accepted=accepted,lock=lock)
    if accepted:
        final=tuple(x.copy() for x in base)
        for group in accepted:
            channels=GROUPS[group]
            final[2][:,channels]=trial[2][:,channels]
        np.savez_compressed(out/NAME,**dict(zip(phone.KEYS,final)))
        result.update(candidate_sha256=source.digest(out/NAME),candidate=evaluate(final,test),
                      changed=int(np.count_nonzero(final[2]!=base[2])))
    source.dump(out/"historical.json",result)
    print("Accepted",accepted,"vetoes",veto,"SHA256",result.get("candidate_sha256"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--historical",metavar="LOCK_SHA256")
    args=parser.parse_args()
    if args.historical:
        historical(args.folder,args.out,args.historical)
    else:
        train(args.folder,args.out)
