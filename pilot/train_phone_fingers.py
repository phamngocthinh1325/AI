"""Train the four aperture outputs for the flat-object reach head on CPU.

Run: python -B -m pilot.train_phone_fingers VERIFIED_CSV_DIR NEW_OUTPUT
The optional --historical LOCK_SHA256 command evaluates one frozen selection
from the first run, without trying another model if it fails the veto checks.
No network, model activation or writes to an existing model.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

import phone_reach as phone
import reach_model as reach
from pilot import train_aperture as source
from pilot import train_phone_aux as aux
from pilot.train_phone_reach import PROJECT, score, subset

GRID = [(power, ridge, smooth, huber_cm)
        for power in (0, 2, 4)
        for ridge in (.0003, .003)
        for smooth in (.01, .25)
        for huber_cm in (.5, None)]
NAME = "phone_fingers.npz"


def restore(path, digest):
    if source.digest(path) != digest:
        raise ValueError("Checkpoint digest mismatch")
    with np.load(path, allow_pickle=False) as z:
        weights = tuple(z[k] for k in phone.KEYS)
    phone.controls(weights)
    return weights


def fit(base, data, power, ridge, smooth, huber_cm):
    """Robust regression in the same contact-relative basis used at runtime.

    Concentrate the measurements near contact, where the object constrains
    hand shape. Retain the prior earlier in the motion when grasps depend
    more on the initial pose. Penalize third differences on the prediction.
    """
    people, y = data
    actors, ids, count = np.unique(people, return_inverse=True, return_counts=True)
    wt = 1./(count[ids, None]*len(actors)*len(reach.POINTS))
    w, b, v, offset = base
    hidden = np.tanh(reach.inputs("plank") @ w+b)
    features = hidden-hidden[-1]
    features[:3], features[-3:] = features[0], features[-1]
    x = PROJECT @ features
    d3 = np.diff(x, 3, axis=0)
    trust = reach.POINTS**power
    anchor = x.T @ ((1.-trust)[:, None]*x) / len(x)
    penalty = ridge*np.eye(x.shape[1])+anchor+smooth*d3.T @ d3
    updated = v.copy()
    for k in range(2, 6):
        residual = y[:, :, k]-x @ v[:, k]
        delta = np.zeros(x.shape[1])
        bias = smooth*d3.T @ (d3 @ v[:, k])
        for _ in range(1 if huber_cm is None else 15):
            weight = wt*trust
            if huber_cm is not None:
                err_cm = 5.*abs(residual-x @ delta)
                weight = weight*np.minimum(1., huber_cm/np.maximum(err_cm, 1.e-12))
            gram = x.T @ (weight.sum(0)[:, None]*x)
            delta = np.linalg.solve(gram+penalty, x.T @ (weight*residual).sum(0)-bias)
        updated[:, k] += delta
    return w, b, updated, offset


def evaluate(weights, data):
    pred = PROJECT @ phone.controls(weights)
    people, y = data
    result = score(pred, data)
    err = abs(y[:, :, 2:]-pred[:, 2:])*5.
    actors = np.unique(people)
    by_digit = np.stack([err[people==a].mean(axis=(0, 1)) for a in actors]).mean(0)
    result["digit_cm"] = dict(zip(source.NAMES, map(float, by_digit)))
    result["last_third_cm"] = float(np.mean([err[people==a, 40:].mean() for a in actors]))
    result["third_difference_rms_cm"] = float(np.mean(np.diff(pred[:, 2:]*5., 3, axis=0)**2)**.5)
    result["trials"] = len(people)
    return result


def gate(ref, cand):
    failed = []
    if ref["aperture_cm"] - cand["aperture_cm"] < .005:
        failed.append("no_material_gain")
    if cand["last_third_cm"] > ref["last_third_cm"]:
        failed.append("last_third")
    if cand["third_difference_rms_cm"] > .95*ref["third_difference_rms_cm"]:
        failed.append("third_difference")
    for k, (_, err) in cand["by_actor"].items():
        if err > ref["by_actor"][k][1]:
            failed.append("actor_"+k)
    for k, err in cand["digit_cm"].items():
        if err > ref["digit_cm"][k]+.015:
            failed.append(k)
    if any(ref[k] != cand[k] for k in ("palm_pct", "wrist_pct")):
        failed.append("changed_progress")
    return failed


def train(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    t = perf_counter()
    base = restore(phone.SHARED, phone.SHARED_SHA256)
    manifest = json.loads((reach.ROOT/"assets/reach_data.json").read_bytes())
    seen = set()
    tr = subset(aux.load(folder, "train", manifest, seen))
    val = subset(aux.load(folder, "validation", manifest, seen))
    reference = evaluate(base, val)
    runs = []
    weights = []
    for config in GRID:
        trial = fit(base, tr, *config)
        np.testing.assert_array_equal(phone.controls(trial)[:, :2], phone.controls(base)[:, :2])
        result = evaluate(trial, val)
        runs.append(dict(parameters=config, result=result, failed=gate(reference, result)))
        weights.append(trial)
    ok = [i for i, run in enumerate(runs) if not run["failed"]]
    chosen = min(ok, key=lambda i: runs[i]["result"]["aperture_cm"], default=None)
    record = dict(dataset=manifest["commit"], split=source.SPLIT, reference_sha256=phone.SHARED_SHA256,
                  reference=reference, validation=runs, parameters=["power", "ridge", "smooth", "huber_cm"],
                  selected=chosen, train_reference=evaluate(base, tr), test_read=False)
    if chosen is not None:
        candidate = weights[chosen]
        np.savez_compressed(out/NAME, **dict(zip(phone.KEYS, candidate)))
        record.update(candidate_sha256=source.digest(out/NAME), train_candidate=evaluate(candidate, tr),
                      changed=int(np.count_nonzero(base[2] != candidate[2])))
    record.update(seconds=perf_counter()-t)
    source.dump(out/"selection.json", record)
    print(len(ok), "eligible, selected", chosen)
    print("Lock SHA256", source.digest(out/"selection.json"))


def historical(folder, out, lock):
    if not __debug__:
        raise ValueError("Cannot disable dataset integrity checks")
    if (out/"historical.json").exists():
        raise FileExistsError(out/"historical.json")
    path = out/"selection.json"
    if source.digest(path) != lock:
        raise ValueError("Wrong selection lock")
    selection = json.loads(path.read_bytes())
    i = selection["selected"]
    if i is None or selection["validation"][i]["failed"]:
        raise ValueError("No eligible model")
    base = restore(phone.SHARED, selection["reference_sha256"])
    candidate = restore(out/NAME, selection["candidate_sha256"])
    np.testing.assert_array_equal(phone.controls(candidate)[:, :2], phone.controls(base)[:, :2])
    groups, commit = source.load_data(folder, reach.ROOT)
    if commit != selection["dataset"] or source.SPLIT != selection["split"]:
        raise ValueError("Different dataset")
    test = subset(groups["test"])
    ref = evaluate(base, test)
    trial = evaluate(candidate, test)
    failed = gate(ref, trial)
    result = dict(reference=ref, candidate=trial, failed=failed, passed=not failed,
                  lock=lock, candidate_sha256=selection["candidate_sha256"])
    source.dump(out/"historical.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--historical", metavar="LOCK_SHA256")
    args = p.parse_args()
    if args.historical:
        historical(args.folder, args.out, args.historical)
    else:
        train(args.folder, args.out)
