"""Selective multi-product aperture fine-tuning on verified human reaches.

Run python -B -m pilot.train_product_grip GRIP_CSV_DIR NEW_DIR
After recording the selection lock, use the same command with --historical SHA.
Only training and validation are read in the first run. A failed historical
check vetoes the whole frozen archive. Never retune on test measurements.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import reach_model as reach
from pilot import train_aperture as source
from pilot import train_phone_aux as verified
from pilot import train_grip as grip

# The phone and dice channels are out of scope. The cup is a timing proxy
# for touching an ear pad. Only its index channel is used in filming.py.
ACTIVE = ("bottle", "cup", "bar", "box")
GRID = [(p, ridge, huber) for p in (0, 2, 4)
        for ridge in (.0003, .003) for huber in (.35, 1.)]
GAINS = (.35, .7, 1.)
NAME = "reach_adaptive.npz"
ASSET = reach.ROOT/"assets"/"reach_best.npz"


def basis():
    # Shape-specific neurons saturated at -1 on every other family.
    n = len(ACTIVE)
    knots = np.linspace(.08, .96, 9)
    width = len(knots)
    w = np.zeros((3+len(reach.TYPES), n*width))
    w[0] = 6.
    b = np.tile(-6.*knots-36., n)
    for i, name in enumerate(ACTIVE):
        w[3+reach.TYPES.index(name), i*width:(i+1)*width] = 36.
    return w, b


def family(data, name):
    actors, labels, y, _ = data
    keep = labels == reach.TYPES.index(name)
    ids, _, counts = np.unique(actors[keep], return_inverse=True, return_counts=True)
    if len(ids) != len(np.unique(actors)) or counts.min() < 3:
        raise ValueError("Missing grasp trials")
    return actors[keep], y[keep, :, 2:]*5.


def fit(curve, data, features, kernel, config):
    """Huber regression around the deployed anchored path in cm.

    The trust schedule leaves early poses closer to the prior. Regularize
    curvature of the correction and third differences of the final path.
    """
    power, ridge, huber = config
    who, y = data
    actors, ids, counts = np.unique(who, return_inverse=True, return_counts=True)
    weights = 1./(len(actors)*counts[ids, None]*len(curve))
    base = (curve[:, 2:]-curve[-1, 2:]).clip(-1., 1.)*5.
    x = kernel @ features
    y = y-(kernel @ base)
    trust = reach.POINTS**power
    d2 = np.diff(x, 2, axis=0)
    d3 = np.diff(x, 3, axis=0)
    smooth = .6*(d2.T @ d2)+.2*(d3.T @ d3)
    penalty = ridge*np.eye(x.shape[1])+smooth+x.T @ ((1.-trust)[:, None]*x)/len(x)
    bias = .2*d3.T @ np.diff(kernel @ base, 3, axis=0)
    beta = np.zeros((x.shape[1], 4))
    for finger in range(4):
        target = y[:, :, finger]
        for _ in range(14):
            error = abs(x @ beta[:, finger]-target)
            w = weights*trust*np.minimum(1., huber/np.maximum(1.e-10, error))
            beta[:, finger] = np.linalg.solve(x.T @ (w.sum(0)[:, None]*x)+penalty,
                                              x.T @ (w*target).sum(0)-bias[:, finger])
    return beta/5.


def measure(curve, data, kernel):
    who, y = data
    people = np.unique(who)
    pred = curve[:, 2:]*5.
    anchored = (pred-pred[-1]).clip(-5., 5.)
    planned = kernel @ anchored
    errors = abs(planned-y)
    def by_person(err):
        return np.array([err[who == p].mean(axis=(0, 1)) for p in people])
    e = by_person(errors)
    jerk = np.mean(np.diff(planned, 3, axis=0)**2)**.5
    result = dict(planned_cm=float(e.mean()), linear_cm=float(by_person(abs(anchored-y)).mean()),
                  raw_cm=float(by_person(abs(pred-y)).mean()),
                  final_cm=float(by_person(errors[:, 40:]).mean()), jerk_cm=float(jerk),
                  people=dict(zip(map(str, people), e.mean(1).tolist())),
                  digits=dict(zip(source.NAMES, e.mean(0).tolist())))
    if not np.isfinite([*e.ravel(), jerk]).all():
        raise ValueError("Non-finite motion metrics")
    return result


def gate(old, new):
    failures = []
    if old["planned_cm"]-new["planned_cm"] < .005:
        failures.append("planned")
    for key in ("linear_cm", "raw_cm", "final_cm"):
        if new[key] > old[key]+1.e-10:
            failures.append(key)
    for actor, value in new["people"].items():
        if value > old["people"][actor]+1.e-10:
            failures.append("person"+actor)
    for finger, value in new["digits"].items():
        if value > old["digits"][finger]+.01:
            failures.append(finger)
    if new["jerk_cm"] > 1.05*old["jerk_cm"]:
        failures.append("jerk")
    return failures


def assemble(base, w, b, coefficients):
    a, c, v, z = base
    response = np.zeros((b.size, 6))
    response[:, 2:] = np.vstack(coefficients)
    gate_w = np.zeros((a.shape[0], len(ACTIVE)))
    gate_b = np.full(len(ACTIVE), -20.)
    gate_v = np.zeros((len(ACTIVE), 6))
    for i, name in enumerate(ACTIVE):
        gate_w[3+reach.TYPES.index(name), i] = 40.
        gate_v[i] = -((np.tanh(reach.inputs(name)[-1] @ w+b)+1.) @ response)/2.
    return (np.hstack((a, w, gate_w)), np.r_[c, b, gate_b],
            np.vstack((v, response, gate_v)), z+response.sum(0)+gate_v.sum(0))


def check(base, trial, selected):
    old = source.raw_pred(base)
    new = source.raw_pred(trial)
    np.testing.assert_allclose(new[:, :, :2], old[:, :, :2], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(new[:, -1], old[:, -1], atol=1.e-11, rtol=0.)
    for i, name in enumerate(reach.TYPES):
        if name not in selected:
            np.testing.assert_allclose(new[i], old[i], atol=1.e-11, rtol=0.)


def train(folder, out):
    t = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((reach.ROOT/"assets"/"reach_data.json").read_bytes())
    seen = set()
    tr = verified.load(folder, "train", manifest, seen)
    val = verified.load(folder, "validation", manifest, seen)
    if set(tr[0]) & set(val[0]):
        raise ValueError("Actor overlap")
    base = reach.load("best")
    kernel = grip.kernel()
    w, b = basis()
    width = len(b)//len(ACTIVE)
    selection = dict(dataset=manifest["commit"], reference=source.digest(ASSET),
                     split=source.SPLIT, train=tr[-1], validation=val[-1], test_read=False,
                     params=["power", "ridge", "huber_cm", "gain"], grid={}, selected={})
    coefficients = []
    for j, name in enumerate(ACTIVE):
        sl = slice(width*j, width*(j+1))
        x = reach.inputs(name)
        raw = reach.infer(x, base)
        hidden = np.tanh(x @ w[:, sl]+b[sl])
        f = hidden-hidden[-1]
        training, valid = family(tr, name), family(val, name)
        ref = measure(raw, valid, kernel)
        records, candidates = [], []
        for params in GRID:
            beta = fit(raw, training, f, kernel, params)
            if name == "cup":
                beta[:, 1:] = 0.
            for gain in GAINS:
                curve = raw.copy()
                curve[:, 2:] += f @ (gain*beta)
                result = measure(curve, valid, kernel)
                failed = gate(ref, result)
                records.append(dict(config=[*params, gain], failed=failed, validation=result))
                if not failed:
                    candidates.append((result["planned_cm"], len(records)-1, gain*beta))
        selection["grid"][name] = dict(baseline=ref, trials=records)
        if candidates:
            value, idx, best = min(candidates, key=lambda entry: entry[0])
            selection["selected"][name] = idx
            coefficients.append(best)
            print(name, len(candidates), idx, round(ref["planned_cm"], 6), round(value, 6))
        else:
            coefficients.append(np.zeros((width, 4)))
            print(name, "bypass")
    if selection["selected"]:
        model = assemble(base, w, b, coefficients)
        check(base, model, selection["selected"])
        np.savez_compressed(out/NAME, **dict(zip(source.FIELDS, model)))
        selection["candidate"] = source.digest(out/NAME)
        selection["scores"] = {}
        for key, data in (("train", tr), ("validation", val)):
            selection["scores"][key] = dict(reference=grip.measure(base, data, kernel),
                                             candidate=grip.measure(model, data, kernel))
    selection["seconds"] = perf_counter()-t
    source.dump(out/"selection.json", selection)
    print("Selection lock", source.digest(out/"selection.json"))
    print("Weights", selection.get("candidate"))


def historical(folder, out, lock):
    path = out/"selection.json"
    if (out/"historical.json").exists() or source.digest(path) != lock:
        raise ValueError("Selection already audited or changed")
    selection = json.loads(path.read_bytes())
    if (source.digest(ASSET) != selection["reference"] or not selection["selected"]
            or source.digest(out/NAME) != selection["candidate"]):
        raise ValueError("Incorrect checkpoint")
    base = reach.load("best")
    with np.load(out/NAME, allow_pickle=False) as z:
        model = tuple(z[k] for k in source.FIELDS)
    check(base, model, selection["selected"])
    groups, commit = source.load_data(folder, reach.ROOT)
    if commit != selection["dataset"] or source.SPLIT != selection["split"]:
        raise ValueError("Data source changed")
    test = groups["test"]
    kernel = grip.kernel()
    report = dict(lock=lock, candidate_sha256=selection["candidate"],
                  reference=grip.measure(base, test, kernel),
                  candidate=grip.measure(model, test, kernel), groups={}, failed=[])
    for name in selection["selected"]:
        data = family(test, name)
        x = reach.inputs(name)
        before = measure(reach.infer(x, base), data, kernel)
        after = measure(reach.infer(x, model), data, kernel)
        report["groups"][name] = dict(reference=before, candidate=after)
        for failure in gate(before, after):
            report["failed"].append(name+"/"+failure)
    report["passed"] = not report["failed"]
    report["controls"] = source.diff_controls(base, model)
    source.dump(out/"historical.json", report)
    for name, data in report["groups"].items():
        print(name, data["reference"]["planned_cm"], data["candidate"]["planned_cm"])
    print("Failures", report["failed"])


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Training requires non-optimized Python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--historical", metavar="SHA256")
    args = parser.parse_args()
    if args.historical:
        historical(args.folder, args.out, args.historical)
    else:
        train(args.folder, args.out)
