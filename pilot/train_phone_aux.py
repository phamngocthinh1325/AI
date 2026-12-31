"""Offline transfer of human approach timing across six measured object shapes.

Run python -m pilot.train_phone_aux GRIP_CSV_DIR NEW_OUTPUT from the project.
Does not read historical test CSVs or overwrite active model weights.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import phone_reach as phone
import reach_model as reach
from download_reach import verified
from pilot import train_aperture as source
from train_reach import normalize, read_trials

if __package__:
    from . import train_phone_reach as prior
else:
    import train_phone_reach as prior

OBJECTS = reach.TYPES
TARGET = OBJECTS.index("plank")
# Prior ridge optimum frozen, two independent axes for this experiment.
GRID = [(share, smooth) for share in (.10, .25, .50) for smooth in (.25, 1., 4.)]
RIDGE = .0003


def load(folder, split, manifest, seen):
    people = source.SPLIT[split]
    if split not in ("train", "validation") or set(people).intersection(source.SPLIT["test"]):
        raise ValueError("Separate test participants are not part of this experiment.")
    records = []
    for actor in people:
        for task in (1, 3):
            path = folder/f"Task{task}_Reaching_User{actor}.csv"
            with path.open("rb") as stream:
                verified(stream, manifest["files"][path.name], path.name)
            for label, raw in read_trials(path, actor):
                y = normalize(raw)
                if y is None:
                    continue
                key = sha256(y.astype("<f8").tobytes()).hexdigest()
                if key in seen:
                    raise ValueError("Duplicate trajectory")
                seen.add(key)
                records.append((actor, OBJECTS.index(label), y))
    users, labels, y = [np.stack(field) for field in zip(*records)]
    count = Counter((int(u), int(k)) for u,k in zip(users, labels))
    if (len(count) != len(people)*len(OBJECTS) or y.shape != (len(users), 61, 6)
            or not np.isfinite(y).all()):
        raise ValueError("Missing or invalid reach trials")
    return users, labels, y, {label: int(sum(labels==idx)) for idx, label in enumerate(OBJECTS)}


def tangent(weights, name, k):
    """Linearize normalized displacement, freezing the endpoint span."""
    w, b, v, offset = weights
    features = np.tanh(reach.inputs(name) @ w+b)
    value = features @ v[:, k] + offset[k]
    span = value[-1]-value[0]
    if span <= .65:
        raise ValueError("Insufficient displacement")
    ref = (value-value[0])/span
    f = (features-features[0]-ref[:, None]*(features[-1]-features[0]))/span
    f[:3] = f[-3:] = 0.
    ref[:3], ref[-3:] = 0., 1.
    return prior.PROJECT @ f, prior.PROJECT @ ref


def fit(base, data, share, smooth):
    """Optimize a shared 40x2 head. Equal actors within each object group."""
    actors, labels, y, _ = data
    w, b, v, offset = base
    h = np.tanh(reach.inputs("plank") @ w+b)
    d = h[-1]-h[0]
    null = np.eye(len(d))-np.outer(d, d)/(d @ d)
    updated = v.copy()
    for k in range(2):
        lhs = RIDGE*np.eye(len(d))
        rhs = np.zeros(len(d))
        for i, name in enumerate(OBJECTS):
            X, ref = tangent(base, name, k)
            X = X @ null
            frac = (1.-share) if i == TARGET else share/(len(OBJECTS)-1.)
            Y = np.stack([y[(actors == actor)&(labels == i), :, k].mean(0)
                          for actor in np.unique(actors)]).mean(0)
            D = np.diff(X, n=2, axis=0)
            lhs += frac*(X.T @ X/len(X)+smooth*(D.T @ D))
            rhs += frac*(X.T @ (Y-ref))/len(X)
        updated[:, k] += null @ np.linalg.solve(lhs, rhs)
    return w, b, updated, offset


def evaluate(weights, data):
    pred = prior.PROJECT @ phone.controls(weights)
    actor, y = prior.subset(data)
    result = prior.score(pred, (actor, y))
    # A discrete curvature measure on the same 61 samples as the timing MAE.
    # This is a signal property, not perceived realism or physical acceleration.
    result["third_difference_rms"] = float(np.sqrt(np.mean(np.diff(pred[:, :2], n=3, axis=0)**2)))
    err = abs(np.diff(y[:, :, :2]-pred[:, :2], axis=1))*60.
    result["phase_speed_mae"] = float(np.mean([err[actor==a].mean() for a in np.unique(actor)]))
    return result


def screen(reference, trial):
    failed = prior.gate(reference, trial)
    for field in ("phase_speed_mae", "third_difference_rms"):
        if trial[field] > 1.05*reference[field]:
            failed.append(field)
    return failed


def main(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    source_meta = json.loads((reach.ROOT/"assets/reach_data.json").read_bytes())
    seen = set()
    train = load(folder, "train", source_meta, seen)
    validation = load(folder, "validation", source_meta, seen)
    if source.digest(phone.ASSET) != phone.SHA256:
        raise ValueError("Missing or incorrect reference")
    with np.load(phone.ASSET, allow_pickle=False) as data:
        frozen = tuple(data[k] for k in phone.KEYS)
    baseline = reach.load("best")
    checks = {"dataset": source_meta["commit"], "train": train[-1], "validation": validation[-1],
              "history_test_read": False, "reference_sha256": phone.SHA256,
              "reference": evaluate(frozen, validation), "candidates": []}
    for i, (share, smooth) in enumerate(GRID):
        weights = fit(baseline, train, share, smooth)
        result = evaluate(weights, validation)
        failed = screen(checks["reference"], result)
        path = out/f"aux{i}.npz"
        np.savez_compressed(path, **dict(zip(phone.KEYS, weights)))
        entry = dict(share=share, smooth=smooth, file=path.name, sha256=source.digest(path),
                     result=result, failed=failed)
        checks["candidates"].append(entry)
        print(i, round(result["approach_pct"], 6), failed)
    eligible = [x for x in checks["candidates"] if not x["failed"]]
    checks["candidate_for_review"] = min(eligible, key=lambda x: x["result"]["approach_pct"])["file"] if eligible else None
    checks["seconds"] = perf_counter()-start
    source.dump(out/"validation.json", checks)
    print(checks["candidate_for_review"], checks["reference"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.data, args.out)
