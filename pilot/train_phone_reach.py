"""Fine-tune the flat-object reach head on a verified local Grasp-Dataset.

Run from the project root: python -B -m pilot.train_phone_reach GRIP_CSV_DIR NEW_DIR
Requires NumPy/SciPy. No downloads. The output must be reviewed before activation.
A held-out subject in this file is historical across earlier project runs.
"""
import argparse
from pathlib import Path
import time

import numpy as np

import phone_reach as phone
import reach_model as reach
from pilot import train_aperture as source

GRID = [(ridge, huber) for ridge in (.00001, .0003, .01, .1) for huber in (.02, .08, 1.)]
PROJECT = np.stack([phone.basis(t) for t in reach.POINTS])


def subset(split):
    people, labels, y, _ = split
    take = labels == reach.TYPES.index("plank")
    if set(people[take]) != set(people) or not take.any():
        raise ValueError("Missing flat-object subjects.")
    return people[take], y[take]


def score(pred, data):
    actors, y = data
    err = abs(y-pred)
    subjects = np.unique(actors)
    avg = np.stack([err[a == actors].mean(axis=(0, 1)) for a in subjects])
    means = avg.mean(0)
    return dict(palm_pct=float(means[0]*100), wrist_pct=float(means[1]*100),
                approach_pct=float(means[:2].mean()*100),
                aperture_cm=float(means[2:].mean()*5),
                by_actor={str(a): [float(e[:2].mean()*100), float(e[2:].mean()*5)]
                          for a, e in zip(subjects, avg)})


def fit(base, data, ridge, huber):
    """Robust ridge update of V, with the original hidden layer frozen.

    A projection removes the change in raw reach span from every update,
    making endpoint normalization differentiable before monotone clipping.
    The actual exported controls (including monotonicity and clipping) are
    always used at selection and evaluation.
    """
    people, y = data
    actors, ids, count = np.unique(people, return_inverse=True, return_counts=True)
    weight = 1./(count[ids]*len(actors)*len(reach.POINTS))
    w, b, v, offset = base
    features = np.tanh(reach.inputs("plank") @ w+b)
    frozen = features @ v+offset
    vector = features[-1]-features[0]
    null = np.eye(len(vector))-np.outer(vector, vector)/(vector @ vector)
    tuned = v.copy()
    for k in range(6):
        if k < 2:
            span = frozen[-1, k]-frozen[0, k]
            f = ((features-features[0]) @ null)/span
            ref = (frozen[:, k]-frozen[0, k])/span
        else:
            f = features-features[-1]
            ref = frozen[:, k]-frozen[-1, k]
        f[:3], f[-3:] = f[0], f[-1]
        ref[:3], ref[-3:] = ref[0], ref[-1]
        x = PROJECT @ f
        residual = y[:, :, k]-(PROJECT @ ref)
        bending = np.diff(f, n=2, axis=0)
        penalty = ridge*np.eye(x.shape[1])+.25*bending.T @ bending
        delta = np.zeros(x.shape[1])
        for _ in range(15):
            err = abs(residual-x @ delta)
            wt = weight[:, None]*np.minimum(1., huber/np.maximum(1.e-12, err))
            gram = x.T @ (wt.sum(0)[:, None]*x)
            delta = np.linalg.solve(gram+penalty, x.T @ (wt*residual).sum(0))
        tuned[:, k] += null @ delta if k < 2 else delta
    return w, b, tuned, offset


def evaluate(weights, data):
    return score(PROJECT @ phone.controls(weights), data)


def gate(base, trial):
    # Apply identically on validation and historical regression subjects.
    # Limit per-person harm, permit a frozen head, require a strict overall gain.
    checks = [key for key in ("palm_pct", "wrist_pct", "aperture_cm")
              if trial[key] > base[key]+1.e-8]
    if (base["approach_pct"]-trial["approach_pct"] < .01 and
            base["aperture_cm"]-trial["aperture_cm"] < .005):
        checks.append("no_material_gain")
    for actor, errors in trial["by_actor"].items():
        if any(a-b > limit for a, b, limit in zip(errors, base["by_actor"][actor], (.5, .06))):
            checks.append("actor_"+actor)
    return checks


def train(folder, out):
    if not __debug__:
        raise ValueError("Run without -O so that dataset checks are active.")
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    all_data, commit = source.load_data(folder, reach.ROOT)
    training = subset(all_data["train"])
    validation = subset(all_data["validation"])
    base = reach.load("best")
    original = evaluate(base, validation)
    trials = [fit(base, training, *hp) for hp in GRID]
    metrics = [evaluate(model, validation) for model in trials]
    # Select whole groups on validation only. A frozen group is an explicit
    # candidate to avoid weakening a working head.
    head = base[2].copy()
    chosen = {}
    for sl, key, fields in [(slice(0, 2), "approach_pct", ("palm_pct", "wrist_pct")),
                            (slice(2, 6), "aperture_cm", ("aperture_cm",))]:
        eligible = [i for i, m in enumerate(metrics)
                    if all(m[k] <= original[k] for k in fields)]
        idx = min(eligible, key=lambda i: metrics[i][key], default=None)
        if idx is not None and metrics[idx][key] < original[key]:
            head[:, sl] = trials[idx][2][:, sl]
            chosen[key] = GRID[idx]
    candidate = (base[0], base[1], head, base[3])
    validation_score = evaluate(candidate, validation)
    failure = gate(original, validation_score)
    weights = out/"phone_reach.npz"
    np.savez_compressed(weights, **dict(zip(phone.KEYS, candidate)))
    selection = dict(source_commit=commit, split=source.SPLIT, grid=GRID,
                     validation=metrics, chosen=chosen, failed=failure,
                     changed=int(np.count_nonzero(head-base[2])),
                     baseline_sha256=source.digest(reach.ROOT/"assets/reach_best.npz"),
                     sha256=source.digest(weights))
    source.dump(out/"selection.json", selection)
    # Test data never decide coefficients. The test can veto promotion.
    scores = {}
    points = reach.POINTS
    smooth = points**3*(10.-15.*points+6.*points**2)
    for part, entries in all_data.items():
        data = subset(entries)
        simple = np.zeros((61, 6))
        simple[:, :2] = smooth[:, None]
        scores[part] = dict(trials=len(data[0]), baseline=evaluate(base, data),
                            candidate=evaluate(candidate, data), quintic=score(simple, data))
    result = scores["test"]
    veto = gate(result["baseline"], result["candidate"])
    report = dict(selection=selection, scores=scores, test_failed=veto,
                  eligible=not (failure or veto), seconds=time.perf_counter()-started)
    source.dump(out/"metrics.json", report)
    print("Selected", chosen, "validation", failure, "historical test", veto)
    print("SHA256", selection["sha256"])
    for part, score_ in scores.items():
        print(part, score_["trials"])
        for name in ("baseline", "candidate", "quintic"):
            print(name, score_[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.data, args.out)
