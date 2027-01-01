"""Refit a Piper-only adapter with contact- and postfilter-aware residual targets.

From D:/ATN/AI run python -B -m pilot.train_lip_refined FEATURE_DIR NEW_DIR
then the same command with --historical SHA256_OF_SELECTION to evaluate once.
No TTS, recordings, cloud calls, or edits to runtime weights.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

import cinema
from pilot import train_articulation as prior

NAME = "articulation_refined.npz"


def load(source):
    manifest = json.loads((source/"data.json").read_bytes())
    if manifest["sentences"] != prior.splits() or manifest["styles"] != list(map(list, prior.STYLES)):
        raise ValueError("Unexpected sentence split or voice settings.")
    if len(set(manifest["sha256"].values())) != 3:
        raise ValueError("Expected three distinct splits.")
    for path, digest in ((cinema.WEIGHTS, cinema.BASE_SHA256),
                        (cinema.DIALOGUE, cinema.DIALOGUE_SHA256),
                        (cinema.TRIAL, cinema.TRIAL_SHA256)):
        if prior.digest(path) != digest:
            raise ValueError("Unexpected base, dialogue or adapter weights.")
    with np.load(cinema.TRIAL, allow_pickle=False) as z:
        return manifest, (z["weights"], z["bias"])


def equations(source, manifest, initial):
    """Fit output errors after the exact runtime pipeline.

    One clip at a time, accumulate least squares statistics for predicting
    remaining errors from the same context used by the running adapter.
    The linearization is approximate. Always score the final nonlinear
    response, including dialogue and hard jaw constraints.
    """
    gram = np.zeros((173,173))
    rhs = np.zeros((173,6))
    raw = np.zeros_like(rhs)
    count = 0
    center = cinema.CONTEXT.index(0)*(len(cinema.PHONES)+8)
    for x, y in prior.examples(source, manifest, "train"):
        p = cinema.forward(x, cinema.network())
        z = cinema._temporal_features(x, p)
        h = np.column_stack((z, np.ones(len(x))))
        corrected = p + z @ initial[0] + initial[1]
        codes = x[:, center+8:center+8+len(cinema.PHONES)].argmax(axis=1)
        controls = cinema._controls(x, codes, corrected)
        residual = y-controls
        # At a bilabial the jaw and seal are physically constrained, even
        # if the smoothed authoring target asks for a small opening.
        residual[np.ix_(codes==2, (0,3,4))] = 0.
        gram += h.T @ h
        rhs += h.T @ residual
        raw += h.T @ (y-p)
        count += len(x)
    return count, gram, raw, rhs


def fit(stats, penalty, gains):
    count, gram, raw, rhs = stats
    reg = np.eye(len(gram))*count*penalty
    reg[-1,-1] = 0.
    theta = np.linalg.solve(gram+reg, raw+rhs*gains).astype("f4")
    if not np.isfinite(theta).all():
        raise ValueError("Nonfinite coefficients")
    return theta[:-1], theta[-1]

# Include all preliminary scalar strengths, then a channel-wise schedule
# accounting for different scales of the jaw, visemes and contact floor.
SCALAR = (0., .15, .35, .55, .8, 1., 1.5)
SCHEDULE = np.array([.10, .38, .44, .90, .72, 1.])
GAINS = [np.full(6, s) for s in SCALAR] + [s*SCHEDULE for s in (.5, .75, .9, 1., 1.1, 1.25)]


def validate(base, old, new, selection=False):
    failures = []
    # Bound overshoot before smoothing on each channel, leaving a safety
    # margin on validation. The original model is the production baseline.
    raw = np.array(new["raw_channels"])
    limit = np.array(base["raw_channels"])*(.94 if selection else 1.)
    if np.any(raw > limit):
        failures.append("raw_channel_regression")
    if new["bilabial_ticks"] <= 0 or new["sealed_jaw_max"] != 0.:
        failures.append("contact")
    for name, reference in (("base", base), ("trial", old)):
        if not np.all(np.array(new["final_channels"]) < reference["final_channels"]):
            failures.append(name+"_channel_regression")
        if new["delta_mae"] > reference["delta_mae"]:
            failures.append(name+"_delta")
        if new["final_mae"] > .97*reference["final_mae"]:
            failures.append(name+"_small_gain")
    return failures


def train(source, out):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    manifest, initial = load(source)
    stats = equations(source, manifest, initial)
    base = prior.metrics(source, manifest, "validation")
    old = prior.metrics(source, manifest, "validation", initial)
    records = []
    for penalty in (1e-6, 1e-7):
        for gains in GAINS:
            trial = fit(stats, penalty, gains)
            score = prior.metrics(source, manifest, "validation", trial)
            failed = validate(base, old, score, selection=True)
            records.append(dict(ridge=penalty, gains=gains.tolist(), metrics=score, failed=failed))
    eligible = [i for i, r in enumerate(records) if not r["failed"]]
    winner = min(eligible, key=lambda i: records[i]["metrics"]["final_mae"], default=None)
    results = dict(source_sha256=prior.digest(source/"data.json"), channels=prior.CHANNELS,
                   initial_sha256=cinema.TRIAL_SHA256, train_ticks=stats[0],
                   base=base, trial=old, candidates=records, chosen=winner,
                   seconds=perf_counter()-start, test_read=False)
    if winner is not None:
        best = records[winner]
        w,b = fit(stats, best["ridge"], np.array(best["gains"]))
        with (out/NAME).open("xb") as f:
            np.savez_compressed(f, version=1, weights=w, bias=b)
        results["sha256"] = prior.digest(out/NAME)
        results["changed"] = int((w != initial[0]).sum()+(b != initial[1]).sum())
        print("chosen",winner,best)
        print(NAME, results["sha256"])
    else:
        print("No candidate passed")
    print(len(eligible),"eligible of",len(records),"in",round(results["seconds"],2),"s")
    prior.save_json(out/"selection.json", results)
    print("selection SHA256", prior.digest(out/"selection.json"))


def historical(source, out, lock):
    if (out/"historical.json").exists():
        raise FileExistsError("This candidate has already been evaluated.")
    if prior.digest(out/"selection.json") != lock:
        raise ValueError("Selection changed after validation.")
    selected = json.loads((out/"selection.json").read_bytes())
    winner = selected["chosen"]
    if winner is None or selected["candidates"][winner]["failed"]:
        raise ValueError("Candidate rejected in validation.")
    if (prior.digest(source/"data.json") != selected["source_sha256"] or
            prior.digest(out/NAME) != selected["sha256"]):
        raise ValueError("Mismatched data manifest or adapter.")
    manifest, initial = load(source)
    with np.load(out/NAME, allow_pickle=False) as data:
        refined = (data["weights"],data["bias"])
    base, old, new = [prior.metrics(source, manifest, "test", weights)
                      for weights in (None, initial, refined)]
    failed = validate(base, old, new)
    report = dict(selection_sha256=lock, sha256=selected["sha256"], base=base, trial=old,
                  refined=new, failed=failed, passed=not failed)
    prior.save_json(out/"historical.json", report)
    print(json.dumps(report,indent=2))
    if failed:
        raise SystemExit("Historical gate failed. Do not activate this adapter.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--historical", metavar="LOCK_SHA256")
    args = parser.parse_args()
    if args.historical:
        historical(args.source, args.out, args.historical)
    else:
        train(args.source, args.out)
