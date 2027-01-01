"""Velocity-aware head-to-neck/torso refit with a fixed response to resting poses.

python -B -m pilot.train_body_balanced CMU_BVH_DATA NEW_OUTPUT_DIR
python -B -m pilot.train_body_balanced CMU_BVH_DATA EXISTING_OUTPUT --historical SELECTION_SHA256
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from pilot import train_body as cmu
from coupling import features, OFFSETS

NAME = "coupling_balanced.npz"
GRID = tuple(product((.01, .04, .15, .5, 2.), (1., 8., 32.), (1., 20., 100.),
                     (2., 5., 10., 20.), (0., 4.)))
# Changes are orthogonal to constant 5-channel input sequences.
CONSTANT = np.tile(np.eye(5), (len(OFFSETS), 1))
FREE = np.linalg.qr(CONSTANT, mode="complete")[0][:, 5:]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def moments(clips):
    """One block per take. Augment only the training folds."""
    xx, yy = [], []
    for x, y in clips:
        xx.extend((features(x), features(x[:, [0, 1, 2, 4, 3]] * [1,-1,-1,1,1])))
        yy.extend((y, y * [1,-1,-1,1,-1,-1]))
    ref = cmu.fit(clips, cmu.BASE)
    scale = np.maximum(np.vstack(xx).std(0), .03)
    # Keep a single normalization for each input channel at all lags,
    # so the constraint still holds when we return to native units.
    scale = np.tile(scale.reshape(-1, 5).mean(0), len(OFFSETS))
    grams = []
    for order in range(3):
        z = np.vstack([np.diff(x, order, axis=0) for x in xx])
        residual = np.vstack([np.diff(y, order, axis=0) for y in yy])-z @ ref
        a = (z/scale) @ FREE
        grams.append((a.T @ a/len(a), a.T @ residual/len(a)))
    return ref, scale, grams


def fit(data, params):
    ridge, cross, arm, speed, accel = params
    ref, scale, grams = data
    weights = (1., speed**2, accel**2)
    gram, rhs = [sum(w*g[k] for w,g in zip(weights, grams)) for k in (0,1)]
    source = np.arange(len(ref)) % 5
    update = np.zeros_like(ref, dtype=float)
    for axis in range(3):
        cols = [axis, axis+3]
        reg = np.where(source == axis, 1., np.where(source >= 3, arm, cross))
        lhs = gram+ridge*(FREE.T*reg) @ FREE
        update[:, cols] = (FREE @ np.linalg.solve(lhs, rhs[:, cols]))/scale[:, None]
    result = (ref+update).astype("f4")
    if not np.isfinite(result).all() or np.max(abs(CONSTANT.T @ (result-ref))) > 1.e-6:
        raise ValueError("Unstable response to static input")
    return result


def aggregate(values, clips):
    n = np.array([len(x) for x,y in clips])
    frame = np.stack([np.average(v, axis=0, weights=n-order)
                      for v,order in zip(values.transpose(1,0,2), (0,1,2,0,0))])
    return np.stack((values.mean(0), frame))


def score(ratios):
    # Both per-clip and length-weighted timing and pose errors.
    loss = np.average(ratios[:, :4, :].mean((0, 2)), weights=(40, 25, 15, 10))
    return float(.90*loss+.10+.10*np.abs(ratios[:,4,:]-1.).mean())


def evaluate(models, clips):
    values = np.stack([cmu.evaluate(w, c) for w,c in zip(models, clips)])
    return values, aggregate(values, clips)


def cv(clips):
    folds = [moments(clips[:k]+clips[k+1:]) for k in range(len(clips))]
    baseline, ref = evaluate([m[0] for m in folds], clips)
    records = []
    for cfg in GRID:
        candidate, err = evaluate([fit(m, cfg) for m in folds], clips)
        ratios = err/ref
        worst = np.max(candidate[:, :4]/baseline[:, :4])
        ok = (np.max(ratios[:, :4]) <= 1.002 and np.max(ratios[:, 1:3]) < 1.
              and np.max(abs(ratios[:, 4]-1.)) <= .025 and worst < 1.04)
        records.append(dict(params=cfg, score=score(ratios), eligible=bool(ok),
                            worst=float(worst), ratios=ratios.tolist()))
    return records, ref


def guard(baseline, candidate, ratios):
    failed = []
    if np.max(ratios[:, (0, 3)]) > 1.005:
        failed.append("angle_mae")
    if np.max(ratios[:, 1:3]) > .995:
        failed.append("insufficient_delta_gain")
    if np.max(abs(ratios[:, 4]-1.)) > .04:
        failed.append("amplitude_shift")
    if np.max(candidate[:, :4]/baseline[:, :4]) > 1.04:
        failed.append("individual_clip_regression")
    if score(ratios) >= 1.:
        failed.append("overall_regression")
    return failed


def train(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    clips = cmu.dataset(folder, 18)
    data = moments(clips)
    with np.load(cmu.MODEL, allow_pickle=False) as archive:
        np.testing.assert_allclose(data[0], archive["matrix"], atol=1.e-6, rtol=0.)
    grid, ref = cv(clips)
    selected = min((r for r in grid if r["eligible"]), key=lambda r:r["score"], default=None)
    if selected is None:
        raise ValueError("No eligible candidate. Preserve the base model.")
    w = fit(data, selected["params"])
    np.savez_compressed(out/NAME, matrix=w)
    lock = dict(train_actor=18, source_sha256=cmu.DIGESTS[18], metrics=cmu.METRICS,
                aggregation=["clip", "frame"], validation_reference=ref.tolist(),
                cv=grid, selected=selected, candidate_sha256=digest(out/NAME),
                training_seconds=round(perf_counter()-start, 3), historical_read=False,
                code=digest(Path(__file__)), reference=digest(cmu.MODEL))
    cmu.save(out/"selection.json", lock)
    print(selected, "seconds", lock["training_seconds"])
    print("model", lock["candidate_sha256"])
    print("selection", digest(out/"selection.json"))


def historical(folder, out, lock):
    if (out/"historical.json").exists():
        raise FileExistsError(out/"historical.json")
    if digest(out/"selection.json") != lock:
        raise ValueError("Selection digest mismatch")
    info = json.loads((out/"selection.json").read_bytes())
    if (not info["selected"]["eligible"] or info["reference"] != digest(cmu.MODEL)
            or info["candidate_sha256"] != digest(out/NAME)
            or info["code"] != digest(Path(__file__))):
        raise ValueError("Code, selection or model changed")
    with np.load(cmu.MODEL, allow_pickle=False) as archive:
        base = archive["matrix"]
    with np.load(out/NAME, allow_pickle=False) as archive:
        candidate = archive["matrix"]
    np.testing.assert_allclose(CONSTANT.T@candidate, CONSTANT.T@base, atol=1.e-6, rtol=0.)
    clips = cmu.dataset(folder, 19)
    baseline, ref = evaluate([base]*len(clips), clips)
    proposed, err = evaluate([candidate]*len(clips), clips)
    ratios = err/ref
    failed = guard(baseline, proposed, ratios)
    result = dict(actor=19, source_sha256=cmu.DIGESTS[19], selection_sha256=lock,
                  candidate_sha256=info["candidate_sha256"], metrics=cmu.METRICS,
                  lengths=[len(x) for x,y in clips], baseline=baseline.tolist(),
                  candidate=proposed.tolist(), clip_and_frame_ref=ref.tolist(),
                  clip_and_frame_proposed=err.tolist(), ratios=ratios.tolist(),
                  worst=float(np.max(proposed[:, :4]/baseline[:, :4])),
                  score=score(ratios), failed=failed, passed=not failed)
    cmu.save(out/"historical.json", result)
    print("reference", ref, "balanced", err, "ratios", ratios)
    print("worst", result["worst"], "score", result["score"], "failed", failed)
    if failed:
        raise SystemExit("Historical veto. Preserve the base model.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--historical", metavar="LOCK_SHA256")
    args = parser.parse_args()
    if args.historical:
        historical(args.folder, args.out, args.historical)
    else:
        train(args.folder, args.out)
