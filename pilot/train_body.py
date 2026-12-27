"""Train the optional 30 Hz torso and neck model on eight local CMU BVHs.

python -B -m pilot.train_body PATH_TO_BVH NEW_OUTPUT_DIR
Requires NumPy and SciPy. No downloads or automatic activation.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]/".deps"))

import numpy as np
import scipy

from coupling import features, MODEL
from train_coupling import motion, SOURCE

# Actor 18 only for fitting and validation. Actor 19 was previously used
# to report the shipped model and is only a historical regression check.
DIGESTS = {
    18: ("b57e6ba15cf2bde4e6e4233da53425dde6d91952fb2bff17a89c5fce18a1a0ce",
         "4f275ce0ee30fbe91bfcc74dbdd98fd8260763f21baa9df279ade2a2710b670b",
         "5dd2d8c4985e0b56c352f1276a428bf10f81f698baa791840ef10528b7d093a8",
         "c706e5a572092c1b78e1939abf6e7a47e0ad6647c662d33a83040445d9dc1d08"),
    19: ("ec71249b3b3315325a57268e3d26b8b06fc895007573d60b78a9805e3295b845",
         "6587116fc5acb95d8e8a7f181acf74ea425b5198063719a73fc230a0c279e146",
         "12634f85d73a5790752a94f3d8112d14971dae88405fce792436696aff7dd63c",
         "6298fcd4127e8e337678ea674410d49a4f075093a3579fd5d172e45489814b91"),
}
BASE = (.085, 1., 1., 0.)
LIMITS = np.array([.074,.092,.072,.122,.139,.13])
METRICS = ("angle_deg", "delta_deg", "delta2_deg", "raw_angle_deg", "motion_deg")
GRID = tuple(product((.005,.015,.045,.085,.2), (1.,8.,32.), (1.,10.,50.,200.), (0.,1.,3.,6.,10.,15.)))


def dataset(folder, actor):
    clips = []
    for trial, digest in enumerate(DIGESTS[actor], 8):
        path = folder / f"{actor}_{trial:02d}.bvh"
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Sai dữ liệu chuyển động {path.name}")
        x, y, n = motion(path)
        if (len(x) != (n+3)//4 or len(x) < 30 or not np.isfinite(x).all()
                or not np.isfinite(y).all()):
            raise ValueError(f"Thiếu mẫu hợp lệ trong {path.name}")
        clips.append((x, y))
    return clips


def fit(clips, params):
    """Mirror within training only. Never measure velocity across a cut."""
    ridge, off_axis, arms, velocity = params
    xs, ys = [], []
    for x, y in clips:
        xs.extend((features(x), features(x[:, [0,1,2,4,3]] * [1,-1,-1,1,1])))
        ys.extend((y, y * [1,-1,-1,1,-1,-1]))
    scale = np.maximum(np.vstack(xs).std(0), .03)
    n = sum(map(len, xs))
    if velocity:
        xs += [velocity*np.diff(x, axis=0) for x in xs]
        ys += [velocity*np.diff(y, axis=0) for y in ys]
    z = np.vstack(xs)/scale
    gram, rhs = z.T @ z, z.T @ np.vstack(ys)
    source = np.arange(z.shape[1]) % 5
    columns = []
    for target in range(6):
        penalty = np.where(source == target % 3, 1., np.where(source >= 3, arms, off_axis))
        beta = np.linalg.solve(gram + n*ridge*np.diag(penalty), rhs[:, target])
        columns.append(beta/scale)
    return np.stack(columns, axis=1).astype("f4")


def evaluate(matrix, clip):
    x, y = clip
    raw = features(x) @ matrix
    limited = LIMITS * np.tanh(raw/LIMITS)
    error = limited-y
    values = (error, np.diff(error, axis=0), np.diff(error, 2, axis=0), raw-y, limited)
    return np.array([np.abs(np.degrees(v)).reshape(-1, 2, 3).mean((0, 2)) for v in values])


def cross_validate(clips, params):
    # Refit the original recipe as well, so the comparison cannot benefit
    # from exposure to the held-out performance or its mirrored version.
    return np.mean([evaluate(fit(clips[:i]+clips[i+1:], params), clip)
                    for i, clip in enumerate(clips)], axis=0)


def score(ratio):
    return float(np.average(ratio[:4].mean(1), weights=(5,2,1,2)))


def select(clips):
    ref = cross_validate(clips, BASE)
    records = []
    for config in GRID:
        error = cross_validate(clips, config)
        relative = error/ref
        eligible = bool((relative[:4] <= 1.).all() and (abs(relative[4]-1.) <= .10).all())
        records.append(dict(params=config, score=score(relative), eligible=eligible))
    best = min((r for r in records if r["eligible"]), key=lambda r:r["score"])
    chosen = best["params"]
    return chosen, dict(grid=records, baseline=ref.tolist(),
                        candidate=cross_validate(clips, chosen).tolist())


def save(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("bvh", type=Path)
    args.add_argument("output", type=Path)
    opts = args.parse_args()
    dest = opts.output
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    train = dataset(opts.bvh, 18)
    with np.load(MODEL, allow_pickle=False) as archive:
        base = archive["matrix"]
    np.testing.assert_allclose(fit(train, BASE), base, rtol=0., atol=1e-6)
    params, report = select(train)
    matrix = fit(train, params)
    chk = dest / "coupling_trial.npz"
    np.savez_compressed(chk, matrix=matrix)
    report.update(params=params, train_actor=18, held_out_actor=19, source=SOURCE,
                  source_sha256=DIGESTS, train_sizes=list(map(lambda p:len(p[0]), train)),
                  metrics=METRICS, base_sha256=sha256(MODEL.read_bytes()).hexdigest(),
                  candidate_sha256=sha256(chk.read_bytes()).hexdigest(),
                  numpy=np.__version__, scipy=scipy.__version__, python=sys.version,
                  training_seconds=round(time.monotonic()-start, 3))
    save(dest/"selection.json", report)
    print("Locked", params, report["candidate_sha256"], report["training_seconds"], flush=True)
    print("CV", report["baseline"], report["candidate"], flush=True)

    with np.load(chk, allow_pickle=False) as archive:
        frozen = archive["matrix"]
    test = dataset(opts.bvh, 19)
    before, after = [np.stack([evaluate(w, c) for c in test]) for w in (base, frozen)]
    rel = after.mean(0)/before.mean(0)
    # A regression here vetoes deployment. It never changes the candidate.
    guard = bool(score(rel) < 1. and (rel[:4] <= 1.05).all()
                 and (abs(rel[4]-1.) <= .15).all())
    result = dict(test_actor=19, test_sizes=[len(x) for x,_ in test], metrics=METRICS,
                  baseline=before.tolist(), candidate=after.tolist(), score=score(rel),
                  ratios=rel.tolist(), passed=guard)
    save(dest/"evaluation.json", result)
    print("Actor 19", before.mean(0), after.mean(0), rel, score(rel), guard)
    if not guard:
        raise SystemExit("Trial does not meet the release guard.")


if __name__ == "__main__":
    main()
