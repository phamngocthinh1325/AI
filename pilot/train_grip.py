"""Train a shape-specific grip correction on raw, anchored and interpolated poses.

python -B -m pilot.train_grip DATA NEW_DIRECTORY [--gl]
No network, no automatic replacement. Requires the files in assets/reach_data.json.
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Training requires Python assertions enabled.")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / ".deps"))

import numpy as np

import reach_model as reach
from pilot import train_aperture as old


GAINS = (0., .25, .5, .75, 1.)
# Keep the previous Huber threshold and ridge. Do not search the test set.
HUBER_CM = .35
RIDGE = .0003


def kernel():
    """Same degree and coefficients as pickup._planned_pose on the phase grid."""
    from pickup import _BINOM, _ORDER
    t = reach.POINTS[:, None]
    return _BINOM * t**_ORDER * (1.-t)**_ORDER[::-1]


def views(raw, interpolation):
    anchored = old.render_pred(raw)[:, :, 2:]
    return np.stack([raw[:, :, 2:], anchored, interpolation @ anchored], axis=1)


def errors(raw, split, interpolation):
    actors, labels, y, _ = split
    observed = views(raw, interpolation)[labels]
    # Coordinates are signed aperture changes relative to final contact.
    delta = abs(observed-y[:, None, :, 2:])*5.
    return np.asarray([[delta[(actors == a) & (labels == j)].mean(axis=(0, 2))
                        for a in np.unique(actors)] for j in range(len(reach.TYPES))])


def choose(baseline, fitted, validation, interpolation):
    """One gain per shape, shared across fingers, chosen on validation only."""
    # Columns: shape, participant, output mode, finger. Reject regressions for
    # either person on the trajectory actually used by the enhanced renderer.
    grid = np.stack([errors(baseline+g*(fitted-baseline), validation, interpolation)
                     for g in GAINS])
    if not np.isfinite(grid).all():
        raise ValueError("Incomplete validation groups")
    diff = grid-grid[0]
    by_view = diff.mean(axis=(2, 4))
    planned = diff[:, :, :, 2, :].mean(axis=-1)
    eligible = (by_view <= 1e-9).all(axis=-1) & (planned <= 1e-9).all(axis=-1)
    scores = by_view @ np.array([.2,.3,.5])
    # Ignore sub-0.005 cm improvements instead of deploying noise.
    eligible[1:] &= scores[1:] < -.005
    index = np.argmin(np.where(eligible, scores, np.inf), axis=0)
    chosen = np.array(GAINS)[index]
    return chosen, dict(gain_grid=GAINS, scores_cm=scores.tolist(),
                        eligible=eligible.tolist(), planned_delta_by_actor_cm=planned.tolist())


def measure(model, split, interpolation):
    pred = old.raw_pred(model)
    report = old.evaluate(pred, split)
    planned = errors(pred, split, interpolation)[:, :, 2, :]
    report["interpolated_cm"] = float(planned.mean())
    report["interpolated_object_cm"] = dict(zip(reach.TYPES, planned.mean((1, 2)).tolist()))
    report["interpolated_finger_cm"] = dict(zip(old.NAMES, planned.mean((0, 1)).tolist()))
    report["interpolated_actor_cm"] = dict(zip(map(str, np.unique(split[0])),
                                                planned.mean((0, 2)).tolist()))
    return report


def subject_medians(split):
    """One robust target per subject and shape, never pooled across people."""
    actors, labels, y, _ = split
    rows = []
    for actor in np.unique(actors):
        for j in range(len(reach.TYPES)):
            trials = y[(actors == actor) & (labels == j)]
            if not len(trials):
                raise ValueError("Incomplete training groups")
            rows.append((actor, j, np.median(trials, axis=0)))
    return (*map(np.stack, zip(*rows)), {})


def train(baseline, train_set, valid_set):
    if set(train_set[0]) & set(valid_set[0]):
        raise ValueError("Participant overlap")
    interpolation = kernel()
    base = old.raw_pred(baseline)
    sources = {"pooled": train_set, "median": subject_medians(train_set)}
    chosen = np.array(["best"]*len(reach.TYPES), dtype="U6")
    best_scores = np.zeros(len(chosen))
    strengths = np.zeros(len(chosen))
    expected = base.copy()
    search = {}
    for mode, samples in sources.items():
        pred = old.raw_pred(old.fit(baseline, samples, HUBER_CM, RIDGE))
        gains, report = choose(base, pred, valid_set, interpolation)
        search[mode] = report
        score = np.array([report["scores_cm"][GAINS.index(g)][j] for j, g in enumerate(gains)])
        better = score < best_scores
        chosen[better] = mode
        strengths[better] = gains[better]
        best_scores[better] = score[better]
        expected[better] = base[better]+gains[better, None, None]*(pred[better]-base[better])

    # Each family's activations are independent. Refit just once with the
    # selected levels and re-anchor every channel, including bypassed ones.
    parts = []
    for j, mode in enumerate(chosen):
        a, k, y, _ = sources.get(mode, train_set)
        mask = k == j
        parts.append((a[mask], k[mask], y[mask]))
    merged = (*map(np.concatenate, zip(*parts)), {})
    fitted = old.fit(baseline, merged, HUBER_CM, RIDGE, gains=strengths)
    np.testing.assert_allclose(old.raw_pred(fitted), expected, rtol=0, atol=1e-11)
    return fitted, dict(gains=dict(zip(reach.TYPES, strengths.tolist())),
                        estimator=dict(zip(reach.TYPES, chosen.tolist())), grid=search)


def audit(scores):
    """Report regressions only. Never select, refit or deploy based on this audit."""
    issues = []
    for phase in ("validation", "test"):
        baseline, new = (scores[phase][key] for key in ("best","guarded"))
        for metric in ("raw_mae_cm", "anchored_mae_cm", "interpolated_cm"):
            if new[metric] > baseline[metric]+1e-9:
                issues.append(f"{phase}/{metric}")
        for shape, error in new["interpolated_object_cm"].items():
            if error > baseline["interpolated_object_cm"][shape]+1e-9:
                issues.append(f"{phase}/interpolated/{shape}")
    return {"regressions": issues, "deployed": False,
            "status": "regression" if issues else "requires_review"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gl", action="store_true")
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    data, source = old.load_data(args.data, Path(__file__).resolve().parents[1])
    baseline = reach.load("best")
    model, selected = train(baseline, data["train"], data["validation"])
    path = dest / "reach_guarded.npz"
    np.savez_compressed(path, **dict(zip(old.FIELDS, model)))
    with np.load(path, allow_pickle=False) as saved:
        frozen = tuple(saved[k] for k in old.FIELDS)
    selected.update(data_commit=source, split=old.SPLIT, weights_sha256=old.digest(path),
                    baseline_sha256=old.digest(reach.ROOT/"assets"/"reach_best.npz"),
                    huber_cm=HUBER_CM, ridge=RIDGE, python=sys.version, numpy=np.__version__,
                    load_and_fit_seconds=round(time.monotonic()-start,3))
    old.dump(dest/"selection.json", selected)
    print(selected["gains"], selected["weights_sha256"], flush=True)
    # No test-dependent changes to the checkpoint or choice of gain.
    scores = {}
    for key, split in data.items():
        scores[key] = {"samples": split[-1]}
        for name, weights in (("best", baseline), ("trial", reach.load("trial")), ("guarded", frozen)):
            row = measure(weights, split, kernel())
            scores[key][name] = row
            print(key, name, *(round(row[k], 6) for k in
                  ("raw_mae_cm", "anchored_mae_cm", "interpolated_cm")), flush=True)
    old.dump(dest/"metrics.json", scores)
    old.dump(dest/"controls.json", old.diff_controls(baseline, frozen))
    old.dump(dest/"audit.json", audit(scores))
    if args.gl:
        checks = old.gl_checks(frozen)
        old.dump(dest/"gl_checks.json", checks)
        if not checks["passed"] or checks["skipped"]:
            raise SystemExit("OpenGL checks incomplete")
        print("Passed", checks["n"], checks["gl"])


if __name__ == "__main__":
    main()
