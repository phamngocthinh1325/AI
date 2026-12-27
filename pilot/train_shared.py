"""Offline multi-task aperture training with renderer-aware timing.

Run python -B -m pilot.train_shared DATA NEW_RESULTS_DIR [--gl]
Only accepts the existing Grasp-Dataset files verified by train_aperture.
No network or automatic activation. Validation tunes only global parameters.
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Training requires Python assertions.")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / ".deps"))

import numpy as np

from pilot import train_aperture as old
from pilot.train_grip import kernel, measure
import reach_model as reach


# Freeze all criteria before validation/test. Errors are in cm.
POOL = (.5, 3., 18.)
ANCHORED = (.5, .8, 1.)
GATE = {"minimum_reduction": .005, "max_shape_increase": .02,
        "max_actor_increase": .03, "max_raw_increase": .01}
RIDGE = .0003
HUBER = .35


def validate_split(training, validation):
    if set(training[0]) & set(validation[0]):
        raise ValueError("Participant overlap")
    for actor, shape, y, _ in (training, validation):
        if (not len(actor) or y.shape != (len(actor), 61, 6)
                or not np.isfinite(y).all() or len(shape) != len(actor)):
            raise ValueError("Incomplete trajectories")
        for person in np.unique(actor):
            if set(shape[actor == person]) != set(range(len(reach.TYPES))):
                raise ValueError("Incomplete participant")


def features():
    # The tanh basis is gated by the existing one-hot proxy family. The
    # last frame is subtracted before solving and in the exported network.
    k = len(reach.TYPES)
    knots = np.linspace(.05, .95, 9)
    n = len(knots)
    w = np.zeros((3+k, n*k))
    w[0] = 7.
    w[3:] = 36.*np.repeat(np.eye(k), n, axis=1)
    b = np.tile(-7.*knots-36., k)
    hidden = np.tanh(np.stack([reach.inputs(s) for s in reach.TYPES]) @ w+b)
    return w, b, hidden-hidden[:, -1:, :]


def penalty(f, pool):
    # Penalize distances to a *learned common curve* across shape families,
    # instead of fitting each category independently. Pooled differences
    # are evaluated on the time domain, not on ill-conditioned coefficients.
    delta = np.diff(f, 2, axis=1).reshape(-1, f.shape[-1])
    deviation = (f-f.mean(axis=0)).reshape(-1, f.shape[-1])
    return (RIDGE*np.eye(f.shape[-1]) + .8*(delta.T @ delta)
            + pool*RIDGE*(deviation.T @ deviation)/f.shape[1])


def fit(base, data, pool, anchored):
    actor, shape, y, _ = data
    w, b, f = features()
    interpolation = kernel()
    raw = old.raw_pred(base)
    aligned = raw[:, :, 2:]-raw[:, -1:, 2:]
    residual = 5.*(y[:, :, 2:]-(interpolation @ aligned)[shape])
    direct = 5.*(y[:, :, 2:]-raw[shape, :, 2:])
    # Give every actor the same weight in each family, even if some
    # trials were rejected during normalization. Fit Huber loss via IRLS.
    _, inv, counts = np.unique(np.stack([shape,actor],1), axis=0,
                                return_inverse=True, return_counts=True)
    sample = 1./(counts[inv]*len(np.unique(actor))*f.shape[1])
    p = penalty(f, pool)
    target = ((anchored, interpolation @ f, residual), (1.-anchored, f, direct))
    beta = np.zeros((f.shape[2], 6))
    for d in range(4):
        coeff = beta[:, d+2]
        for _ in range(15):
            gram, rhs = p.copy(), np.zeros_like(coeff)
            for balance, a, values in target:
                if balance == 0.:
                    continue
                error = abs((a @ coeff)[shape]-values[:, :, d])
                weight = balance*sample[:, None]*np.minimum(1., HUBER/np.maximum(error, 1.e-12))
                # Aggregate by family and phase before solving.
                wt = np.zeros(a.shape[:2])
                wy = np.zeros_like(wt)
                np.add.at(wt, shape, weight)
                np.add.at(wy, shape, weight*values[:, :, d])
                x = a.reshape(-1, a.shape[-1])
                gram += x.T @ (wt.reshape(-1, 1)*x)
                rhs += x.T @ wy.ravel()
            coeff[:] = np.linalg.solve(gram, rhs)
    beta /= 5.
    # A family-specific bias cancels the hidden response at contact.
    k = len(reach.TYPES)
    gate = np.zeros((w.shape[0], k))
    gate[3:] = np.eye(k)*40.
    offset = -(np.tanh(np.stack([reach.inputs(s)[-1] for s in reach.TYPES]) @ w+b) @ beta)
    a, c, v, z = base
    model = (np.hstack([a,w,gate]), np.r_[c,b,np.full(k,-20.)],
             np.vstack([v,beta,offset/2]), z+offset.sum(axis=0)/2)
    np.testing.assert_allclose(old.raw_pred(model), raw+f @ beta, rtol=0., atol=1.e-11)
    return model


def compare(before, after):
    delta = {}
    for key in ("interpolated_actor_cm", "interpolated_object_cm", "interpolated_finger_cm"):
        delta[key] = {k: after[key][k]-v for k,v in before[key].items()}
    failures = []
    for row in (before, after):
        scalar = [row[key] for key in ("interpolated_cm","raw_mae_cm","anchored_mae_cm")]
        groups = [v for key in delta for v in row[key].values()]
        if not np.isfinite(scalar+groups).all():
            raise ValueError("Non-finite error metric")
    if before["interpolated_cm"]-after["interpolated_cm"] < GATE["minimum_reduction"]:
        failures.append("interpolated_cm")
    if after["anchored_mae_cm"] > before["anchored_mae_cm"]:
        failures.append("anchored_mae_cm")
    if after["raw_mae_cm"]-before["raw_mae_cm"] > GATE["max_raw_increase"]:
        failures.append("raw_mae_cm")
    for field, spec in (("interpolated_actor_cm", "max_actor_increase"),
                        ("interpolated_object_cm", "max_shape_increase")):
        failures.extend(f"{field}/{name}" for name, x in delta[field].items() if x > GATE[spec])
    return dict(failed=failures, delta_cm=delta)


def audit(scores):
    failed = [part for part in ("validation","test") if scores[part]["gate"]["failed"]]
    return dict(status="rejected" if failed else "requires_review", rejected_on=failed,
                deployed=False)


def choose(base, training, validation):
    validate_split(training, validation)
    reference = measure(base, validation, kernel())
    rows = []
    candidates = []
    for strength in POOL:
        for weight in ANCHORED:
            model = fit(base, training, strength, weight)
            score = measure(model, validation, kernel())
            gate = compare(reference, score)
            rows.append(dict(pool=strength, anchored=weight, metrics=score, gate=gate))
            candidates.append(model)
    # Preserve an experimental checkpoint for analysis even on rejection.
    ix = min(range(len(rows)), key=lambda i: (bool(rows[i]["gate"]["failed"]),
                                              rows[i]["metrics"]["interpolated_cm"]))
    return candidates[ix], dict(validation=reference, search=rows, selected=ix,
                                passed=not rows[ix]["gate"]["failed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gl", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    data, source = old.load_data(args.data, reach.ROOT)
    base = reach.load("best")
    candidate, report = choose(base, data["train"], data["validation"])
    path = out/"reach_shared.npz"
    np.savez_compressed(path, **dict(zip(old.FIELDS, candidate)))
    with np.load(path, allow_pickle=False) as saved:
        frozen = tuple(saved[k] for k in old.FIELDS)
    report.update(gate=GATE, ridge=RIDGE, huber=HUBER, split=old.SPLIT,
                  commit=source, python=sys.version, numpy=np.__version__,
                  base_sha256=old.digest(reach.ROOT/"assets"/"reach_best.npz"),
                  sha256=old.digest(path), fit_seconds=round(time.monotonic()-start,3))
    old.dump(out/"selection.json", report)
    print(report["sha256"], "selected", report["selected"], "validation", report["passed"], flush=True)
    scores = {}
    for key, batch in data.items():
        row = dict(samples=batch[-1])
        for name, model in (("best",base),("trial",reach.load("trial")),("shared",frozen)):
            row[name] = measure(model,batch,kernel())
            print(key, name, *(round(row[name][k],6) for k in
                  ("raw_mae_cm", "anchored_mae_cm", "interpolated_cm")), flush=True)
        row["gate"] = compare(row["best"], row["shared"])
        print(row["gate"]["failed"])
        scores[key] = row
    old.dump(out/"metrics.json", scores)
    old.dump(out/"audit.json", audit(scores))
    old.dump(out/"controls.json", old.diff_controls(base, frozen))
    if args.gl:
        checks = old.gl_checks(frozen)
        old.dump(out/"gl_checks.json", checks)
        if not checks["passed"] or checks["skipped"]:
            raise SystemExit("OpenGL failed")
        print("GL passed", checks["n"])


if __name__ == "__main__":
    main()
