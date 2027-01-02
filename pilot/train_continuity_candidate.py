"""Offline experiment: noise-dependent motion filtering without mutating the renderer.

python -B -m pilot.train_continuity_candidate PATH_TO_CMU NEW_OUTPUT
python -B -m pilot.train_continuity_candidate PATH_TO_CMU NEW_OUTPUT --check SELECTION_SHA256
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from continuity import CAP, DIGEST, GROUPS, RADIUS, descriptors, weights

SIZE = 3*RADIUS + 1


def features(x, floor):
    """Classify isolated impulses separately from sustained high-frequency noise."""
    # Reflect at endpoints about the last valid position. In contrast to
    # extrapolating the final noisy velocity this cannot accumulate drift.
    pad = np.pad(x, ((RADIUS,RADIUS),(0,0)), mode="reflect", reflect_type="odd")
    pairs = descriptors(pad)[RADIUS:-RADIUS]
    # Invariant under time reversal, translation and constant velocity.
    deviation = pairs[:, 0, :]
    power = np.mean(deviation**2, axis=1)
    nearby = np.pad(power, 3, mode="reflect")
    noise = sum(nearby[3+i:3+i+len(x)] for i in (-3, -2, 2, 3)) / 4.
    impulse = power / (power + 6.*noise + 3.*floor**2)
    spike = deviation*impulse[:, None]
    # A second residual branch can remove the echo an isolated impulse
    # introduces into neighbouring samples of the first branch.
    local = noise+power
    activity = local / (local + floor**2)
    reflected = np.pad(spike, ((RADIUS,RADIUS),(0,0)), mode='reflect', reflect_type='odd')
    stack = np.concatenate((pairs, pairs*activity[:, None, None],
                            descriptors(reflected)[RADIUS:-RADIUS], spike[:, None, :]), axis=1)
    return stack.transpose(0, 2, 1)


def predict(x, group, params):
    x = np.asarray(x, dtype="f8")
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid trajectory")
    params = np.asarray(params, dtype="f8")
    if params.shape != (1+SIZE,) or not np.isfinite(params).all() or params[0] <= 0:
        raise ValueError("Invalid candidate")
    scale = CAP[GROUPS.index(group)]
    if len(x) < 3:
        return x.copy()
    delta = features(x / scale, params[0]) @ params[1:]
    step = abs(np.diff(x, axis=0))
    bound = np.zeros_like(x)
    bound[1:-1] = np.minimum(scale, np.maximum(step[1:], step[:-1]))
    return x + np.clip(delta*scale, -bound, bound)


def equations(x, cases, group, floor):
    scale = CAP[GROUPS.index(group)]
    # Include derivative losses without joining discontinuous samples.
    a = np.stack([features(s/scale, floor)[1:-1] for s in cases])
    b = np.stack([((x-s)[1:-1]/scale) for s in cases])
    rows = []
    for k in (0, 1, 2):
        u = np.diff(a,n=k,axis=1).reshape(-1,SIZE)
        v = np.diff(b,n=k,axis=1).ravel()
        rows.append((u.T@u / len(u), u.T@v / len(u)))
    return rows


def fit(stats, floor, ridge, penalty):
    def moment(index):
        return sum(sum((penalty**k)*item[k][index] for k in range(3)) for item in stats)
    gram = moment(0)
    rhs = moment(1)
    coefs = np.linalg.solve(gram + len(stats)*ridge*np.eye(SIZE), rhs)
    return np.r_[floor, coefs]


def metrics(x, cases, group, params):
    est = np.stack([predict(s, group, params) for s in cases])
    error = est - x[None]
    spread = np.linalg.norm(est[0]-est[0].mean(0))/max(1e-9, np.linalg.norm(x-x.mean(0)))
    return np.array([*(abs(np.diff(error,n=k,axis=1)).mean() for k in range(4)), spread])


def omitted(rows, i):
    return rows[:i]+rows[i+1:]


def run_group(group, seq, actor, frozen=None):
    from pilot import train_continuity as base
    g = GROUPS.index(group)
    cases = [base.samples(x, group, actor*1000+100*g+i) for i,x in enumerate(seq)]
    raw = np.stack([base.score(x,s,group,None) for x,s in zip(seq,cases)])
    if frozen is None:
        # Same production hyperparameters, refit with each test take removed.
        parts = [base.normal_equations(x,s) for x,s in zip(seq,cases)]
        kernels = [base.fit(omitted(parts,i),RADIUS,1e-6) for i in range(len(seq))]
    else:
        kernels = [weights()[g]]*len(seq)
    old = np.stack([base.score(x,s,group,k) for x,s,k in zip(seq,cases,kernels)])

    def assess(models):
        trial = np.stack([metrics(x,s,group,m) for x,s,m in zip(seq,cases,models)])
        result = base.measure(raw,trial)
        ratios = trial.mean(0)[:4] / old.mean(0)[:4]
        result["ratio_to_baseline"] = ratios.tolist()
        result["improves"] = bool(result["passed"] and (ratios < 1.).all())
        return result

    if frozen is None:
        grid = []
        for floor in (.025,.05,.09,.14):
            parts = [equations(x,s,group,floor) for x,s in zip(seq,cases)]
            for penalty in (0.,.2,1.,3.):
                ridge = 1e-6
                models = [fit(omitted(parts,i),floor,ridge,penalty) for i in range(len(seq))]
                result = assess(models)
                grid.append((result, fit(parts,floor,ridge,penalty), (floor,ridge,penalty)))
        def ranking(row):
            candidate = row[0]
            ratios = candidate["ratio_to_baseline"]
            # Balance worst-case derivative error with overall error reduction.
            return not candidate["improves"], max(ratios) + np.mean(ratios)
        result, params, selected = min(grid,key=ranking)
        result.update(selection=selected, candidates=len(grid))
    else:
        params = frozen[g]
        result = assess([params]*len(seq))
    result.update(group=group, baseline=old.mean(0)[:4].tolist())
    return params, result


def digest(data):
    return sha256(data).hexdigest()


def experiment(data, out, lock=None):
    from pilot.train_continuity import clips
    checkpoint = out/"adaptive.npz"
    selection = out/"selection.json"
    report = out/("regression.json" if lock else "selection.json")
    if report.exists():
        raise FileExistsError(report)
    source = digest(Path(__file__).read_text(encoding="utf8").encode("utf8"))
    model = None
    actor = 18
    if lock:
        meta = selection.read_bytes()
        info = json.loads(meta)
        raw = checkpoint.read_bytes()
        if (digest(meta) != lock or info["model"] != digest(raw) or not info["passed"]
                or info["source"] != source or info["baseline"] != DIGEST or info["actor"] != 18):
            raise ValueError("Invalid selection")
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            model = z["adaptive"]
        if model.shape != (len(GROUPS),SIZE+1) or not np.isfinite(model).all():
            raise ValueError("Invalid weights")
        actor = 19
    else:
        out.mkdir(exist_ok=False,parents=True)
    trajectories = clips(data,actor)
    rows = [run_group(g,trajectories[g],actor,model) for g in GROUPS]
    if model is None:
        np.savez_compressed(checkpoint,adaptive=np.stack([m for m,_ in rows]))
    groups = [r for _,r in rows]
    record = dict(actor=actor, source=source, selection=lock, baseline=DIGEST, model=digest(checkpoint.read_bytes()),
                  passed=all(row["improves"] for row in groups),groups=groups,
                  protocol="historical regression" if lock else "leave one take out",
                  frames=[len(x) for x in trajectories["head"]],
                  metrics=["position_mae","velocity_mae","acceleration_mae","jerk_mae"],
                  data="CMU 08–11, 30 Hz, rescaled clean, synthetic jitter, impulses and missing samples")
    with report.open("x",encoding="utf8",newline="\n") as f:
        json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    for r in groups:
        print(r["group"],r["improves"],r.get("selection"),np.round(r["ratio_to_baseline"],4),
              "range",np.round(r["range_on_clean"],5))
    print("report",digest(report.read_bytes()),"model",record["model"])
    if not record["passed"]:
        raise RuntimeError("Candidate failed evaluation. Keep production weights.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--check")
    args = parser.parse_args()
    experiment(args.data,args.output,args.check)