"""Train a 30 Hz wrist regressor on verified CMU motion, one actor per split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from pilot.train_body import DIGESTS
TAPS = (-8, -4, -2, 0, 2, 4, 8)


def features(elevation):
    y = np.asarray(elevation, float)
    # Window offsets are in frames on the 30 Hz motion clock.
    ids = np.arange(len(y))[:, None] + TAPS
    return y[ids.clip(0, len(y)-1)]


def predict(x, weights):
    # Limit rotation on the available palm surface. Include this same
    # saturation when comparing candidates on the measured movement.
    return .28*np.tanh(x @ weights/.28)


def clips(folder, actor):
    out = []
    for n, expected in enumerate(DIGESTS[actor], 8):
        path = folder/f"{actor}_{n:02d}.bvh"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(path.name)
        skeleton, motion = raw.decode("ascii").replace("\r", "").split("MOTION")
        joints = re.findall(r"(?:ROOT|JOINT)\s+(\w+)", skeleton)
        table = np.loadtxt(motion.strip().splitlines()[2:])[:, 3:].reshape(-1, len(joints), 3)
        if not np.isfinite(table).all():
            raise ValueError(path.name)
        sides = []
        for side, sign in (("Left", 1.), ("Right", -1.)):
            def bone(name):
                return Rotation.from_euler("ZYX", table[:, joints.index(side+name)], degrees=True)
            arm = bone("Arm") * bone("ForeArm")
            elevation = arm.apply([sign, 0., 0.])[:, 1]
            roll = np.unwrap(np.radians(table[:, joints.index(side+"Hand"), 2]))
            data = gaussian_filter1d(np.column_stack((elevation, roll)), 2.05,
                                     axis=0, mode="nearest")[::4]
            x, y = (data-data.mean(0)).T
            sides.append((features(x), y))
        out.append(sides)
    return out


def fit(groups, ridge, speed):
    mat = np.eye(len(TAPS))*ridge
    rhs = np.zeros(len(TAPS))
    for sides in groups:
        for x, y in sides:
            scale = len(groups)*len(sides)*len(x)
            dx, dy = np.diff(x, axis=0), np.diff(y)
            mat += (x.T @ x + speed*dx.T @ dx)/scale
            rhs += (x.T @ y + speed*dx.T @ dy)/scale
    return np.linalg.solve(mat, rhs)


def score(scene, weights):
    scores = []
    for x, y in scene:
        delta = np.degrees(y-predict(x, weights))
        scores.append([np.mean(abs(delta)), np.mean(abs(np.diff(delta)))])
    return np.mean(scores, axis=0)


def summary(records, refs):
    scores = np.array(records)
    gain = (1.-scores.mean(0)/np.mean(refs,axis=0))*100.
    wins = int(np.sum(scores[:, 0] < np.array(refs)[:, 0]))
    ok = (gain[0] >= 4. and gain[1] >= -1. and wins >= 3
          and np.all(scores[:, 0] < np.array(refs)[:, 0]*1.15))
    return dict(scores=scores.tolist(), neutral=np.array(refs).tolist(),
                gain_pct=gain.tolist(), scenes_better=wins, passed=bool(ok))


def main(folder, out):
    out.mkdir(exist_ok=False)
    groups = clips(folder, 18)
    zeros = np.zeros(len(TAPS))
    refs = [score(g, zeros) for g in groups]
    grid = []
    for ridge in (.001, .005, .02, .05, .125, .3):
        for speed in (0., 3., 20., 80.):
            val = [score(g, fit(groups[:i]+groups[i+1:], ridge, speed))
                   for i, g in enumerate(groups)]
            grid.append(dict(ridge=ridge, speed=speed, **summary(val, refs)))
    eligible = [r for r in grid if r["passed"]]
    choice = max(eligible, key=lambda r: sum(r["gain_pct"]), default=None)
    record = dict(train_actor=18, folds=4, grid=grid, selected=choice)
    if choice:
        w = fit(groups, choice["ridge"], choice["speed"])
        np.savez_compressed(out/"wrist.npz", weights=w)
        record["sha256"] = sha256((out/"wrist.npz").read_bytes()).hexdigest()
    lock = out/"selection.json"
    lock.write_text(json.dumps(record,indent=2),encoding="utf8")
    print("validation", len(eligible), choice, flush=True)
    if not choice:
        return
    digest = sha256(lock.read_bytes()).hexdigest()
    test = clips(folder, 19)
    result = summary([score(g, w) for g in test], [score(g, zeros) for g in test])
    result.update(actor=19, lock=digest, sha256=record["sha256"])
    (out/"historical.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print("historical", result, w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.folder,args.out)
