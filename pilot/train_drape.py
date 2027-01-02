"""Train a 30 Hz upper-arm predictor offline with the verified CMU clips.

python -B -m pilot.train_drape PATH_TO_BVH NEW_DIRECTORY
Weights are never installed by this command. Review drape.json before promotion.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / ".deps"))

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from coupling import features
from drape import retarget
from pilot.train_body import dataset
from train_coupling import SOURCE


def elevation(path):
    # The clavicles in these clips are static. Measure the elevation of each
    # humerus in its parent frame. Hand-height inputs are two-link endpoints
    # (train_coupling.motion), not these local angles. This is an inverse
    # kinematics estimate: the endpoints and targets share limb geometry.
    skeleton, values = path.read_text(encoding="ascii").split("MOTION")
    joints = re.findall(r"(?:ROOT|JOINT)\s+(\w+)", skeleton)
    angles = np.loadtxt(values.strip().splitlines()[2:])[:, 3:].reshape(-1, len(joints), 3)
    labels = []
    for side, sign in (("Left", 1.), ("Right", -1.)):
        r = Rotation.from_euler("ZYX", angles[:, joints.index(side+"Arm")], degrees=True)
        up = r.apply((sign, 0., 0.))[:, 1]
        theta = np.arcsin(np.clip(up, -1., 1.))
        labels.append(theta - theta.mean())
    return gaussian_filter1d(np.column_stack(labels), 2.05, axis=0, mode="nearest")[::4]


def clips(folder, actor):
    result = []
    for trial, (x, _) in enumerate(dataset(folder, actor), 8):
        y = elevation(folder / f"{actor}_{trial:02d}.bvh")
        if y.shape != (len(x), 2) or not np.isfinite(y).all() or np.min(y.std(axis=0)) < 1e-4:
            raise ValueError("Dữ liệu cánh tay không hợp lệ.")
        result.append((x, y))
    return result


def fit(training, params):
    ridge, other, speed = params
    design, labels = [], []
    # Hold out whole performances before any mirroring, smoothing or scaling.
    # Never concatenate clips before computing temporal taps or velocities.
    for x, y in training:
        design.extend((features(x), features(x[:, [0, 1, 2, 4, 3]] * [1, -1, -1, 1, 1])))
        labels.extend((y, y[:, ::-1]))
    scale = np.maximum(np.vstack(design).std(0), .03)
    n = sum(map(len, design))
    if speed:
        design += [np.diff(x, axis=0)*speed for x in design]
        labels += [np.diff(y, axis=0)*speed for y in labels]
    z = np.vstack(design) / scale
    gram, rhs = z.T @ z, z.T @ np.vstack(labels)
    result = []
    for side in range(2):
        # Prefer the arm on the working side when cues disagree.
        penalty = np.where(np.arange(len(scale)) % 5 == side+3, 1., other)
        beta = np.linalg.solve(gram + n*ridge*np.diag(penalty), rhs[:, side])
        result.append(beta / scale)
    return np.column_stack(result).astype("f4")


def evaluate(clip, matrix):
    x, y = clip
    pred = features(x) @ matrix
    records = []
    for p in (np.zeros_like(y), x[:, 3:], pred):
        error = np.degrees(p-y)
        sleeve = np.degrees(retarget(p) - retarget(y))
        records.append([np.mean(np.abs(error)), np.mean(np.abs(np.diff(error, axis=0))),
                        np.mean(np.abs(sleeve)), np.mean(np.abs(np.diff(sleeve, axis=0)))])
    return np.array(records)


def validate(data, params):
    return np.mean([evaluate(clip, fit(data[:i]+data[i+1:], params))
                    for i, clip in enumerate(data)], axis=0)


def select(data):
    best = None
    for params in product((.003, .015, .06, .2), (1., 8., 64., 256.), (0., 2., 6., 12.)):
        scores = validate(data, params)
        loss = float(np.average(scores[2]/scores[0], weights=(4, 1, 4, 1)))
        if best is None or loss < best[0]:
            best = loss, params, scores
    return best[1:]


def train(folder, dest):
    dest.mkdir(parents=True, exist_ok=False)
    training = clips(folder, 18)
    params, cv = select(training)
    matrix = fit(training, params)
    path = dest / "drape.npz"
    np.savez_compressed(path, matrix=matrix)
    digest = sha256(path.read_bytes()).hexdigest()
    # Model and hyperparameters are fixed before actor 19 is opened. Actor 19
    # has been used for other project evaluations. It is not a new dataset.
    held = clips(folder, 19)
    with np.load(path, allow_pickle=False) as checkpoint:
        tested = np.array([evaluate(clip, checkpoint["matrix"]) for clip in held])
    regression = tested.mean(axis=0)
    passed = all(np.all(scores[2] < scores[0]) for scores in (cv, regression))
    beats_direct = all(np.all(scores[2] < scores[1]) for scores in (cv, regression))
    report = dict(source=SOURCE, model_sha256=digest, ridge_other_speed=params,
                  train_actor=18, regression_actor=19, hz=30,
                  train_frames=[len(x) for x, _ in training],
                  regression_frames=[len(x) for x, _ in held],
                  rows=["neutral", "direct_endpoint", "ridge"],
                  columns=["arm_mae_deg", "arm_delta_mae_deg", "sleeve_mae_deg", "sleeve_delta_mae_deg"],
                  leave_one_clip_out_mean=cv.tolist(), regression_mean=regression.tolist(),
                  regression_by_clip=tested.tolist(), improves_neutral=passed,
                  improves_direct=beats_direct, recommended="ridge" if passed and beats_direct else "direct")
    (dest/"drape.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(digest, params, report["recommended"], cv, regression, sep="\n")
    if not passed:
        raise RuntimeError("Không đạt kiểm tra, không cài mô hình này.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bvh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.bvh, args.output)