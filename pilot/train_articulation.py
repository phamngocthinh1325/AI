"""Offline Vietnamese articulation correction. Inputs from Piper only.

python -B -m pilot.train_articulation NEW_DIR
An optional --source DIR reuses this script's own dataset, not foreign recordings.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
import numpy as np

import cinema
from train_lips import sentences, targets


VALID = """Bạn nhìn vào nét viền sát cổ tay áo nhé.
Mình đặt hai phiên bản bên cạnh nhau cho dễ so.
Phần miệng bình rộng đến đâu nhỉ?
Vừa nhìn qua, mình đã để ý đường may màu tím.
Để mình xoay phần mặt đồng hồ về phía bạn.
Một bên màu be, còn bên kia là màu rêu.
Bạn thường mang theo những món gì trong túi?
Nếu đứng ở góc này thì phần gót trông thế nào?
Bây giờ mình nhấc hộp lên thật chậm.
Bạn có thấy vân nổi trên bề mặt không?
Chi tiết nào khiến bạn chú ý đầu tiên?
Mình chuyển sang góc thấp để nhìn mũi giày.""".splitlines()

TEST = """Nhìn phía mép bên phải, có một đường chỉ nhỏ.
Muốn xem rõ phần quai, mình đưa túi gần lại nhé.
Bạn chọn gọng màu nâu hay màu đen mờ?
Tông hồng này lên hình có sáng quá không?
Mình cầm chiếc bình ở đoạn giữa thân.
Phần viền quanh nắp có cùng màu với đáy không nhỉ?
Thế còn khi kết hợp áo trắng với quần màu đậm?
Mình thử nghiêng nhẹ màn hình về bên trái.
Mọi người có nhìn rõ chữ ở mặt trước không?
Nếu là bạn, bạn muốn xem kỹ góc nào hơn?
Mình đặt đôi dép cạnh cửa sổ cho dễ nhìn.
Đợi một nhịp rồi cùng xem phần dây đeo nhé.
Mình vừa chuyển sang ánh sáng tự nhiên.
Ở góc này mới thấy rõ phần nút nhỏ.
Màu nào phù hợp với bộ đồ bạn định mặc?
Bạn muốn mình quay gần hơn nữa không?""".splitlines()

STYLES = ((-1, 1.19), (0, 1.10), (1, 1.0))
CHANNELS = ("jaw", "round", "spread", "seal", "teeth", "tuck")


def splits():
    parts = dict(train=sentences(), validation=VALID, test=TEST)
    seen = set()
    for lines in parts.values():
        for line in lines:
            key = " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", line).casefold()))
            if not key or key in seen:
                raise ValueError("Duplicated or empty sentence")
            seen.add(key)
    return parts


def save_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def synth(lines, path):
    from speech import voice, SynthesisConfig
    speaker = voice()
    rows = {}
    for i, line in enumerate(lines):
        for k, (style, scale) in enumerate(STYLES):
            cfg = SynthesisConfig(length_scale=scale, noise_scale=.45, noise_w_scale=.245)
            count = 0
            for n, part in enumerate(speaker.synthesize(line, syn_config=cfg, include_alignments=True)):
                if not part.phoneme_alignments:
                    raise ValueError("Missing alignment")
                codes, marks = cinema.align(part)
                x = cinema.features(part.audio_float_array, part.sample_rate, codes, style)
                rows[f"line_{i}_{k}_{n}"] = np.column_stack(
                    (x, targets(codes, marks, x, style))).astype("f4")
                count += 1
            if count == 0:
                raise ValueError("Missing synthesis")
        if i % 15 == 0:
            print(path.name, i+1, "/", len(lines), flush=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **rows)


def generate(folder):
    texts = splits()
    files = {}
    for part, lines in texts.items():
        data = folder/(part+".npz")
        synth(lines, data)
        files[part] = digest(data)
    save_json(folder/"data.json", {"sentences": texts, "sha256": files, "styles": STYLES})

def examples(folder, manifest, part):
    lines = manifest["sentences"][part]
    path = folder/(part+".npz")
    if digest(path) != manifest["sha256"][part]:
        raise ValueError("Mismatched cached features")
    required = {(i, j) for i in range(len(lines)) for j in range(len(STYLES))}
    seen = set()
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            _, i, j, _ = key.split("_")
            item = z[key]
            if (item.ndim != 2 or item.shape[0] < 3 or not np.isfinite(item).all()
                    or item.shape[1] != 1+len(cinema.CONTEXT)*(8+len(cinema.PHONES))+6):
                raise ValueError("Invalid feature block")
            seen.add((int(i), int(j)))
            yield item[:, :-6], item[:, -6:]
    if seen != required:
        raise ValueError("Missing sentence or style")


def normal_equations(folder, manifest):
    # Accumulate one sequence at a time. Do not retain every frame in memory.
    net = cinema.network()
    gram = rhs = None
    count = 0
    for x, y in examples(folder, manifest, "train"):
        pred = cinema.forward(x, net)
        design = np.column_stack((cinema._temporal_features(x, pred), np.ones(len(x))))
        residual = y-pred
        if gram is None:
            gram = np.zeros((design.shape[1], design.shape[1]))
            rhs = np.zeros((design.shape[1], len(CHANNELS)))
        gram += design.T @ design
        rhs += design.T @ residual
        count += len(x)
    return count, gram, rhs


def ridge(stats, penalty):
    count, gram, rhs = stats
    reg = np.eye(len(rhs)) * count * penalty
    reg[-1, -1] = 0.
    coef = np.linalg.solve(gram+reg, rhs).astype("f4")
    if not np.isfinite(coef).all():
        raise ValueError("Non-finite model")
    return coef[:-1], coef[-1]


def metrics(folder, manifest, part, adapter=None):
    raw_sum = np.zeros(len(CHANNELS))
    final_sum = raw_sum.copy()
    d1_sum = raw_sum.copy()
    total = speed_n = seals = count = 0
    peak_sealed = 0.
    for x, y in examples(folder, manifest, part):
        pred = cinema.forward(x, cinema.network())
        if adapter is not None:
            pred = cinema._correct(x, pred, adapter)
        idx = cinema.CONTEXT.index(0)*(8+len(cinema.PHONES))+8
        codes = x[:, idx:idx+len(cinema.PHONES)].argmax(axis=1)
        final = cinema._controls(x, codes, pred)
        if not np.isfinite(final).all() or np.any((final < 0) | (final > 1)):
            raise ValueError("Control bounds failed")
        raw_sum += np.abs(pred-y).sum(axis=0)
        final_sum += np.abs(final-y).sum(axis=0)
        d1_sum += np.abs(np.diff(final-y, axis=0)).sum(axis=0)
        peak_sealed = max(peak_sealed, float(final[codes == 2, 0].max(initial=0)))
        seals += int((codes == 2).sum())
        total += len(x)
        speed_n += len(x)-1
        count += 1
    return dict(clips=count, ticks=total, bilabial_ticks=seals, sealed_jaw_max=peak_sealed,
                raw_mae=float(raw_sum.mean()/total), raw_channels=(raw_sum/total).tolist(),
                final_mae=float(final_sum.mean()/total), final_channels=(final_sum/total).tolist(),
                delta_mae=float(d1_sum.mean()/speed_n))


def passes(base, trial):
    return (trial["raw_mae"] < base["raw_mae"] and trial["final_mae"] < base["final_mae"]
            and trial["delta_mae"] <= base["delta_mae"]*1.02
            and trial["bilabial_ticks"] > 0 and trial["sealed_jaw_max"] == 0.)


def train(folder, source):
    manifest = json.loads((source/"data.json").read_text(encoding="utf8"))
    if manifest["sentences"] != splits():
        raise ValueError("Sentence splits do not match")
    count, gram, rhs = stats = normal_equations(source, manifest)
    base = metrics(source, manifest, "validation")
    trials = []
    for penalty in (1e-6, 1e-5, 1e-4, 1e-3):
        candidate = ridge(stats, penalty)
        val = metrics(source, manifest, "validation", candidate)
        trials.append(dict(ridge=penalty, metrics=val, eligible=passes(base, val)))
        print("validation", penalty, val["raw_mae"], val["final_mae"], val["delta_mae"], flush=True)
    eligible = [v for v in trials if v["eligible"]]
    if not eligible:
        save_json(folder/"rejected.json", dict(baseline=base, trials=trials))
        raise ValueError("No candidate passed the validation checks")
    winner = min(eligible, key=lambda row: row["metrics"]["final_mae"])
    weights, bias = ridge(stats, winner["ridge"])
    dest = folder/"articulation_trial.npz"
    with dest.open("xb") as f:
        np.savez_compressed(f, version=1, weights=weights, bias=bias)
    selection = dict(train_ticks=count, base_sha256=digest(cinema.WEIGHTS), channels=CHANNELS,
                     validation_base=base, trials=trials, chosen_ridge=winner["ridge"],
                     sha256=digest(dest), python=sys.version, numpy=np.__version__)
    save_json(folder/"selection.json", selection)
    print("frozen", selection["sha256"], flush=True)
    # Load the selected file before opening the held-out features.
    with np.load(dest, allow_pickle=False) as z:
        frozen = z["weights"], z["bias"]
    old = metrics(source, manifest, "test")
    new = metrics(source, manifest, "test", frozen)
    holdout = dict(base=old, trial=new, passes=passes(old, new))
    save_json(folder/"test.json", holdout)
    print(json.dumps(holdout))
    if not holdout["passes"]:
        raise SystemExit("Test gate failed. Keep the previous model.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    if args.source is None:
        generate(args.out)
    train(args.out, args.source or args.out)
    print("seconds", round(time.monotonic()-start, 2))


if __name__ == "__main__":
    main()
