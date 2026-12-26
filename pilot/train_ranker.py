"""Offline preference ranker, never a Wan checkpoint.

python -m pilot.train_ranker DATASET NEW_REPORT.json
Each session directory has candidates.json, group.json and *.ballot.json.
Keep raw video and viewer identity out of this dataset.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from checkpoints import checksum, read
from pilot.candidates import KEY, VERSION, WEIGHTS

FIELDS = tuple(WEIGHTS)
# Pilot policy, not a claim about statistical power. Count distinct non-tied
# comparisons, not files, reviewers, or duplicated versions of the same video.
MINIMUM = {"train":30, "validation":8, "test":8}


def index(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Cần thư mục dữ liệu.")
    tables = []
    groups = {}
    missing = 0
    for folder in [root, *sorted(p for p in root.iterdir() if p.is_dir())]:
        if folder.resolve().parent != root and folder != root:
            continue
        candidates = folder/"candidates.json"
        if not candidates.is_file():
            continue
        info = folder/"group.json"
        if not info.exists():
            missing += 1
            continue
        data = read(info)
        split = data["split"]
        if split not in MINIMUM or data.get("rights") is not True:
            raise ValueError("Thiếu quyền dùng dữ liệu hoặc tên tập không hợp lệ.")
        for key in ("subject","session"):
            code = data[key]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", code):
                raise ValueError("Cần mã nhóm ẩn danh.")
            if groups.setdefault((key,code),split) != split:
                raise ValueError("Trùng người hoặc phiên quay giữa các tập.")
        tables.append((folder, split))
    return tables, missing, groups


def dataset(root):
    # Check subject/session separation before touching per-clip features.
    tables, missing, groups = index(root)
    samples = {key: [] for key in MINIMUM}
    seen, votes = {}, {}
    skipped = 0
    neither = set()
    for folder, split in tables:
        table_hash = checksum(folder/"candidates.json")
        table = read(folder/"candidates.json")
        if table["meter"] != VERSION:
            raise ValueError("Phiên bản đo không khớp.")
        by_key = {}
        for row in table["candidates"]:
            if row["state"] != "needs_review" or row["score"] is None:
                continue
            if (any(not KEY.fullmatch(row[k]) for k in ("key","sha256","image_sha256"))
                    or row["key"] in by_key or not 0 <= row["score"] <= 100):
                raise ValueError("Sai mã hoặc điểm của cảnh.")
            by_key[row["key"]] = row
            if row["features"].get("reference") is not None:
                refs = table.get("reference_groups")
                if not refs or any(groups.get((k,r[k])) in ("validation","test")
                                   for r in refs for k in ("subject","session")):
                    raise ValueError("Thiếu nguồn tham chiếu hoặc trùng nhóm giữ lại.")
            for fingerprint in (row["sha256"], row["image_sha256"]):
                if seen.setdefault(fingerprint,split) != split:
                    raise ValueError("Ảnh hoặc video xuất hiện ở nhiều tập.")
        for ballot in sorted(folder.glob("*.ballot.json")):
            if ballot.is_symlink() or ballot.stat().st_size > 65536:
                raise ValueError("Phiếu không hợp lệ.")
            ticket = read(ballot)
            if (ticket.get("source") != "viewer" or ticket.get("table_sha256") != table_hash
                    or ticket.get("trial_sha256") != table["trial_sha256"]):
                raise ValueError("Phiếu không khớp bảng duyệt.")
            uid = ticket["ballot_id"]
            if not re.fullmatch("[0-9a-f]{32}",uid):
                raise ValueError("Mã phiếu không hợp lệ.")
            for v in ticket["votes"]:
                a,b = v["pair"]
                if a == b or a not in by_key or b not in by_key or v["choice"] not in ("A","B","tie","neither"):
                    raise ValueError("Cặp không hợp lệ hoặc chứa bản đã loại.")
                left,right = by_key[a],by_key[b]
                if left["scene_id"] != right["scene_id"] or left["image_sha256"] != right["image_sha256"]:
                    raise ValueError("Chỉ so hai lượt của cùng một cảnh.")
                if v["choice"]=="neither":
                    neither.add((uid,*sorted((a,b))))
                    continue
                if v["choice"]=="tie":
                    skipped += 1
                    continue
                winner = left if v["choice"]=="A" else right
                one,two = sorted((left,right),key=lambda row:row["sha256"])
                if one["sha256"] == two["sha256"]:
                    raise ValueError("Hai bản cùng nội dung.")
                sign = 1 if winner == one else -1
                ident = one["sha256"],two["sha256"]
                if ident not in votes:
                    votes[ident] = [split, one, two, {}]
                # Multiple copies of the same ballot must not create extra votes.
                previous = votes[ident][3].setdefault(uid,sign)
                if previous != sign:
                    raise ValueError("Phiếu trùng nhưng quyết định khác nhau.")
    for split,one,two,ratings in votes.values():
        sign = np.sign(sum(ratings.values()))
        if not sign:
            skipped += 1
            continue
        # Positive direction always means the viewer-preferred take.
        diff = (vector(one)-vector(two))*sign
        baseline = (one["score"]-two["score"])*sign
        samples[split].append((diff,baseline))
    return samples, missing, skipped, len(neither)


def vector(row):
    vals = [row["features"].get(name) for name in FIELDS]
    if any(v is not None and not 0 <= v <= 1 for v in vals):
        raise ValueError("Đặc trưng ngoài miền.")
    return np.array([.5 if v is None else v for v in vals],float)


def accuracy(margins):
    return float(np.mean(np.where(margins==0,.5,margins>0)))


def fit(samples):
    """Pairwise logistic loss. Tune regularization on validation only."""
    arrays = {k: np.stack([x for x,_ in rows]) for k, rows in samples.items()}
    base = {k: accuracy(np.array([b for _,b in rows])) for k,rows in samples.items()}
    train = arrays["train"]
    best = None
    for penalty in (.1, .01, .001):
        w = np.zeros(len(FIELDS))
        for _ in range(300):
            gradient = train.T @ (1/(1+np.exp(np.clip(train @ w,-60,60))))/len(train)
            w += .45*(gradient-penalty*w)
        val_loss = float(np.logaddexp(0,-arrays["validation"]@w).mean())
        if best is None or val_loss < best[0]:
            best = val_loss,penalty,w
    loss,penalty,w = best
    scores = {k:accuracy(x@w) for k,x in arrays.items()}
    result = dict(baseline=base,accuracy=scores,validation_loss=loss,l2=penalty)
    if all(scores[k]>base[k] for k in ("validation","test")):
        result.update(state="candidate_only", weights=w.tolist(),fields=list(FIELDS))
    else:
        result["state"]="keep_rules"
    return result


def train(root):
    samples,missing,skipped,neither=dataset(root)
    counts={k:len(rows) for k,rows in samples.items()}
    report=dict(meter=VERSION,counts=counts,minimum=MINIMUM,missing_groups=missing,
                ties_skipped=skipped,neither_skipped=neither,state="insufficient_labels",active="rules")
    if all(counts[k]>=n for k,n in MINIMUM.items()):
        report.update(fit(samples))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    result=train(args.dataset)
    with args.report.open("x",encoding="utf-8") as out:
        json.dump(result,out,allow_nan=False,indent=2)
    print(result)
