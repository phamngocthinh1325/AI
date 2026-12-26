"""Local red T-shirt pilot only. Compare one shot with its own approved PNG.

python -B -m pilot.starcheck 1.png shot1.avi [--details]
python -B -m pilot.starcheck output/pilot/shirt output/pilot/shirt/draft --draft
Extra dependencies for this diagnostic only: scipy and av.
A heuristic for visual review, not proof of authenticity or scene quality.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

# Sampling in units of sqrt(area) keeps rotation and aspect distortions visible.
GRID = np.mgrid[-60:61, -60:61] / 44
THETA = np.deg2rad(np.arange(360))
RAYS = np.array([np.sin(THETA), np.cos(THETA)])[:, :, None] * np.arange(60) + 60


def detect(rgb):
    """Find a connected yellow print with a red border. Return None if absent."""
    h, w = rgb.shape[:2]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    gold = (r > 100) & (g > 88) & (r-b > 50) & (g-b > 30) & (g > r*.49) & (g < r*1.16)
    red = (r > 60) & (r-g > 38) & (r > 1.65*g) & (r > 1.35*b)
    labels, count = ndi.label(gold, np.ones((3, 3)))
    if not count:
        return None
    area = np.bincount(labels.ravel())
    near = np.bincount(labels[ndi.maximum_filter(red, 7)], minlength=count+1)
    score = np.where(area >= max(30, .00055*h*w), near, 0)
    score[0] = 0
    for idx in score.argsort()[::-1][:6]:
        if score[idx] < 16:
            break
        ys, xs = np.nonzero(labels == idx)
        cy, cx = ys.mean(), xs.mean()
        if not .15*w < cx < .85*w:
            continue
        coords = GRID * np.sqrt(area[idx]) + np.array([cy, cx])[:, None, None]
        mask = ndi.map_coordinates(labels, coords, order=0) == idx
        ring = ndi.maximum_filter(mask, 13) & ~ndi.maximum_filter(mask, 5)
        if not ring.any():
            continue
        surround = float(ndi.map_coordinates(red, coords, order=0)[ring].mean())
        if surround < .5:
            continue
        # Sampling all 360 rays avoids unpopulated angle bins, especially at
        # the vertical tip where neighboring pixel columns are degrees apart.
        radii = ndi.map_coordinates(mask.astype(np.float32), RAYS, order=1)
        radius = radii.sum(axis=1) / 44
        radius = ndi.gaussian_filter1d(radius, 3, mode="wrap")
        tips = (radius == ndi.maximum_filter1d(radius, 41, mode="wrap")) & (radius > .68)
        tips &= (radius - ndi.minimum_filter1d(radius, 55, mode="wrap")) > .15
        return dict(area=float(area[idx]/(h*w)), x=cx/w, y=cy/h, tips=int(tips.sum()),
                    red_ring=surround, mask=mask, color=np.mean(rgb[ys, xs], axis=0))
    return None


def measure(frame, ref, previous=None):
    star = detect(frame)
    if star is None:
        return dict(visible=False, flags=["missing_or_occluded"])
    mask = star["mask"]
    iou = (mask & ref["mask"]).sum() / (mask | ref["mask"]).sum()
    ratio = star["area"] / ref["area"]
    color = np.max(np.abs(star["color"] - ref["color"]))
    x, y = star["x"], star["y"]
    jump = 0.
    if previous and previous["visible"]:
        jump = np.hypot(x - previous["x"], y - previous["y"])
    flags = [name for name, bad in [
        ("tips", star["tips"] != 5), ("shape", iou < .70), ("size", not .5 <= ratio <= 2),
        ("red_border", star["red_ring"] < .75), ("color", color > 55), ("jump", jump > .04),
    ] if bad]
    return dict(visible=True, tips=star["tips"], iou=round(float(iou), 4),
                area_ratio=round(ratio, 4), red_ring=round(star["red_ring"], 4),
                rgb_max_delta=round(float(color), 2), x=round(float(x), 5),
                y=round(float(y), 5), center_step=round(float(jump), 5), flags=flags)


def scan(reference, frames, details=False):
    ref = detect(reference)
    if not ref or ref["tips"] != 5:
        raise ValueError("Invalid reference: expected a five-point star on red.")
    rows = []
    for frame in frames:
        rows.append(measure(frame, ref, rows[-1] if rows else None))
    if not rows:
        raise ValueError("No decoded frames.")
    visible = [row for row in rows if row["visible"]]
    report = dict(frames=len(rows), detected=len(visible),
                  five_tips=sum(row["tips"] == 5 for row in visible),
                  flagged_frames_0based={i: row["flags"] for i, row in enumerate(rows) if row["flags"]})
    if visible:
        for key in ("iou", "area_ratio", "red_ring", "rgb_max_delta", "center_step"):
            values = [row[key] for row in visible]
            report[key] = [min(values), max(values)]
    if details:
        report["details"] = rows
    return report


def read_frames(path):
    if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        with Image.open(path) as image:
            yield np.array(image.convert("RGB"))
        return
    import av
    with av.open(str(path.resolve(strict=True)), options={"protocol_whitelist": "file"}) as video:
        for frame in video.decode(video=0):
            if frame.width > 432:
                frame = frame.reformat(width=432, height=round(frame.height * 432 / frame.width))
            yield frame.to_ndarray(format="rgb24")


def check_draft(folder, draft):
    """Decode every output frame, with a new comparison at each planned cut."""
    from itertools import islice
    from checkpoints import checksum, read
    checks = read(draft / "checks.json")
    selection = read(draft / "selection.json")
    path = draft / "review.mp4"
    if checks["sha256"] != checksum(path) or selection["trial_sha256"] != checksum(folder / "trial.json"):
        raise ValueError("Bản nháp hoặc bảng duyệt đã thay đổi.")
    cuts = checks["cut_frames"]
    if len(cuts) != 5 or cuts[0] != 0 or cuts[-1] != checks["frames"]:
        raise ValueError("Cần lịch dựng bốn cảnh.")
    frames = read_frames(path)
    sections = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:]), 1):
        image = folder / f"{i}.png"
        if checksum(image) != selection["takes"][i-1]["approved_frame"]:
            raise ValueError(f"Kiểm tra lại ảnh cảnh {i}.")
        report = scan(next(read_frames(image)), islice(frames, b-a))
        if report["frames"] != b-a:
            raise ValueError("Bản nháp bị thiếu khung.")
        report.update(scene=i, first_frame=a)
        sections.append(report)
    if next(frames, None) is not None:
        raise ValueError("Số khung vượt lịch dựng.")
    return dict(video_sha256=checks["sha256"], reference="approved keyframes",
                method="red surround + gold component + radial peaks, not semantic or face QA",
                frames=checks["frames"], detected=sum(s["detected"] for s in sections),
                five_tips=sum(s["five_tips"] for s in sections), scenes=sections)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    if args.draft:
        result = check_draft(args.reference, args.clip)
    else:
        reference = next(read_frames(args.reference))
        result = scan(reference, read_frames(args.clip), args.details)
    print(json.dumps(result, indent=2))
