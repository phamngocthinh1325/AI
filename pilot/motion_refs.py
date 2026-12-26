"""Rule-based 2D motion measurements from authorized local landmark sidecars.

One uncut interval per *.motion.json. See MOTION_REFS.md for units and labels.
No tracker downloads, identity matching, speech extraction or training.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

VERSION = "motion-refs-1"
ACTIONS = {"camera", "glance", "step", "fabric", "question", "detail"}
FRAMING = {"full", "medium", "detail", "close-up", "low", "low side"}
MIN_COVERAGE = .8
CONFIDENCE = .65


def _finite(value):
    if type(value) not in (float, int) or abs(value) > 1e12 or not math.isfinite(value):
        raise ValueError("invalid_number")
    return float(value)


def _rows(data):
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise ValueError("invalid_input")
    frames = data["frames"]
    if not 6 <= len(frames) <= 5000 or not all(isinstance(f, dict) for f in frames):
        raise ValueError("invalid_frames")
    start, end = _finite(data.get("start")), _finite(data.get("end"))
    time = np.array([_finite(f.get("t")) for f in frames])
    delta = np.diff(time)
    if (not 0 <= start < end or not .25 <= end-start <= 60
            or time[0] < start or time[-1] >= end or delta.min() < .001
            or delta.max() > min(.2, 2.5*np.median(delta))
            or max(time[0]-start, end-time[-1]) > min(.2, 1.6*np.median(delta))):
        raise ValueError("invalid_pts")
    if data.get("filtered") or any(f.get("cut") or f.get("filtered")
                                   or f.get("people", 1) != 1
                                   or f.get("track") != frames[0].get("track") for f in frames):
        raise ValueError("mixed_or_filtered")
    if any(f.get("blurred") or not isinstance(f.get("points"), dict) for f in frames):
        raise ValueError("blur_or_missing_points")
    return frames, time, start, end


def _track(frames, name):
    xy = np.full((len(frames), 2), np.nan)
    for i, frame in enumerate(frames):
        point = frame["points"].get(name)
        if point is None:
            continue
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError("invalid_landmark")
        x, y, confidence = map(_finite, point)
        if not 0 <= confidence <= 1:
            raise ValueError("invalid_confidence")
        if confidence >= CONFIDENCE:
            xy[i] = (x, y)
    return xy


def _camera(frames):
    """Translation only. Never assign residual camera motion to the presenter."""
    anchors = np.stack([_track(frames, f"bg{i}") for i in range(1, 6)], axis=1)
    offset = np.full((len(frames), 2), np.nan)
    for i, shifts in enumerate(anchors - anchors[0]):
        valid = np.isfinite(shifts).all(axis=1)
        if valid.sum() < 3:
            continue
        shift = np.median(shifts[valid], axis=0)
        stable = np.linalg.norm(shifts-shift, axis=1) <= 2
        if stable.sum() >= 3 and np.ptp(anchors[0, stable], axis=0).max() >= 20:
            offset[i] = np.median(shifts[stable], axis=0)
    return offset


def _complete(series, time, name, coverage, flags):
    # Only bridge isolated low-confidence samples bounded by trustworthy frames.
    valid = np.isfinite(series).all(axis=1)
    coverage[name] = round(float(valid.mean()), 4)
    if valid.mean() < MIN_COVERAGE or not (valid[0] and valid[-1]):
        return False
    gaps = np.flatnonzero(~valid)
    if len(gaps):
        if np.any(np.diff(gaps) == 1) or np.any(time[gaps+1] - time[gaps-1] > .135):
            return False
        for column in series.T:
            column[gaps] = np.interp(time[gaps], time[valid], column[valid])
        flags.extend(f"filled_{name}_{int(i)}" for i in gaps)
    return True


def _dynamics(time, series, name, metrics):
    """Magnitude and onset from actual timestamps, without smoothing events."""
    base = np.median(series[:max(1, len(time)//12)], axis=0)
    distance = np.linalg.norm(series-base, axis=1)
    velocity = np.diff(series, axis=0) / np.diff(time)[:, None]
    midpoint = (time[:-1] + time[1:]) / 2
    accel = np.diff(velocity, axis=0) / np.diff(midpoint)[:, None]
    amp = float(np.quantile(distance, .95))
    metrics[name+"_amp"] = amp
    metrics[name+"_speed_p90"] = float(np.quantile(np.linalg.norm(velocity, axis=1), .9))
    metrics[name+"_accel_p90"] = float(np.quantile(np.linalg.norm(accel, axis=1), .9))
    if amp < .01:
        return None
    active = distance > .25*amp
    crossing = np.flatnonzero(active[:-1] & active[1:])
    return float(time[crossing[0]]) if len(crossing) else None


def _smile(trace, time, metrics):
    y = trace[:, 0]
    baseline = float(np.median(y[:max(1, len(y)//12)]))
    peak = int(np.argmax(y))
    size = y[peak]-baseline
    if size <= .01:
        return
    rise = np.flatnonzero(y[:peak] <= baseline + .2*size)
    fall = np.flatnonzero(y[peak:] <= baseline + .2*size)
    if rise.size:
        metrics["smile_rise_s"] = float(time[peak] - time[rise[-1]])
    if fall.size:
        metrics["smile_fall_s"] = float(time[peak+fall[0]] - time[peak])


def _touch(time, touch, release, hand, relative, fold, metrics):
    if hand is not None:
        speed = np.linalg.norm(np.diff(hand, axis=0), axis=1) / np.diff(time)
        previous = np.flatnonzero(time[1:] <= touch)
        if len(previous) >= 2:
            peak = int(previous[np.argmax(speed[previous])])
            if speed[peak] > .02 and speed[previous[-1]] < speed[peak]*.7:
                metrics["deceleration_s"] = float(touch-time[peak+1])
    hold = (time >= touch) & (time < release)
    if relative is not None and hold.sum() >= 2:
        offset = relative[hold]
        metrics["slip_p95"] = float(np.quantile(np.linalg.norm(offset-offset[0], axis=1), .95))
    if fold is not None:
        # First return towards the initial crease position sustained for two samples.
        distance = np.linalg.norm(fold-fold[0], axis=1)
        if hold.sum() >= 2 and distance[hold].max() > .01:
            returned = (time >= release) & (distance <= .2*distance[hold].max())
            settled = np.flatnonzero(returned[:-1] & returned[1:])
            if len(settled):
                metrics["fabric_return_s"] = float(time[settled[0]] - release)


def measure(data):
    frames, t, start, end = _rows(data)
    action, framing = data.get("action"), data.get("framing")
    if action == "step_stop":
        action = "step"
    if not isinstance(action, str) or action not in ACTIONS:
        raise ValueError("invalid_action")
    if not isinstance(framing, str) or framing not in FRAMING:
        raise ValueError("invalid_framing")
    contact = "touch" in data or "release" in data
    if contact:
        touch, release = _finite(data.get("touch")), _finite(data.get("release"))
        if action != "fabric" or not start <= touch < release < end:
            raise ValueError("invalid_contact")

    flags, coverage, metrics, tracks, onsets = [], {}, {}, {}, {}
    camera = _camera(frames)
    stabilized = _complete(camera, t, "camera", coverage, flags)
    if not stabilized:
        flags.append("unknown_camera")
    points = {}

    def point(name):
        if name not in points:
            points[name] = _track(frames, name)
        return points[name]

    def scale(a, b):
        span = np.linalg.norm(point(a)-point(b), axis=1)
        span[span < 4] = np.nan
        return span[:, None]

    def record(name, xy):
        if _complete(xy, t, name, coverage, flags):
            tracks[name] = xy
            onsets[name] = _dynamics(t, xy, name, metrics)

    eyes = (point("left_eye")+point("right_eye"))/2
    shoulders = (point("left_shoulder")+point("right_shoulder"))/2
    eye_width = scale("left_eye", "right_eye")
    body = scale("left_shoulder", "right_shoulder")
    if np.isfinite(body).mean() < MIN_COVERAGE:
        body = scale("palm_left", "palm_right")
    if stabilized:
        # Normalize absolute tracks by one stable scale, not their positions
        # relative to the top-left corner divided by changing body spans.
        for name, track, unit in (("face", eyes, eye_width), ("hand", point("finger"), body),
                                  ("crease", point("fold"), body)):
            span = unit[np.isfinite(unit)]
            if len(span) >= MIN_COVERAGE * len(t):
                record(name, (track-camera)/np.median(span))
            else:
                coverage[name] = 0.
    # Eye-local coordinates prevent head roll from appearing as an eye dip.
    axis = (point("right_eye") - point("left_eye")) / eye_width
    normal = np.column_stack((-axis[:, 1], axis[:, 0]))

    def local(vector):
        return np.column_stack(((vector*axis).sum(axis=1),
                                (vector*normal).sum(axis=1))) / eye_width

    record("gaze", local(point("iris")-eyes))
    record("head", local(point("nose")-eyes))
    for name in ("gaze", "head"):
        if name in tracks:
            y = tracks[name][:, 1]
            width = max(1, len(t)//12)
            metrics[name+"_down"] = np.quantile(y, .95)-np.median(y[:width])
            metrics[name+"_end_delta"] = np.median(y[-width:])-np.median(y[:width])
    corners = (point("mouth_left")+point("mouth_right"))/2
    record("smile", local(point("lip")-corners)[:, 1:2])
    if "smile" in tracks:
        _smile(tracks["smile"], t, metrics)
    for a, b in (("gaze", "head"), ("head", "hand"), ("gaze", "hand")):
        if onsets.get(a) is not None and onsets.get(b) is not None:
            metrics[f"{a}_to_{b}_s"] = onsets[b]-onsets[a]

    if action == "step":
        hips = (point("left_hip")+point("right_hip"))/2
        torso = np.linalg.norm(shoulders-hips, axis=1)[:, None]
        torso[torso < 4] = np.nan
        for side, opposite in (("left", "right"), ("right", "left")):
            arm, leg = side+"_arm", opposite+"_leg"
            record(arm, (point(side+"_wrist")-shoulders)/torso)
            record(leg, (point(opposite+"_ankle")-hips)/torso)
            if onsets.get(arm) is not None and onsets.get(leg) is not None:
                metrics[side+"_opposite_lag_s"] = onsets[arm]-onsets[leg]
                x, y = tracks[arm][:, 0], tracks[leg][:, 0]
                if min(x.std(), y.std()) > .01:
                    metrics[side+"_opposite_corr"] = float(np.corrcoef(x, y)[0, 1])
    if contact:
        record("contact", (point("finger")-point("seam"))/body)
        record("fold_relative", (point("fold")-point("cloth_anchor"))/body)
        _touch(t, touch, release, tracks.get("hand"), tracks.get("contact"),
               tracks.get("fold_relative"), metrics)
        if "fold_relative" not in tracks:
            flags.append("unknown_fabric_response")

    needed = {"camera": ("head",), "glance": ("gaze", "head"),
              "step": ("left_arm", "right_arm", "left_leg", "right_leg"),
              "fabric": ("crease", "contact", "hand") if contact else ("crease",),
              "question": ("smile", "head"), "detail": ("crease",)}[action]
    flags.extend("unknown_"+n for n in needed if n not in tracks)
    return dict(action=action, framing=framing, duration=end-start, contact=contact,
                camera="translation" if stabilized else "unknown",
                flags=flags, coverage=coverage, usable=all(n in tracks for n in needed),
                metrics={k: round(float(v), 6) for k, v in metrics.items() if math.isfinite(v)})


def _read(path):
    if path.is_symlink() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("invalid_file")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid_json") from exc
    if not isinstance(data, dict):
        raise ValueError("invalid_input")
    return data


def measure_file(path, video_sha256=None):
    """Read a candidate's annotations without adding it to the human data."""
    data = _read(Path(path))
    if video_sha256 is not None and (not re.fullmatch("[0-9a-f]{64}", video_sha256)
                                    or data.get("video_sha256") != video_sha256):
        raise ValueError("video_checksum")
    return measure(data)


def _stats(values):
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return dict(n=len(values), median=float(q[2]), p10=float(q[0]), p90=float(q[4]),
                iqr=round(float(q[3]-q[1]), 6))


def _summary(samples):
    def collect(field):
        series = {}
        for sample in samples:
            for name, value in sample[field].items():
                series.setdefault(name, []).append(_finite(value))
        return series
    metrics = {k: _stats(v) for k, v in collect("metrics").items()}
    for name in metrics:
        metrics[name]["subjects"] = len({s["subject"] for s in samples if name in s["metrics"]})
    return dict(count=len(samples), subjects=len({s["subject"] for s in samples}),
                metrics=metrics,
                coverage={k: round(sum(v)/len(samples), 4) for k, v in collect("coverage").items()})


def _reference(data, root):
    if data.get("rights") is not True or data.get("adult") is not True:
        raise ValueError("rights_or_age_unknown")
    for key in ("subject", "session"):
        code = data.get(key)
        if not isinstance(code, str) or not re.fullmatch("[A-Za-z0-9_-]{1,48}", code):
            raise ValueError("missing_group")
    digest = data.get("video_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("video_checksum")
    if "video" in data:
        name = data["video"]
        if not isinstance(name, str) or not re.fullmatch(r"[\w .-]+\.(avi|mp4|mov|mkv)", name, re.I):
            raise ValueError("invalid_video")
        path = root / name
        if path.is_symlink() or path.resolve().parent != root or not path.is_file():
            raise ValueError("invalid_video")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("video_checksum")
    sample = measure(data)
    if not sample["usable"]:
        raise ValueError("missing_required_track")
    return dict(sample, subject=data["subject"], session=data["session"])


def load_references(folder):
    """Return motion summaries only. No raw landmarks, frames or absolute paths."""
    root = Path(folder).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("expected_directory")
    samples, rejected, seen = [], {}, set()
    for path in sorted(root.glob("*.motion.json")):
        try:
            data = _read(path)
            sample = _reference(data, root)
            identity = (data["video_sha256"], data["start"], data["end"])
            if identity in seen:
                raise ValueError("duplicate_interval")
            seen.add(identity)
            samples.append(sample)
        except (ValueError, OSError, OverflowError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "unreadable"
            rejected[reason] = rejected.get(reason, 0)+1
    groups = {k: _summary([s for s in samples if s["action"] == k])
              for k in sorted(ACTIONS) if any(s["action"] == k for s in samples)}
    return dict(version=VERSION, samples=samples, groups=groups, rejected=rejected)


def match(bank, action, framing, duration, contact=None):
    """Match only the same action/view, within 25% in duration."""
    if bank.get("version") != VERSION:
        raise ValueError("unknown_reference_version")
    if _finite(duration) <= 0:
        raise ValueError("invalid_duration")
    action = "step" if action == "step_stop" else action
    samples = [s for s in bank["samples"]
               if s["action"] == action and s["framing"] == framing
               and (contact is None or s["contact"] == contact)
               and abs(s["duration"]-duration) <= .25*duration]
    profile = _summary(samples)
    # A smile cannot substitute for arm/foot phase or fabric interaction.
    groups = {"camera": ("head_", "face_", "gaze_"),
              "glance": ("gaze_", "head_"), "step": ("left_", "right_"),
              "question": ("smile_", "head_", "gaze_"),
              "detail": ("crease_",),
              "fabric": ("hand_", "contact_", "crease_", "fold_", "slip_",
                         "fabric_", "deceleration_", "gaze_to_hand", "head_to_hand")}
    profile["metrics"] = {k: v for k, v in profile["metrics"].items()
                          if k.startswith(groups.get(action, ()))}
    return profile


def compare(profile, metrics):
    """Descriptive agreement with a measured interval, never a trained score."""
    scores = {}
    if profile["subjects"] >= 2:
        for name, bounds in profile["metrics"].items():
            if bounds["n"] < 3 or bounds["subjects"] < 2 or name not in metrics:
                continue
            value = _finite(metrics[name])
            low, high = bounds["p10"], bounds["p90"]
            gap = max(low-value, value-high, 0)
            width = high-low
            if width > 1e-6:
                scores[name] = 1/(1+gap/width)
    return dict(count=profile["count"], matched=sorted(scores),
                score=round(sum(scores.values())/len(scores), 6) if scores else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bank = load_references(args.references)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(bank, out, indent=2, allow_nan=False)
    print(f"{len(bank['samples'])} accepted, {sum(bank['rejected'].values())} rejected")
