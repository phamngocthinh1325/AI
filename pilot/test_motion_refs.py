"""Offline landmark fixtures only, independent of an installed pose detector."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from . import motion_refs as refs


def clip(action="glance", actor="p1", fps=20, gain=1., moving=True):
    frames = []
    for i in range(fps*2):
        t = i/fps
        dx, dy = (i % 3)*2, i % 5  # moving camera, even if the subject is still

        def pos(x, y):
            return [x+dx, y+dy, .97]

        def ramp(start, span=.3):
            return gain*min(1., max(0., (t-start)/span)) if moving else 0.

        pull = ramp(1.) - ramp(1.4)
        smile = ramp(.6) - ramp(1.15)
        steps = ramp(.2)-ramp(.9)
        p = dict(bg1=pos(5, 10), bg2=pos(175, 10), bg3=pos(170, 215),
                 bg4=pos(100+50*t, 130),  # a moving outlier
                 left_eye=pos(75, 48), right_eye=pos(105, 48),
                 iris=pos(90, 48+2*ramp(.2)), nose=pos(90, 60+4*ramp(.4)),
                 lip=pos(90, 75), mouth_left=pos(80, 75-3*smile), mouth_right=pos(100, 75-3*smile),
                 left_shoulder=pos(55, 90), right_shoulder=pos(125, 90),
                 left_hip=pos(60, 180), right_hip=pos(120, 180),
                 left_wrist=pos(30+10*steps, 175), right_wrist=pos(140-10*steps, 175),
                 left_ankle=pos(70-7*steps, 280), right_ankle=pos(110+7*steps, 280),
                 finger=pos(45+15*ramp(.6)+4*pull, 135), seam=pos(60+4*pull, 135),
                 fold=pos(65+4*pull, 135), cloth_anchor=pos(75, 125))
        frames.append(dict(t=t, points=p))
    return dict(start=0., end=2., frames=frames, action=action, framing="medium",
                subject=actor, session="s1", rights=True, adult=True,
                video_sha256=hashlib.sha256(actor.encode()).hexdigest())


class MotionRefTests(unittest.TestCase):
    def test_camera_jitter_does_not_create_expression(self):
        d = clip(moving=False)
        m = refs.measure(d)
        self.assertEqual(m["camera"], "translation")
        self.assertEqual(m["metrics"]["face_amp"], 0)
        self.assertEqual(m["metrics"]["smile_speed_p90"], 0)
        self.assertNotIn("gaze_to_head_s", m["metrics"])
        for frame in d["frames"]:
            for n in ("bg1", "bg2"):
                del frame["points"][n]
        m = refs.measure(d)
        self.assertEqual(m["camera"], "unknown")
        self.assertNotIn("face_amp", m["metrics"])

    def test_time_units_and_motion_groups(self):
        for fps in (20, 40):
            metrics = refs.measure(clip(fps=fps))["metrics"]
            self.assertAlmostEqual(metrics["gaze_to_head_s"], .2, delta=.05)
            self.assertAlmostEqual(metrics["head_to_hand_s"], .2, delta=.05)
            self.assertAlmostEqual(metrics["head_speed_p90"], 4/30/.3, places=4)
            self.assertAlmostEqual(metrics["face_amp"], 0)
        smile = refs.measure(clip("question"))["metrics"]
        self.assertGreater(smile["smile_rise_s"], .15)
        self.assertGreater(smile["smile_fall_s"], .2)
        step = refs.measure(clip("step"))["metrics"]
        self.assertAlmostEqual(step["left_opposite_lag_s"], 0)
        self.assertAlmostEqual(step["left_opposite_corr"], 1)

    def test_touch_and_visibility(self):
        d = dict(clip("fabric"), touch=1., release=1.4)
        m = refs.measure(d)
        self.assertTrue(m["usable"])
        self.assertEqual(m["metrics"]["slip_p95"], 0)
        self.assertGreater(m["metrics"]["deceleration_s"], 0)
        self.assertAlmostEqual(m["metrics"]["fabric_return_s"], .25, delta=.05)
        for f in d["frames"]:
            del f["points"]["cloth_anchor"]
        self.assertNotIn("fabric_return_s", refs.measure(d)["metrics"])
        for f in d["frames"][10:20]:
            del f["points"]["finger"]
        m = refs.measure(d)
        self.assertFalse(m["usable"])
        self.assertIn("unknown_hand", m["flags"])
        self.assertNotIn("slip_p95", m["metrics"])

    def test_lost_landmarks_and_mixed_subjects(self):
        d = clip()
        d["frames"][6]["points"]["nose"][2] = .1
        m = refs.measure(d)
        self.assertEqual(m["coverage"]["head"], .975)
        self.assertIn("filled_head_6", m["flags"])
        d["frames"][7]["points"]["nose"][2] = .1
        self.assertFalse(refs.measure(d)["usable"])
        for invalid in [dict(people=2), dict(track="other"), dict(blurred=True),
                        dict(filtered=True), dict(cut=True), dict(t=.0), dict(t=float("nan"))]:
            bad = copy.deepcopy(d)
            bad["frames"][6].update(invalid)
            with self.assertRaises(ValueError):
                refs.measure(bad)

    def test_labeled_sources_rights_matching_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = clip()
            (root / "sample.avi").write_bytes(b"p1")
            for i, sample in enumerate([dict(first, video="sample.avi"), clip(actor="p2", gain=1.1),
                                        clip(actor="p3", gain=.95), dict(first, adult=False),
                                        dict(first, rights="false"), dict(first, video="../sample.avi"),
                                        dict(first, video="sample.avi", video_sha256="a"*64), first]):
                (root / f"{i}.motion.json").write_text(json.dumps(sample), encoding="utf8")
            bank = refs.load_references(root)
            self.assertEqual(len(bank["samples"]), 3)
            self.assertEqual(bank["rejected"]["rights_or_age_unknown"], 2)
            self.assertEqual(bank["rejected"]["invalid_video"], 1)
            self.assertEqual(bank["rejected"]["duplicate_interval"], 1)
            self.assertEqual(bank["rejected"]["video_checksum"], 1)
            saved = json.dumps(bank, allow_nan=False)
            for forbidden in ("sample.avi", "frames", "left_eye", first["video_sha256"]):
                self.assertNotIn(forbidden, saved)
            path = root / "0.motion.json"
            with self.assertRaisesRegex(ValueError, "video_checksum"):
                refs.measure_file(path, video_sha256="0"*64)
            candidate = refs.measure_file(path, video_sha256=first["video_sha256"])
            profile = refs.match(bank, "glance", "medium", 2)
            self.assertEqual(profile["count"], 3)
            self.assertEqual(profile["metrics"]["head_amp"]["n"], 3)
            near = refs.compare(profile, candidate["metrics"])
            far = refs.compare(profile, refs.measure(clip(gain=8.))["metrics"])
            self.assertGreater(near["score"], far["score"])
            for group in [("step", "medium", 2), ("glance", "full", 2), ("glance", "medium", 4)]:
                self.assertIsNone(refs.compare(refs.match(bank, *group), candidate["metrics"])["score"])
            bank["samples"].pop()
            self.assertIsNone(refs.compare(refs.match(bank, "glance", "medium", 2), candidate["metrics"])["score"])
