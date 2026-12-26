"""Offline candidate selection regressions. Synthetic footage checks mechanics only."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from checkpoints import checksum, write
from pilot import candidates as c


def scene():
    return dict(id=1, start=0., end=4., line="Thử", action="step", framing="full",
                peak=2., static=False, samples=192000)


class MeasurementTests(unittest.TestCase):
    def test_motion_at_border_does_not_imply_moving_face(self):
        clip = np.zeros((30, 96, 54, 3), "u1")
        clip[1::2, :, :4] = 255
        shot = dict(scene(), action="question")
        features, metrics, flags = c.image_metrics(clip, shot, clip[0])
        self.assertEqual(features["timing"], 0.)
        self.assertIsNone(metrics["peak_activity_s"])
        self.assertTrue(flags)
        static, _, _ = c.image_metrics(clip, dict(shot, static=True), clip[0])
        self.assertIsNone(static["timing"])
        self.assertIsNone(static["settle"])

    def test_focus_loss_and_recovery_mapped_to_voice(self):
        frame = np.random.default_rng(13).integers(0, 256, (96, 54, 3), "u1")
        frames = np.repeat(frame[None], 16, axis=0)
        frames[8:10] = 128
        _, values, issues = c.image_metrics(frames, scene(), frame)
        self.assertEqual([j["frame"] for j in values["focus_jumps"]], [8, 10])
        self.assertTrue(any(i["start"] == 2. and i["end"] == 2.5 for i in issues))

    @unittest.skipUnless(find_spec("scipy"), "Optional red shirt detector")
    def test_occlusion_is_a_warning_not_a_confirmed_wrong_product(self):
        img = Image.new("RGB", (216, 384), "red")
        t = np.arange(10)*np.pi/5 - np.pi/2
        r = np.tile([70., 28.], 5)
        ImageDraw.Draw(img).polygon(list(zip(108+r*np.cos(t), 184+r*np.sin(t))), "gold")
        ref = np.asarray(img)
        hidden = ref.copy()
        hidden[100:265, 36:180] = [199, 167, 146]
        info, flags, frac = c.print_check([ref, hidden, ref], ref, ref, scene())
        self.assertEqual(info["detected"], 2)
        self.assertIn("bị che", flags[0]["reason"])
        self.assertAlmostEqual(frac, 2/3)

    def test_sequence_can_prefer_the_more_consistent_take(self):
        def row(name, score, offset):
            return dict(state="needs_review", score=score, key=name, metrics={
                "head_rgb_offset": [0]*3, "tail_rgb_offset": [offset]*3})
        shots = [[row("better alone", 92., 21), row("steady", 90., 1)], [row("end", 95., 1)]]
        self.assertEqual(c.rank_combinations(shots)[0]["keys"], ["steady", "end"])
        shots.insert(1, [dict(state="rejected", score=None)])
        self.assertEqual(c.rank_combinations(shots), [])


class CacheTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.folder = root / "test"
        self.folder.mkdir()
        self.cache = root / "cache"
        self.cache.mkdir()
        shot = scene()
        still = self.folder / "1.png"
        Image.new("RGB", (160, 288), "orange").save(still)
        (self.folder / "source.png").write_bytes(still.read_bytes())
        self.sha = checksum(still)
        (self.folder / "voice.srt").write_bytes(b"test")
        trial = self.folder / "trial.json"
        write(trial, dict(state="awaiting_review", mode="generative",
                          reference_sha256=self.sha, srt_sha256=checksum(self.folder / "voice.srt"),
                          audio_sha256="audio", scenes=[dict(shot, sha256=self.sha, keyframe="1.png")]))
        valid = patch.object(c, "validate_audio", return_value=dict(sha256="audio", scenes=[shot]))
        valid.start()
        self.addCleanup(valid.stop)
        self.config = dict(stage="motion", refs=[self.sha], models={}, args=[
            "--fps", "16", "--video-frames", "65", "-W", "160", "-H", "288", "-s", "8"])
        self.selection = dict(trial_sha256=checksum(trial), audio_sha256="audio")
        self.key = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        self.clip = self.cache / (self.key + ".avi")
        self.clip.write_bytes(b"fixture")
        self.save()

    def save(self, **extra):
        write(self.clip.with_suffix(".json"), dict(config=self.config, sha256=checksum(self.clip),
                                                  elapsed_s=1., **extra))
        self.selection.update(takes=[dict(key=self.key, approved_frame=self.sha,
                                          sha256=checksum(self.clip))])

    def evaluate(self):
        return c.evaluate(self.folder, plan=[scene()], selection=self.selection)

    def test_wrong_product_bad_hash_and_wrong_reference_never_rank(self):
        self.save(product_status="wrong_product")
        self.assertIn("sai sản phẩm", self.evaluate()["candidates"][0]["reasons"][0])
        self.save()
        self.clip.write_bytes(b"different")
        result = self.evaluate()
        self.assertEqual(result["state"], "needs_review")
        self.assertFalse(result["suggested_keys"])
        self.config["refs"] = ["wrong"]
        self.save()
        self.assertEqual(self.evaluate()["candidates"][0]["state"], "rejected")

    def test_real_avi_truncation_and_no_approval(self):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-f", "lavfi", "-i",
                        "testsrc2=size=160x288:rate=16", "-frames:v", "65",
                        "-threads", "1", "-c:v", "mjpeg", str(self.clip)], check=True)
        self.save()
        self.selection["takes"][0]["use_first_frames"] = 50
        report = self.evaluate()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["suggested_keys"], [self.key])
        row, = report["candidates"]
        self.assertEqual(row["used"], 50)
        self.assertEqual(row["target"], 120)
        self.assertNotIn("star", row["metrics"])
        self.assertNotIn("reviewed", row)
        self.assertEqual(row["state"], "needs_review")
        self.selection["excluded"] = [dict(scene=1, key=self.key, sha256=checksum(self.clip),
                                           note="Lượt cũ đã loại")]
        self.assertFalse(self.evaluate()["combinations"])
        self.selection.pop("excluded")
        with self.assertRaises(ValueError):
            c.decode(self.clip, 65, 24, (160, 288), 50)
        self.clip.write_bytes(self.clip.read_bytes()[:320])
        self.save()
        self.assertFalse(self.evaluate()["combinations"])
