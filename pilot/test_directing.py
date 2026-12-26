"""Offline cue and approval fixtures. No model download or GPU."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from pilot import directing
from pilot.vieneu_worker import RATE, clock, wav


class DirectionTests(unittest.TestCase):
    def test_wan_frame_count(self):
        for seconds, fps, expected in ((4, 16, 65), (4, 24, 97), (3.44, 16, 57), (4.08, 16, 65)):
            self.assertEqual(directing.frames_for(seconds, fps), expected)
        for args in ((0,), (4, 0), (10, 16), (float("nan"),), (4, float("inf"))):
            with self.assertRaises(ValueError):
                directing.frames_for(*args)

    def test_no_touch_without_positive_annotation(self):
        scene = {"type": "detail", "framing": "close-up", "line": "Chi tiết vải."}
        for flag in (None, "true", False, True):
            scene["hand_near_seam"] = flag
            plan = directing._direction("star_shirt", scene, False)
            self.assertEqual(plan["contact"], flag is True)
            self.assertEqual("pinch" in plan["prompt"], flag is True)
            self.assertNotIn("star", directing._direction("shoes", scene, False)["prompt"])

    def test_warp_alignment_or_pause(self):
        audio = self.pcm()
        with patch.object(directing, "_guide", return_value=[0., 1.7, 3.0, 4.0]):
            info = directing._timing(audio, "A B C", "b", True)
        self.assertEqual(info["method"], "piper_dtw")
        # 1.7–2.0 lies in a silence, excluded even if the guide overlaps it.
        self.assertGreaterEqual(info["word_span"][0], 2.)
        self.assertTrue(2 <= info["peak"] < 3)
        with patch.object(directing, "_guide", side_effect=ImportError()):
            missing = directing._timing(audio, "A B C", "b", True)
        self.assertEqual(missing["confidence"], "low")
        self.assertEqual(missing["method"], "pcm_pause")
        self.assertIsNone(missing["word_span"])
        with self.assertRaises(ValueError):
            directing._timing(np.zeros(RATE), "A", "a", False)

    @staticmethod
    def pcm():
        data = .18 * np.sin(np.arange(RATE * 4) * 2 * np.pi * 220 / RATE)
        data[3*RATE//2:2*RATE] = 0.
        return data.astype("f4")

    def test_full_plan_matches_pcm_without_mutating_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            clip = (self.pcm() * 32767).astype("<i2").tobytes()
            rows, scenes = [], []
            lines = ["Có để ý ngôi sao vàng?", "Áo đỏ tay ngắn.", "Ngôi sao trên áo.", "Chọn áo hay váy?"]
            for idx, (line, framing) in enumerate(zip(lines, ["medium", "full", "close-up", "medium"]), 1):
                start, end = (idx-1) * 4, idx * 4
                wav(root / f"scene{idx}.wav", clip)
                image = root / f"{idx}.png"
                Image.new("RGB", (144, 256), (idx, 0, 0)).save(image)
                scenes.append(dict(id=idx, start=start, end=end, samples=4*RATE, line=line,
                                   keyframe=image.name, sha256=directing._digest(image),
                                   framing=framing, type="detail" if idx == 3 else "action"))
                rows.append(f"{idx}\n{clock(start*RATE)} --> {clock(end*RATE)}\n{line}\n\n")
            srt = root / "voice.srt"
            srt.write_text("".join(rows), encoding="utf-8")
            wav(root / "voice.wav", clip * 4)
            audio_hash = hashlib.sha256((root / "voice.wav").read_bytes()).hexdigest()
            meta = dict(duration=16, rate=RATE, scenes=scenes, voice="test", sha256=audio_hash)
            (root / "voice.json").write_text(json.dumps(meta), encoding="utf-8")
            Image.new("RGB", (144, 256), "white").save(root / "source.png")
            manifest = dict(mode="generative", state="awaiting_review", audio_sha256=audio_hash,
                            srt_sha256=directing._digest(srt), voice="test", scenes=scenes,
                            reference_sha256=directing._digest(root / "source.png"))
            trial = root / "trial.json"
            trial.write_text(json.dumps(manifest), encoding="utf-8")
            before = {f.name: directing._digest(f) for f in root.iterdir()}
            plans = directing.plan(root, use_guide=False)
            self.assertEqual(before, {f.name: directing._digest(f) for f in root.iterdir()})
            self.assertEqual([p["action"] for p in plans], ["glance", "step", "fabric", "question"])
            self.assertIn("planted", plans[1]["fallback_prompt"])
            self.assertNotIn("skirt", plans[3]["prompt"])
            for scene in plans:
                self.assertTrue(scene["start"] <= scene["onset"] < scene["peak"] <
                                scene["settle"] <= scene["end"])
                self.assertEqual(scene["confidence"], "low")
                self.assertNotIn("reviewed", scene)
            manifest["state"] = "blocked_logo"
            trial.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bị chặn"):
                directing.plan(root, use_guide=False)
            manifest["state"] = "awaiting_review"
            trial.write_text(json.dumps(manifest), encoding="utf-8")
            (root / "1.png").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "đã thay đổi"):
                directing.plan(root, use_guide=False)
