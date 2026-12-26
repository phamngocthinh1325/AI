"""CPU-only fixtures for the review gate and the FFmpeg pilot."""
from importlib.util import find_spec
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from checkpoints import checksum, write
from pilot import draft, offline, review, vieneu_worker as tts


class DraftTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.folder = self.base / "example"
        self.selection = dict(takes=[])
        engine = Mock()
        engine.list_preset_voices.return_value = [(0, "Test")]
        lengths = [165120, 192000, 195840, 172800]
        clips = [(np.sin(np.arange(n) * .08) * 10000).astype("<i2").tobytes() for n in lengths]
        with patch.object(tts, "render_line", side_effect=clips):
            voice = tts.pilot(engine, ["Thử một", "Thử hai", "Thử ba", "Thử bốn"], "Test", self.folder)
        self.selection["audio_sha256"] = voice["sha256"]
        Image.new("RGB", (144, 256), "white").save(self.folder / "source.png")
        self.plan = dict(mode="generative", state="awaiting_review", scenes=voice["scenes"],
                         voice="Test", audio_sha256=voice["sha256"],
                         srt_sha256=checksum(self.folder / "voice.srt"),
                         reference_sha256=checksum(self.folder / "source.png"))
        for scene in self.plan["scenes"]:
            i = scene["id"]
            still = self.folder / f"{i}.png"
            Image.new("RGB", (144, 256), (20*i, 30, 200)).save(still)
            scene.update(type="action", audio="voice-over", keyframe=still.name, sha256=checksum(still))
            self.selection["takes"].append(dict(approved_frame=scene["sha256"], reviewed=True))
        self.save_plan()

    def save_plan(self):
        path = self.folder / "trial.json"
        write(path, self.plan)
        self.selection["trial_sha256"] = checksum(path)

    def test_rounds_absolute_audio_boundaries(self):
        self.assertEqual(draft.boundaries(self.plan["scenes"]), [0, 103, 223, 346, 454])

    def test_display_breaks_preserve_original_words_and_cuts(self):
        scenes = self.plan["scenes"]
        cues = draft.phrases(scenes, [[1, 1.55], None, None, [1, 13.13]])
        self.assertEqual([c[0] for c in cues], [0, 1.55, 3.44, 7.44, 11.52, 13.13])
        self.assertEqual(" ".join(c[2] for c in cues), " ".join(s["line"] for s in scenes))
        for bad in ([[2, 1.55]], [[1, 3.60]], []):
            with self.assertRaises(ValueError):
                draft.phrases(scenes[:1], bad)

    def test_rejects_unreviewed_and_mutated_inputs(self):
        def reject(reason):
            with self.assertRaisesRegex(ValueError, reason):
                draft.reviewed_inputs(self.folder, self.selection)
        self.plan["state"] = "blocked_logo"
        self.save_plan()
        reject("chặn")
        self.plan["state"] = "awaiting_review"
        self.save_plan()
        take = self.selection["takes"][0]
        take["reviewed"] = False
        reject("chưa được kiểm tra")
        take.update(reviewed=True, key="../outside")
        reject("bộ nhớ đệm")
        (self.folder / "1.png").write_bytes(b"other")
        reject("ảnh đã đổi")
        (self.folder / "trial.json").write_bytes(b"other")
        reject("Bảng duyệt")

    def test_local_video_roundtrip(self):
        # Replace only the generative model with FFmpeg test patterns.
        (self.base / "cuda").mkdir()
        for item in (*offline.VIDEO, "cuda/sd-cli.exe"):
            (self.base / item).write_bytes(b"fixture")
        original_run = subprocess.run

        def generate(cmd, **kwargs):
            if cmd[0] != str(self.base / "cuda" / "sd-cli.exe"):
                return original_run(cmd, **kwargs)
            return original_run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                                 "-i", "testsrc2=size=160x288:rate=16", "-frames:v",
                                 cmd[cmd.index("--video-frames") + 1], "-c:v", "mjpeg",
                                 "-threads", "1", cmd[-1]], cwd=kwargs["cwd"], check=True)

        with patch.object(offline, "gpu", return_value={"free_vram_mb": 3900}), \
                patch.object(subprocess, "run", side_effect=generate):
            for idx, count in enumerate((57, 65, 65, 57), 1):
                take = self.selection["takes"][idx-1]
                clip, info, _ = offline.run("motion", [self.folder / f"{idx}.png"],
                                            "test", idx, (160, 288), count,
                                            take["approved_frame"], self.base, self.base / "cache")
                take.update(key=clip.stem, sha256=info["sha256"])
        self.selection["takes"][0]["use_first_frames"] = 39
        with self.assertRaisesRegex(ValueError, "quá ngắn"):
            draft.reviewed_inputs(self.folder, self.selection)
        self.selection["takes"][0]["use_first_frames"] = 40
        with patch.object(draft, "verify", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                # Check no publish after a failed output check, without a second encode.
                with patch.object(draft, "graph", return_value="nullsrc=duration=0.1:size=720x1280[v]"):
                    draft.assemble(self.folder, self.selection, self.base / "failed")
        self.assertFalse((self.base / "failed").exists())
        dest = self.folder / "draft"
        report = draft.assemble(self.folder, self.selection, dest)
        self.assertEqual(report["frames"], 454)
        self.assertEqual(report["used_frames"], [40, 65, 65, 57])
        self.assertLessEqual(report["av_ms"], 50)
        self.assertEqual(checksum(dest / "review.srt"), self.plan["srt_sha256"])
        voice = review.validate_audio(self.folder)
        self.assertIn("<video controls", review.video_preview(self.folder, voice))
        self.assertNotIn("<video controls", review.video_preview(self.folder, {"sha256": "changed"}))
        with self.assertRaises(FileExistsError):
            draft.assemble(self.folder, self.selection, dest)
        clip.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "không khớp"):
            draft.reviewed_inputs(self.folder, self.selection)


@unittest.skipUnless(find_spec("scipy"), "Optional offline shirt diagnostics")
class StarTests(unittest.TestCase):
    def test_missing_wrong_and_correct_print(self):
        from pilot import starcheck
        def shape(n):
            im = Image.new("RGB", (288, 512), "red")
            theta = np.arange(2*n) * np.pi / n - np.pi/2
            radii = np.tile([70, 28], n)
            points = list(zip(144 + np.cos(theta)*radii, 256 + np.sin(theta)*radii))
            ImageDraw.Draw(im).polygon(points, "gold")
            return np.asarray(im)
        ref = shape(5)
        result = starcheck.scan(ref, [ref, np.zeros_like(ref), shape(4), shape(6)])
        self.assertEqual(result["five_tips"], 1)
        self.assertEqual(result["detected"], 3)
        self.assertEqual(set(result["flagged_frames_0based"]), {1, 2, 3})
