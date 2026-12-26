"""Functional tests of the pilot boundary, no downloads or real GPU required."""
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from pilot import offline, review, vieneu_worker
import json


class TrialTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.ref = self.folder / "still.png"
        Image.new("RGB", (144, 256), "red").save(self.ref)
        self.approved = offline.checksum(self.ref)

    def test_approval_must_match_current_pixels(self):
        def args():
            return offline.build("motion", [self.ref], "turn", 7, (288, 512), 65, self.approved)
        self.assertIn("vid_gen", args())
        Image.new("RGB", (144, 256), "blue").save(self.ref)
        with self.assertRaises(ValueError):
            args()

    def test_rejects_unapproved_invalid_or_external_requests(self):
        for frames, digest, prompt in ((65, "", "walk"), (64, self.approved, "turn"),
                                       (65, self.approved, "<lora:external:1>")):
            with self.assertRaises(ValueError):
                offline.build("motion", [self.ref], prompt, 7, (288, 512), frames, digest)

    @patch.object(offline, "gpu", return_value={"free_vram_mb": 3900})
    @patch.object(offline, "check_ram")
    def test_cache_and_failed_candidate(self, ram, gpu):
        (self.folder / "cuda").mkdir()
        for item in (*offline.IMAGE, "cuda/sd-cli.exe"):
            (self.folder / item).write_bytes(b"test")
        cache = self.folder / "cache"

        def invoke(seed):
            return offline.run("still", [self.ref], "wear", seed, (144, 256), 0,
                               None, self.folder, cache)

        def render(cmd, **kw):
            self.assertFalse(kw["shell"])
            path = kw["cwd"] / cmd[-1]
            Image.new("RGB", (144, 256), "green").save(path)

        with patch.object(subprocess, "run", side_effect=render) as proc:
            result, meta, hit = invoke(44)
            self.assertFalse(hit)
            self.assertEqual(meta["state"], "awaiting_review")
            self.assertTrue(invoke(44)[2])
            result.write_bytes(b"corrupt")
            self.assertFalse(invoke(44)[2])
            self.assertFalse(invoke(45)[2])
            self.assertEqual(proc.call_count, 3)
            proc.side_effect = subprocess.TimeoutExpired("sd-cli", 10)
            with self.assertRaises(subprocess.TimeoutExpired):
                invoke(46)
            self.assertEqual(len(list(cache.glob("*.json"))), 2)
            gpu.return_value = {"free_vram_mb": 200}
            with self.assertRaises(RuntimeError):
                invoke(47)
            self.assertTrue(invoke(45)[2])

    def test_reference_swapped_before_model_start(self):
        (self.folder / "cuda").mkdir()
        for item in (*offline.VIDEO, "cuda/sd-cli.exe"):
            (self.folder / item).write_bytes(b"test")

        def invoke():
            return offline.run("motion", [self.ref], "turn", 3, (288, 512), 5,
                               self.approved, self.folder, self.folder / "motion")

        def replace_image():
            Image.new("RGB", (144, 256), "blue").save(self.ref)
            return {"free_vram_mb": 3900}

        with patch.object(subprocess, "run") as cli, patch.object(offline, "check_ram"):
            with patch.object(offline, "checksum", side_effect=[self.approved, "other"]):
                with self.assertRaisesRegex(ValueError, "sau khi duyệt"):
                    invoke()
            with patch.object(offline, "gpu", return_value={}):
                with self.assertRaisesRegex(RuntimeError, "nvidia-smi"):
                    invoke()
            with patch.object(offline, "gpu", side_effect=replace_image):
                with self.assertRaisesRegex(ValueError, "trước khi dựng"):
                    invoke()
            cli.assert_not_called()

    def test_cache_directories_share_one_model_lock(self):
        (self.folder / "cuda").mkdir()
        for item in (*offline.IMAGE, "cuda/sd-cli.exe"):
            (self.folder / item).write_bytes(b"test")
        with offline.gpu_slot(self.folder / "pilot.lock"):
            with self.assertRaisesRegex(RuntimeError, "Đang có lượt"):
                offline.run("still", [self.ref], "wear", 3, (144, 256), 0,
                            None, self.folder, self.folder / "other-cache")

    def test_decoded_frame_count(self):
        path = self.folder / "sample.avi"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc2=s=144x256:r=16", "-frames:v", "5", "-c:v", "mjpeg",
                        str(path)], check=True)
        offline.verify_clip(path, 5, (144, 256))
        with self.assertRaises(ValueError):
            offline.verify_clip(path, 6, (144, 256))

    def test_review_rejects_wrong_times_and_swapped_recordings(self):
        out = self.folder / "audio"
        voice = "Giọng thử"
        model = unittest.mock.Mock()
        model.list_preset_voices.return_value = [(1, voice)]
        clips = [bytes([i, 0]) * (4 * vieneu_worker.RATE) for i in range(1, 5)]
        with patch.object(vieneu_worker, "render_line", side_effect=clips):
            meta = vieneu_worker.pilot(model, list("ABCD"), voice, out)
        self.assertEqual(review.validate_audio(out), meta)
        (out / "scene2.wav").write_bytes((out / "scene3.wav").read_bytes())
        with self.assertRaisesRegex(ValueError, "cảnh 2"):
            review.validate_audio(out)
        vieneu_worker.wav(out / "scene2.wav", clips[1])
        meta["scenes"][0]["end"] = 365
        (out / "voice.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cảnh 1"):
            review.validate_audio(out)
        meta["scenes"][0]["end"] = 4
        (out / "voice.json").write_text(json.dumps(meta), encoding="utf-8")
        (out / "voice.srt").write_text("1\nwrong\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Phụ đề"):
            review.validate_audio(out)
