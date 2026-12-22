"""Local regression tests for upload and job recovery."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import subprocess
from movie import work_files
import time
from pathlib import Path
from unittest.mock import Mock
import threading
import unittest
from unittest.mock import patch

from PIL import Image
import ai


def photo(kind="PNG", color="teal"):
    buf = BytesIO()
    Image.new("RGB", (128, 160), color).save(buf, kind)
    return buf.getvalue()


class Upload(unittest.TestCase):
    def setUp(self):
        for key, value in dict(jobs={}, requests_by_token={}, capacity=threading.BoundedSemaphore(3)).items():
            self.enterContext(patch.object(ai, key, value))
        self.submit = self.enterContext(patch.object(ai.pool, "submit"))

    def post(self, data=None, mime="image/png", token="", **extra):
        headers = {"X-Linh-Studio": "1", "Idempotency-Key": token}
        file = (BytesIO(photo() if data is None else data), "mẫu.png", mime)
        with ai.app.test_client() as client:
            response = client.post("/api/create", headers=headers, data=dict(images=file, **extra))
            response.request.environ["wsgi.input"].close()
            return response

    def test_real_formats_detached_from_request(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            result = self.post(photo(fmt), "image/" + fmt.lower(), name="Túi", notes="Hai ngăn")
            self.assertEqual(result.status_code, 202)
            _, key, images, opts = self.submit.call_args.args
            self.assertEqual(result.json["id"], key)
            self.assertEqual((opts["name"], opts["notes"]), ("Túi", "Hai ngăn"))
            self.assertEqual(images[0].getpixel((1, 1))[1], 128)

    def test_bad_uploads_do_not_consume_capacity(self):
        for r in [self.post(b""), self.post(b"<svg/>"), self.post(photo()[:73]),
                  self.post(mime="image/jpeg"), self.post(sample="headphones"),
                  self.post(photo("GIF"))]:
            self.assertEqual(r.status_code, 400)
            self.assertIn("error", r.json)
        self.assertEqual(self.post(b"x" * (10*1024**2+1)).status_code, 413)
        self.submit.assert_not_called()
        self.assertEqual(self.post(mime="application/octet-stream").status_code, 202)

    def test_error_statuses_and_missing_fields(self):
        client = ai.app.test_client()
        for r, code in [(client.post("/api/create"), 403),
                        (client.post("/api/create", headers={"X-Linh-Studio":"1"}), 400),
                        (client.post("/api/create", headers={"X-Linh-Studio":"1"}, json={}), 415)]:
            self.assertEqual(r.status_code, code)
            self.assertTrue(r.is_json)
        self.assertEqual(self.post().status_code, 202)

    def test_same_key_concurrent_then_modified_payload(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.post(token="same-job-123"), range(4)))
        self.assertEqual({r.status_code for r in results}, {202})
        self.assertEqual(len({r.json["id"] for r in results}), 1)
        self.assertEqual(self.post(token="same-job-123", notes="Khác").status_code, 409)
        self.assertEqual(self.post(photo(color="red"), token="same-job-123").status_code, 409)
        self.submit.assert_called_once()

    def test_full_queue_and_replay(self):
        first = self.post(token="one-upload")
        self.post()
        self.post()
        self.assertEqual(self.post().status_code, 429)
        self.assertEqual(self.post(token="one-upload").json, first.json)
        self.assertEqual(self.submit.call_count, 3)

    def test_pool_failure_and_retry(self):
        self.submit.side_effect = RuntimeError("shutdown")
        with self.assertLogs(ai.app.logger, "ERROR"):
            self.assertEqual(self.post(token="retry-123").status_code, 503)
        self.assertFalse(ai.jobs or ai.requests_by_token)
        self.submit.side_effect = None
        self.assertEqual(self.post(token="retry-123").status_code, 202)

    def test_ram_exhausted(self):
        with patch("ai.read_image", side_effect=MemoryError()):
            self.assertEqual(self.post().status_code, 507)
        self.assertEqual(self.post().status_code, 202)


class Recovery(unittest.TestCase):
    def test_timeout_limited_to_two_reads(self):
        from quality import probe
        with patch("runtime_support.time.sleep") as sleep, patch(
                "quality.subprocess.run", side_effect=subprocess.TimeoutExpired("ffprobe", 15)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                probe("check.mp4")
            self.assertEqual(run.call_count, 2)
            sleep.assert_called_once_with(.25)
            self.assertEqual(run.call_args.kwargs["timeout"], 15)

    def test_no_retry_on_invalid_streams(self):
        from quality import probe
        with patch("quality.subprocess.run", return_value=Mock(
                returncode=0, stdout=b'{"streams":[{"codec_type":"video"}]}')) as run:
            with self.assertRaisesRegex(RuntimeError, "luồng tiếng"):
                probe("check.mp4")
            run.assert_called_once()

    def test_stuck_encoder_killed(self):
        from runtime_support import encoder_guard
        proc = Mock()
        proc.poll.return_value = None
        proc.kill.side_effect = lambda: setattr(proc.poll, "return_value", -1)
        with self.assertRaises(TimeoutError):
            with encoder_guard(proc, seconds=.04) as heartbeat:
                heartbeat()
                time.sleep(.2)
        proc.kill.assert_called_once()

    def test_no_retry_for_permanent_permission_error(self):
        from runtime_support import retry_io
        operation = Mock(side_effect=PermissionError("read only"))
        with self.assertRaises(PermissionError):
            retry_io(operation)
        operation.assert_called_once()

    def test_worker_releases_slot_on_timeout_memory_and_missing_output(self):
        with work_files(Path.cwd()) as folder, patch.object(ai, "OUTPUT", Path(folder)), \
                patch.object(ai, "jobs", {}), patch.object(ai, "capacity", threading.BoundedSemaphore(1)), \
                patch("ai.render") as render, self.assertLogs(ai.app.logger, "ERROR"):
            for error, expected in [(MemoryError(), "bộ nhớ"), (TimeoutError(), "thời gian"),
                                    (None, "Thiếu video")]:
                self.assertTrue(ai.capacity.acquire(blocking=False))
                render.side_effect = error
                render.return_value = 1.0
                ai.produce("a"*32, [], ai.options({"sample": "headphones"}))
                job = ai.jobs["a"*32]
                self.assertEqual(job["state"], "error")
                self.assertIn(expected, job["message"])
            self.assertFalse(list(Path(folder).iterdir()))

    def test_failed_gl_context_and_cleanup_isolated(self):
        from movie import local_frames
        with patch("movie.Camera", side_effect=RuntimeError("OpenGL unavailable")):
            with self.assertRaisesRegex(RuntimeError, "OpenGL"):
                next(local_frames([], None, None, lambda *a: None, plan=([], [0.])))
        with work_files(Path.cwd()) as folder:
            with work_files(Path(folder)) as first:
                (first/"voice.wav").write_bytes(b"first")
                with self.assertRaises(RuntimeError):
                    with work_files(Path(folder)) as other:
                        (other/"voice.wav").write_bytes(b"second")
                        raise RuntimeError("cancel")
                self.assertFalse(other.exists())
                self.assertEqual((first/"voice.wav").read_bytes(), b"first")
            self.assertFalse(first.exists())

    def test_queue_limit_validation(self):
        with patch.dict("os.environ", LINH_MAX_JOBS="1"):
            self.assertEqual(ai.job_limit(), 1)
        with patch.dict("os.environ", LINH_MAX_JOBS="99"):
            with self.assertRaises(ValueError):
                ai.job_limit()


class VietnameseSpeech(unittest.TestCase):
    def test_units_and_currency_keep_source_tokens(self):
        from vietnamese import pronunciation
        from speech import narrate
        line = "Giá 1.290.000đ, nặng 0,5 kg."
        self.assertEqual(pronunciation(line), [
            "Giá", "một triệu hai trăm chín mươi nghìn đồng,", "nặng", "không phẩy năm", "ki lô gam."])
        self.assertEqual(pronunciation("USB-C 256GB 5G"), ["u ét bê xê", "hai trăm năm mươi sáu ghi ga bai", "5G"])
        speech = narrate([line])
        self.assertEqual([w for a,b,w in speech.words], line.split())
        self.assertGreater(speech.words[1][1] - speech.words[1][0], .65)
        self.assertTrue(all(a < b for a,b,_ in speech.words))
        self.assertIn("1.290.000đ", speech.srt())

    def test_review_budget_and_price_priority(self):
        from products import make_review
        notes = "Có hai ngăn. Có hai ngăn. Quai dài 65 cm."
        opts = ai.options({"price":"1290000","target_seconds":"15"})
        _, lines, _ = make_review([], name="Túi xách", notes=notes, price=opts["price"], seconds=opts["seconds"])
        self.assertEqual(lines.count("Có hai ngăn."), 1)
        self.assertEqual(lines.count("Giá của mẫu này là 1.290.000 đồng."), 1)
        self.assertTrue(lines[-1].endswith("?"))
        self.assertEqual(make_review([], name="Túi xách", script="Lời riêng.", price="10000")[1], ["Lời riêng."])
        for values in ({"price":"-9"}, {"price":"3.2"}, {"target_seconds":"2"}):
            with self.assertRaises(ValueError):
                ai.options(values)

    def test_no_price_or_background_color_invented(self):
        from products import make_review
        _, lines, _ = make_review([Image.new("RGB", (240, 240), "white")], name="Tai nghe chụp tai")
        self.assertNotIn("đồng.", " ".join(lines))
        self.assertNotIn("trắng", " ".join(lines))

    def test_no_flashing_two_word_tail(self):
        from speech import caption_cues
        line = "Chụp tai có đường viền màu vàng."
        groups = list(caption_cues(line, 0., 1.4, [.2,.4,.6,.8,1.,1.2]))
        self.assertEqual(" ".join(c[2] for c in groups), line)
        self.assertGreaterEqual(min(b-a for a,b,_ in groups), .59)

    def test_short_audio_against_long_template(self):
        import numpy as np
        from timed import warp
        path = warp(np.ones(22050*27), np.ones(1200), 22050)
        self.assertTrue(np.all(np.isfinite(path)))
