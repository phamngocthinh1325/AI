"""Local action and side tests. No external image service or customer data."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import phone_cues


def screen():
    im = Image.new("RGB", (300, 600), "white")
    pen = ImageDraw.Draw(im)
    pen.rounded_rectangle((0, 0, 299, 599), 36, fill="#102862", outline="#141422", width=13)
    pen.rounded_rectangle((104, 20, 196, 36), 8, fill="#131122")
    pen.text((150, 138), "09:41", anchor="mm", font=ImageFont.load_default(60), fill="white")
    pen.rounded_rectangle((35, 308, 265, 380), 16, fill="#E8ECFA")
    pen.text((150, 344), "Message", anchor="mm", font=ImageFont.load_default(30), fill="#193552")
    pen.rounded_rectangle((100, 574, 200, 580), 3, fill="white")
    return im


class PhoneCues(TestCase):
    def test_verb_time_and_variants(self):
        for action, phrase in (
                ("swipe", "Vuốt nhẹ màn hình."),
                ("swipe", "vuot tu duoi len"),
                ("transfer", "Đổi tay!"),
                ("transfer", "chuyen dien thoai tu tay phai sang tay trai"),
                ("ear", "Áp máy vào tai nghe thử"),
                ("ear", "đưa điện thoại lên tai"),
                ("ear", "nang chiec may nay len gan tai")):
            words = [(1., 1.15, "Mình")]
            words += [(1.4+i*.2, 1.6+i*.2, token) for i, token in enumerate(phrase.split())]
            with self.subTest(phrase=phrase):
                self.assertEqual(phone_cues.request(SimpleNamespace(words=words)), (action, 1.4))

    def test_no_negated_vague_or_disconnected_commands(self):
        for phrase in ("Gọi điện cho bạn.", "Cầm tay", "Đừng vuốt màn hình.",
                       "Không cần phải đổi tay", "chua dua len tai", "vuốt tóc",
                       "Đặt tai nghe lên bàn", "màn hình sáng", "Nghe thử"):
            with self.subTest(phrase=phrase):
                self.assertEqual(phone_cues.request(SimpleNamespace(captions=[(3., 5., phrase)])),
                                 ("", 0.))
        self.assertEqual(phone_cues.request(SimpleNamespace(words=[(1., 1.2, "đổi"), (3., 3.2, "tay")])),
                         ("", 0.))

    def test_first_supported_phrase_and_srt_fallback(self):
        speech = SimpleNamespace(words=[], captions=[(1., 2., "Không đổi tay."),
                                 (2.1, 3.1, "Mình vuốt"), (3.2, 3.7, "màn hình."),
                                 (4., 6., "Áp điện thoại vào tai.")])
        self.assertEqual(phone_cues.request(speech), ("swipe", 2.6))
        speech.words = [(1.8, 2., "đổi"), (2., 2.1, "tay")]
        self.assertEqual(phone_cues.request(speech), ("transfer", 1.8))

    def test_missing_and_ambiguous_views(self):
        self.assertEqual(phone_cues.side(None), "unknown")
        self.assertEqual(phone_cues.side(Image.new("RGBA", (256, 503))), "unknown")
        with patch("phone_cues._text_features", side_effect=OSError("missing")):
            self.assertEqual(phone_cues.side(screen()), "unknown")
        with patch("phone_cues._text_features", return_value=np.ones((6, 512))), \
                patch("products.recognizer") as rec:
            rec.return_value.features.return_value = np.ones(512)
            self.assertEqual(phone_cues.side(screen()), "unknown")
            rec.return_value.features.assert_called_once()

    def test_local_clip_single_views(self):
        import products
        if not all((products.MODELS/f).is_file() for f in ("image.onnx", "text.onnx", "tokenizer.json")):
            self.skipTest("Local CLIP weights unavailable")
        self.assertEqual(phone_cues.side(screen()), "front")
        with Image.open(Path(products.__file__).parent/"assets"/"mint.png") as image:
            self.assertEqual(phone_cues.side(image.convert("RGBA")), "back")
        self.assertEqual(phone_cues.side(Image.new("RGB", (256, 503), "blue")), "unknown")
