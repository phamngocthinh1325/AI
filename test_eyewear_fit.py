"""Geometry and rejection tests for the optional frontal eyewear fit."""
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image, ImageDraw

from eyewear_fit import fit


def glasses(fill=None, bridge=True):
    piece = Image.new("RGBA", (400, 150))
    pen = ImageDraw.Draw(piece)
    for x in (0, 222):
        pen.ellipse((x, 0, x + 177, 149), outline="#184595", width=10, fill=fill)
    if bridge:
        pen.arc((164, 48, 236, 103), 188, 352, fill="#184595", width=10)
    return piece


class EyewearFit(TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(Path(__file__).parent / "static/linh.png") as source:
            cls.base = source.convert("RGB")

    def test_transparent_lenses_align_on_portrait_without_mutating_inputs(self):
        glasses_image = glasses()
        original = self.base.tobytes(), glasses_image.tobytes()
        frame = fit(self.base, glasses_image)
        self.assertIsNotNone(frame)
        self.assertEqual((frame.mode, frame.size), ("RGB", (941, 1672)))
        self.assertEqual(original, (self.base.tobytes(), glasses_image.tobytes()))
        for eye in ((421, 430), (555, 422)):
            self.assertEqual(frame.getpixel(eye), self.base.getpixel(eye))
        self.assertEqual(frame.crop((0, 540, 941, 1672)).tobytes(),
                         self.base.crop((0, 540, 941, 1672)).tobytes())
        rgb = np.asarray(frame)
        y, x = np.nonzero((rgb[:, :, 2] > 125) & (rgb[:, :, 0] < 45))
        self.assertTrue(294 <= np.ptp(x) <= 304)
        self.assertLess(y[x > 510].mean(), y[x < 465].mean())
        self.assertAlmostEqual(np.ptp(x) / np.ptp(y), 400 / 150, delta=.32)

    def test_corrects_small_roll_but_rejects_steeply_tilted_view(self):
        piece = glasses()
        frame = fit(self.base, piece.rotate(5, Image.Resampling.BICUBIC, expand=True))
        self.assertIsNotNone(frame)
        rgb = np.asarray(frame)
        y, x = np.nonzero((rgb[:, :, 2] > 125) & (rgb[:, :, 0] < 45))
        self.assertAlmostEqual(y[x < 465].mean() - y[x > 510].mean(), 8., delta=2.)
        self.assertIsNone(fit(self.base, piece.rotate(20, expand=True)))

    def test_sunglasses_keep_original_colour(self):
        frame = fit(self.base, glasses("#352441"))
        self.assertIsNotNone(frame)
        for eye in ((421, 430), (555, 422)):
            self.assertEqual(frame.getpixel(eye), (53, 36, 65))

    def test_rejects_opaque_packaging_one_lens_or_missing_bridge(self):
        partial = glasses()
        ImageDraw.Draw(partial).rectangle((252, 0, 399, 149), fill=(0, 0, 0, 0))
        for piece in (Image.new("RGBA", (400, 150), "black"), glasses(bridge=False),
                      glasses("#ffffff"), partial, None, glasses().convert("RGB"),
                      glasses().resize((90, 30)), Image.new("RGBA", (400, 150))):
            with self.subTest(piece=piece):
                self.assertIsNone(fit(self.base, piece))
        self.assertIsNone(fit(self.base.resize((720, 1280)), glasses()))
