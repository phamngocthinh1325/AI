"""End-to-end selection of calibrated clothing, eyewear and lift angles."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from filming import arrange
from garment_fit import fit
from test_direction import fixture, options
from test_eyewear_fit import glasses


def tee(w=280, h=320):
    piece = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(piece)
    draw.rectangle((w//5, 0, 4*w//5, h-1), fill="#d81429")
    draw.rectangle((0, h//10, w-1, h//3), fill="#d81429")
    x, y = w//2, h//2
    draw.ellipse((x-30, y-30, x+30, y+30), fill="#ffd541")
    return piece


def schedule(piece, group="top", title="Áo thun", policy="demonstrate"):
    image = Image.new("RGB", piece.size, "white")
    image.paste(piece, mask=piece.getchannel("A"))
    image.info["product_alpha"] = piece.getchannel("A")
    speech = SimpleNamespace(duration=12., cuts=[0., 3., 6., 9.],
                             words=[(3.7, 4.1, "thử")], captions=[])
    opt = options(product_interaction=policy) if policy else None
    return arrange([image], group, title, speech, (720, 1280), opt)


class Wardrobe(TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(Path(__file__).parent / "static/linh.png") as source:
            cls.base = source.convert("RGB")

    def test_logo_proportion_and_foreground(self):
        for w, h in [(236,300), (284,300), (350,336), (410,390)]:
            item = tee(w,h)
            frame = fit(self.base, item)
            self.assertIsNotNone(frame)
            area = np.asarray(frame.crop((290,835,670,1230))).astype("i4")
            r,g,b = area.transpose(2,0,1)
            y,x = np.where((r>185) & (g>115) & (r-b>115) & (g-b>85))
            self.assertAlmostEqual(np.ptp(x)/np.ptp(y), 1., delta=.026)
            for box in [(0,0,941,690), (0,1080,212,1300), (770,1090,920,1300), (0,1450,941,1672)]:
                self.assertEqual(self.base.crop(box).tobytes(), frame.crop(box).tobytes())

    def test_reject_missing_sleeve_hole_and_unsegmented_inputs(self):
        one = tee()
        ImageDraw.Draw(one).rectangle((0,0,54,319), fill=(0,0,0,0))
        hole = tee()
        ImageDraw.Draw(hole).rectangle((100,120,145,145), fill=(0,0,0,0))
        for item in (one, hole, None, tee().convert("RGB"), tee().resize((30,30)),
                     Image.new("RGBA", (300,300), "red"), Image.new("RGBA", (300,300))):
            self.assertIsNone(fit(self.base, item))
        self.assertIsNone(fit(self.base.resize((470,836)), tee()))

    def test_wear_and_adjust_share_a_fitted_photo(self):
        (shots,_), labels, _ = schedule(tee())
        self.assertEqual(labels, ["listen", "adjust", "photo", "portrait"])
        self.assertEqual(shots[1].interaction, "neckline")
        self.assertEqual(shots[1].source_id, id(shots[0].image))
        self.assertIs(shots[-1].image, shots[0].image)
        self.assertEqual(shots[0].image.tobytes(), fit(self.base, tee()).tobytes())

    def test_worn_to_product_cuts_avoid_double_exposure(self):
        from movie import _dissolve
        (shots,_), _, _ = schedule(tee())
        self.assertFalse(_dissolve(shots[1], shots[2]))
        self.assertFalse(_dissolve(shots[2], shots[3]))
        (standard,_), _, _ = schedule(tee(), policy=None)
        self.assertTrue(_dissolve(standard[0], standard[2]))

    def test_auto_never_returns_to_a_different_outfit(self):
        _, labels, _ = schedule(tee(), policy="auto")
        self.assertNotIn("table", labels)
        self.assertIn("photo", labels)
        self.assertEqual(labels[0], "listen")
        self.assertEqual(labels[-1], "portrait")

    def test_standard_and_incompatible_policies_skip_calibration(self):
        with patch("garment_fit.fit", side_effect=AssertionError("unexpected fit")):
            self.assertIn("listen", schedule(tee(), policy=None)[1])
            for policy in ("table", "none", "hold"):
                _, labels, _ = schedule(tee(), policy=policy)
                self.assertLessEqual(set(labels), {"table","photo"})

    def test_uncertain_shape_and_unsupported_design_use_photos(self):
        for im,title in [(tee(),"Áo dài tay"), (Image.new("RGBA",(300,300),"red"),"Áo")]:
            _, labels, warnings = schedule(im, title=title)
            self.assertLessEqual(set(labels), {"table","photo","detail"})
            self.assertTrue(any("tay ngắn" in note for note in warnings))

    def test_accessory_route_accepts_only_frontal_glasses(self):
        (shots,_), labels, _ = schedule(glasses(), "accessory", "Kính mắt")
        self.assertIn("listen", labels)
        self.assertEqual(shots[1].interaction, "ear")
        _, labels, warnings = schedule(Image.new("RGBA",(400,150),"blue"), "accessory", "Kính")
        self.assertNotIn("listen", labels)
        self.assertTrue(any("cầu kính" in note for note in warnings))


class PickupCuts(TestCase):
    @patch("direction.check_lift", return_value=.94)
    def test_extra_caption_before_return_never_replaces_motion_options(self, check):
        image, _ = fixture()
        for captions in ([], [(8.4,9., "chốt")]):
            for opt in (None, options(product_interaction="hold")):
                with self.subTest(captions=captions, opt=opt):
                    speech = SimpleNamespace(duration=10.2, cuts=[0.,3.4,6.8,10.2],
                                             words=[(3.85,4., "cầm")], captions=captions)
                    (shots,cuts),labels,_ = arrange([image], "tech", "Điện thoại Mint",
                                                     speech, (720,1280), opt)
                    self.assertEqual(8.4 in cuts, bool(captions))
                    self.assertEqual(labels.count("pickup"), 1)
                    lift = shots[labels.index("pickup")]
                    self.assertTrue(all(bool(s.direction) == bool(opt) for s in shots))
                    if opt:
                        self.assertTrue(lift.grasp["hold_only"])
                    else:
                        self.assertIsNone(lift.grasp)
