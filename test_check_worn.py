"""Synthetic controls for the red-shirt pilot diagnostic, independent of output/."""
import importlib.util
import json
import math
import unittest

import numpy as np
from PIL import Image, ImageDraw

if importlib.util.find_spec("scipy"):
    from pilot.check_worn import scan


def shirt(*, flat=False, width=150, shift=0, red=(224, 39, 55), mark=44, offset=0):
    frame = Image.new("RGB", (320, 480), "#ececec" if flat else "#323442")
    draw = ImageDraw.Draw(frame)
    x = 160 + shift
    draw.rectangle((x-width//2, 90, x+width//2, 362), fill=red)
    if flat:
        draw.rectangle((x-126, 100, x+126, 190), fill=red)
    points = []
    for i in range(10):
        angle = math.pi*i/5
        radius = mark if i % 2 == 0 else mark*.385
        points.append((x+offset + round(radius*math.sin(angle)),
                       228 - round(radius*math.cos(angle))))
    draw.polygon(points, fill=(245, 193, 56))
    return np.array(frame)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Pilot QA needs scipy")
class WornCheck(unittest.TestCase):
    def setUp(self):
        self.source = shirt(flat=True)

    def test_cut_does_not_mask_missing_logo_or_count_as_jitter(self):
        frames = [shirt(),shirt(shift=1),shirt(shift=2),shirt(shift=25)]
        cuts = [0, .1, 4/30]
        result = scan(self.source,frames,cuts,details=True)
        self.assertTrue(result["passed"],result["flags"])
        self.assertEqual(result["five_tips"],4)
        self.assertEqual(result["center_acceleration"],[0.,0.])
        self.assertNotIn("center_step",result["rows"][3])
        self.assertEqual([section["frames"] for section in result["scenes"]],[3,1])
        json.dumps(result,allow_nan=False)
        frames[-1] = np.zeros_like(self.source)
        failed = scan(self.source,frames,cuts)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["flagged_frames_0based"],{3:["missing_or_occluded"]})

    def test_detect_flat_cutaway_size_and_color_change(self):
        result = scan(self.source,[self.source,shirt(mark=32),shirt(red=(155,30,40)),
                                   shirt(offset=18),shirt(shift=24)])
        rows = result["flagged_frames_0based"]
        self.assertIn("flat_packshot",rows[0])
        self.assertIn("print_proportion",rows[1])
        self.assertIn("color",rows[2])
        self.assertIn("flicker",rows[2])
        self.assertIn("off_center",rows[3])
        self.assertIn("jump",result["flags"])

    def test_cream_fabric_near_sleeves_prompts_review(self):
        frame = shirt()
        frame[166:204,63:84] = (219,209,196)
        frame[166:204,237:258] = (219,209,196)
        result = scan(self.source,[frame])
        self.assertIn("possible_cream_or_occlusion",result["flags"])

    def test_reject_unknown_reference_invalid_timeline_and_empty_video(self):
        with self.assertRaises(ValueError):
            scan(np.zeros_like(self.source),[shirt()])
        with self.assertRaises(ValueError):
            scan(self.source,[])
        for cuts in ([.1,0],[0,.05],[-1],[math.nan]):
            with self.assertRaises(ValueError):
                scan(self.source,[shirt()],cuts)
        with self.assertRaises(ValueError):
            scan(self.source,[shirt()],fps=0)
