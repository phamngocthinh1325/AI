"""Right-hand support in the live presenter and insert passes."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import direction
import phone_grip
import pickup
from filming import arrange
from scenes import Camera
from test_direction import fixture, options
from test_grasp_v3 import _sample
from test_pickup import silhouette
from test_product_transfer import parcel, upload


class HandheldPhone(unittest.TestCase):
    def test_reject_broken_rail_and_select_intact_uploaded_view(self):
        damaged = silhouette("phone")
        ImageDraw.Draw(damaged).rectangle((0, 191, 19, 238), fill=(0, 0, 0, 0))
        for image in (None, damaged, silhouette("case"), Image.new("RGBA", (200, 480), "red")):
            self.assertFalse(phone_grip.fit(image, "natural")["accepted"])
        _, speech = fixture()
        second = upload(parcel(184, 402))
        meta, selected, plan = direction.casting(
            options(product_interaction="hold"), damaged, "phone", [upload(damaged), second],
            speech, {}, [])
        self.assertTrue(plan["hold_only"])
        self.assertEqual(selected.size, (184, 402))
        self.assertEqual(meta["view_scores"][0], 0.)
        self.assertTrue(phone_grip.is_wrap(plan))

    def test_second_view_replaces_unusable_cover_on_both_host_shots(self):
        image, speech = fixture()
        cover = upload(parcel(399, 196))
        for matte in (None, Image.new("RGBA", (399, 196), "red")):
            with patch("filming.isolate", return_value=matte), patch("direction.check_lift", return_value=.96):
                (shots, _), labels, notes = arrange([cover, image], "tech", "Điện thoại Mint",
                                                   speech, (720, 1280), options())
            self.assertNotIn("palm", labels)
            self.assertEqual((labels[0], labels[-1]), ("handheld", "handheld"))
            self.assertFalse(any("Khó tách nền" in note for note in notes))
            self.assertIs(shots[0].overlay, shots[labels.index("pickup")].overlay)

    def test_auto_phone_and_manual_opt_out(self):
        image, speech = fixture()
        speech.words = [(1., 2., "Màu xanh")]
        self.assertTrue(phone_grip.is_wrap(direction.casting(
            options(), silhouette("phone"), "phone", [image], speech, {}, [])[2]))
        for policy in ("none", "table"):
            self.assertIsNone(direction.casting(options(product_interaction=policy),
                              silhouette("phone"), "phone", [image], speech, {}, [])[2])
        self.assertIn("rim", pickup.plan_grasp(silhouette("phone"), "phone"))

    def test_timing_is_bound_to_words_and_preserves_frame(self):
        for aspect in (1.73, 1.96, 2.08, 2.30):
            piece = Image.new("RGBA", (200, round(aspect*200)), "green")
            geo = pickup.geometry(piece, "phone")
            for level in ("low", "natural", "expressive"):
                plan = phone_grip.fit(piece, level)
                phone_grip.time_grip(plan, [(3.5, 3.7, "cầm"), (4.25, 4.6, "nghiêng,"),
                                            (4.9, 5., "viền")], 2., 6.)
                self.assertEqual(plan, json.loads(json.dumps(plan, allow_nan=False)))
                self.assertEqual(plan["phases"]["lift"], .375)
                self.assertEqual(plan["phases"]["rotate"], .57)
                poses = np.array([pickup.pose("phone", geo, u, plan)
                                  for u in np.linspace(0., 1., 121)])
                self.assertTrue(np.all(poses[:, 11:13] == 1.))
                self.assertTrue((np.ptp(poses[:, 13:], axis=0) > .4).all())
                self.assertLess(abs(np.diff(poses[:, 6], n=2)).max(), .006)
                x, y, w, h, pivot, yaw, roll = poses[:, :7].T
                self.assertTrue(np.allclose(h/w, aspect))
                self.assertTrue((roll < 0.).all())
                for sign in (-1, 1):
                    px = w*.5*sign
                    d = 1.-px*np.sin(yaw)/2100.
                    for side in (-1, 1):
                        py = h*.5*side
                        tx = x+(px*np.cos(yaw)*np.cos(roll)-py*np.sin(roll))/d
                        ty = y+(py*np.cos(roll)+px*np.cos(yaw)*np.sin(roll))/d
                        self.assertTrue(((tx > 4) & (tx < 716) & (ty > 45) & (ty < 1020)).all())
                steady = pickup.pose("phone", geo, .73, dict(plan, hold_only=True))
                self.assertLess(abs(steady[5]), .025)

    def test_brief_emphasis_comes_from_voice_and_settles(self):
        _, speech = fixture()
        speech.samples[:] = 0.
        plan = phone_grip.fit(silhouette("phone"), "natural")
        speech.samples[3*speech.rate:3*speech.rate+120] = .18
        phone_grip.time_grip(plan, [(3., 3.2, "xanh")], 2., 6., speech)
        self.assertEqual(plan["accents"], [[1., 1.]])
        silent = dict(plan, accents=[])
        for t in (0., .5, 1.):
            self.assertEqual(phone_grip.pose((225., 450., .5), t, plan),
                             phone_grip.pose((225., 450., .5), t, silent))
        self.assertLess(phone_grip.pose((225., 450., .5), .25, plan)[1],
                        phone_grip.pose((225., 450., .5), .25, silent)[1])

    def test_shared_attachment_and_fallback(self):
        image, speech = fixture()
        (shots, _), labels, _ = arrange([image], "tech", "Điện thoại Mint",
                                       speech, (720, 1280), options())
        self.assertEqual(labels[0], "handheld")
        self.assertEqual(labels[-1], "handheld")
        insert = shots[labels.index("pickup")]
        self.assertIs(shots[0].overlay, insert.overlay)
        self.assertIs(shots[-1].grasp, insert.grasp)
        with patch("phone_grip.atlas", side_effect=OSError("missing")):
            (shots, _), labels, warnings = arrange([image], "tech", "Điện thoại Mint",
                                                  speech, (720, 1280), options())
        self.assertNotIn("handheld", labels)
        self.assertNotIn("pickup", labels)
        self.assertFalse(any(s.grasp for s in shots))
        self.assertTrue(any("kẹp" in w for w in warnings))

    def test_gl_five_contacts_clear_centre_and_missing_thumb(self):
        cam = Camera((720, 1280))
        self.addCleanup(cam.close)
        piece = silhouette("phone")
        plan = phone_grip.fit(piece, "expressive")
        phone_grip.time_grip(plan, [], 2., 6.)
        shot = replace(pickup.shot_for(piece, "phone", plan), grasp=plan)
        cam.load(shot)
        for wide in (True, False):
            item = pickup.Pickup(cam, replace(shot, gesture=12 if wide else 0))
            for u in np.linspace(-.41 if wide else 0., 1.4 if wide else 1., 43):
                stats = item.draw(2.+4.*u if wide else u)
                self.assertGreater(stats[3], .94)
                tr = phone_grip.pose(item.geo, u, plan, wide=wide)
                yy, xx = np.mgrid[0:5, 0:5]
                heights = np.array([1.30, 1., .72, .50, 1.03])
                x = np.where(yy == 4, 1., 0.)+np.where(yy == 4, 1., -1.)*(.02+.01*xx)
                y = 1.-heights[yy]*tr[2]/tr[3]
                pads = _sample(item.rig.buffer, tr, x, y, 4)
                self.assertGreater((pads[:, :, 3] > 140).mean(axis=1).min(), .59)
                clear = _sample(cam.fbo, tr, .18+xx*.16, .17+.14*yy, 3)
                self.assertGreater(clear[:, :, 1].min(), 222)
            # Simulate only the thumb disappearing, without removing the
            # fingers on the opposite rail or the rear palm.
            data = np.frombuffer(item.rig.skin.read(), np.uint8).copy()
            w, h = item.rig.skin.size
            data.reshape(h, w, 4)[:h//2, int(w*.59):, 3] = 0
            item.rig.skin.write(data.tobytes())
            item.rig.skin.build_mipmaps()
            with self.assertRaisesRegex(ValueError, "Ngón tay"):
                item.draw(4. if wide else .5)


if __name__ == "__main__":
    unittest.main()
