"""Regressions for portrait registration and detached hair motion."""
from unittest import TestCase

import numpy as np
from PIL import Image

import actor_layers
import scenes
from coupling import lock_motion
from motion import Action, Expression, Shot, wearer
from pilot.check_hair import evaluate
from prepare_models import ROOT


class HairTests(TestCase):
    def test_locks_follow_acceleration_and_settle(self):
        head = np.zeros((120, 3))
        torso = np.zeros((120, 6))
        carry = np.clip((np.arange(120)-10)*.015, 0., .48)
        lag = lock_motion(head, torso, carry)
        self.assertTrue((lag[:11] == 0.).all())
        self.assertLess(lag[13], -.005)
        self.assertGreater(lag[45], .005)
        self.assertLess(abs(lag[-1]), 1.e-6)
        np.testing.assert_allclose(lock_motion(head, torso, -carry), -lag)
        np.testing.assert_array_equal(lock_motion(head[:66], torso[:66], carry[:66]), lag[:66])
        torso[:,2] = carry
        self.assertGreater(lock_motion(head, torso, carry*0)[13], .005)

    def test_registered_hair_excludes_product_pixels(self):
        with Image.open(ROOT/"static/linh.png") as src:
            image = src.convert("RGB")
        shot = wearer(image, "top", "")
        changed = Image.new("L", image.size)
        region = (317,520,364,620)
        changed.paste(255, region)
        image.paste((0,255,0), region)
        clean, mask, layer = actor_layers._locks(image, Image.new("L", image.size,255),
                                                   changed, shot, "front")
        bounds, size, pixels = layer
        alpha = Image.frombytes("RGBa", size, pixels).getchannel("a")
        x,y,w,_ = shot.mouth
        off = round(x+w*bounds[0]), round(y+w*bounds[1])
        full = Image.new("L", image.size)
        full.paste(alpha, off)
        self.assertIsNone(full.crop(region).getbbox())
        self.assertEqual(clean.crop(region).tobytes(), image.crop(region).tobytes())
        # Native portrait coordinates. Only the central face is skin at
        # jaw height. The flyaways either side cross the neck below it.
        self.assertIsNone(full.crop((410,480,580,648)).getbbox())
        self.assertIsNotNone(full.crop((600,510,696,650)).getbbox())
        self.assertEqual(mask.getpixel((330,570)),255)

    def test_independent_tips_leave_face_and_room_unchanged(self):
        with Image.open(ROOT/"static/linh.png") as src:
            shot = wearer(src.convert("RGB"), "top", "")
        cam = scenes.Camera((540,960))
        self.addCleanup(cam.close)
        cam.load(shot, Action(2.,3.,.45,.51))
        self.assertTrue(cam.has_locks)

        def draw(lag):
            cam.program["lag"] = (0.,0.,lag,0.)
            cam.draw(.5, 0, .8, (0.,)*6, Expression())
            raw = cam.fbo.read(components=3, alignment=1)
            return np.frombuffer(raw,np.uint8).reshape(960,540,3)[::-1].astype(int)

        delta = np.abs(draw(.11)-draw(-.11))
        self.assertGreater(delta[315:398,164:228].max(), 10)
        self.assertEqual(delta[:,240:327].max(), 0)
        self.assertEqual(delta[:239].max(), 0)
        # At 540px, x=410 still intersects the outer backlit curl.
        self.assertEqual(delta[:,432:].max(), 0)
        self.assertFalse(cam.program["locksPass"].value)
        cam.load(Shot(shot.image))
        self.assertFalse(cam.has_locks)
        self.assertFalse(cam.program["registeredHead"].value)
        self.assertEqual(cam.program["lag"].value, (0.,)*4)

    def test_crown_and_room_under_rotation(self):
        for name, data in evaluate().items():
            with self.subTest(name=name):
                self.assertLess(data["changed"]/data["background"], .001)
                self.assertLess(data["under_80_pct"], 2.)
                self.assertAlmostEqual(data["median_follow"], 1., delta=.03)
                self.assertGreater(data["moving_actor"], 30000)

    def test_bend_integrity_and_checkpoint_mode(self):
        import os
        from pathlib import Path
        from unittest.mock import patch
        import checkpoints
        import hair_motion as hm
        self.addCleanup(checkpoints.versions.cache_clear)
        self.addCleanup(hm.weights.cache_clear)
        hm.weights.cache_clear()
        with patch.object(hm, "MODEL", Path(__file__)):
            with self.assertRaises(RuntimeError):
                hm.weights()
        self.assertFalse(hm.weights().flags.writeable)
        for name in ("legacy", "chain"):
            with patch.dict(os.environ, LINH_HAIR=name):
                checkpoints.versions.cache_clear()
                self.assertEqual(checkpoints.versions()["hair_chain"], name=="chain")

    def test_bend_is_causal_mirrored_and_settles(self):
        import hair_motion as hm
        t = np.arange(160)/30.
        head = np.zeros((len(t),3))
        torso = np.zeros((len(t),6))
        carry = np.zeros(len(t))
        np.testing.assert_array_equal(hm.offsets(head,torso,carry),0.)
        head[:,1] = .16*np.sin(np.minimum(t,1.)*np.pi)**2
        head[:,2] = .07*np.sin(np.minimum(t,1.)*np.pi)**2
        angles = hm.offsets(head,torso,carry)
        self.assertGreater(np.max(abs(angles[:,0]-angles[:,1])),.001)
        self.assertGreater(np.max(abs(angles[:,:,0]-angles[:,:,3])),.01)
        np.testing.assert_allclose(angles[60:],0.,atol=1.e-8)
        np.testing.assert_allclose(hm.offsets(-head,torso,carry),-angles[:,::-1],atol=1.e-8)
        np.testing.assert_allclose(hm.offsets(head[:19],torso[:19],carry[:19]),angles[:19])
        carry[28:]=3.
        self.assertLessEqual(abs(hm.offsets(head,torso,carry)).max(),.191)

    def test_bend_is_local_to_each_ribbon_and_reset_on_cut(self):
        with Image.open(ROOT/"static/linh.png") as src:
            shot = wearer(src.convert("RGB"),"top","")
        cam = scenes.Camera((540,960))
        self.addCleanup(cam.close)
        cam.load(shot)
        cam.program["chainBlend"] = 1.
        def draw(left, right):
            cam.program["bendLeft"] = (left,)*4
            cam.program["bendRight"] = (right,)*4
            cam.draw(.5,0,.8,(0.,)*6,Expression())
            raw = cam.fbo.read(components=3,alignment=1)
            return np.frombuffer(raw,np.uint8).reshape(960,540,3)[::-1].astype(int)
        still = draw(0.,0.)
        a = abs(draw(-.08,0.)-still)
        b = abs(draw(0.,.08)-still)
        self.assertGreater(a[314:403,:240].max(),10)
        self.assertGreater(b[314:403,327:].max(),10)
        self.assertEqual(a[:,240:].max(),0)
        self.assertEqual(b[:,:327].max(),0)
        self.assertEqual((a+b)[:235].max(),0)
        from dataclasses import replace
        cam.load(replace(shot,mouth=list(shot.mouth)))
        self.assertEqual(len(cam.cache),1)
        self.assertEqual(cam.program["chainBlend"].value,0.)
