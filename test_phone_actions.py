"""Regression for the offline telephone timing head and GL contact constraints."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json

import numpy as np

import direction
import filming
import phone_actions as actions
import phone_cues
import phone_grip
import phone_reach
import pickup
from scenes import Camera
from test_direction import fixture, options
from test_grasp_v3 import _sample
from test_pickup import silhouette


def cue(text, at=4., duration=10.):
    return SimpleNamespace(words=[(at, at+.9, text)], duration=duration)


class PhoneActions(TestCase):
    def test_finger_head_and_progress_isolation(self):
        p = phone_reach
        original = p.read(p.ASSET)
        shared = p.read(p.SHARED, p.SHARED_SHA256)
        tuned = p.read(p.FINGERS, p.FINGER_SHA256)
        np.testing.assert_array_equal(original[:, 2:], shared[:, 2:])
        np.testing.assert_array_equal(shared[:, :2], tuned[:, :2])
        self.assertTrue(np.all(np.max(abs(shared[:, 2:]-tuned[:, 2:]), axis=0) > 0))
        for t in np.linspace(0., 1., 101):
            np.testing.assert_allclose(actions.reach(t), p.basis(t) @ tuned, atol=1.e-12)
        self.assertEqual(actions.reach(1.), (1., 1., 0., 0., 0., 0.))

    def test_action_uses_only_the_corresponding_uploaded_side(self):
        case, screen = silhouette("phone"), silhouette("phone")
        views = [(piece, phone_grip.fit(piece, "natural")) for piece in (case, screen)]
        with patch("phone_cues.side", side_effect=lambda img: "front" if img is screen else "back"):
            notes = []
            self.assertIsNone(actions.choose(views[:1], cue("Vuốt lên"), notes))
            self.assertIn("màn hình", notes[0])
            piece, plan = actions.choose(views, cue("Vuốt màn hình sang trái"), [])
            self.assertIs(piece, screen)
            self.assertEqual(plan["event"]["vector"], [-1, 0])
            self.assertEqual(plan["event"]["view"], 1)
            self.assertEqual(plan["event"]["model"], phone_reach.FINGER_SHA256)
            self.assertIs(actions.choose(views, cue("Đưa máy lên tai"), [])[0], case)
        for text in ("Đưa máy lên tai trái", "Chuyển từ tay trái sang tay phải"):
            notes = []
            self.assertIsNone(actions.choose(views, cue(text), notes))
            self.assertTrue(notes)
        self.assertIsNone(actions.choose(views, cue("Đổi tay", .3), []))
        with patch("phone_actions.surfaces", side_effect=ValueError):
            self.assertIsNone(actions.choose(views, cue("Đổi tay"), []))

    def test_hold_and_table_override_action(self):
        im, speech = fixture()
        speech.words = [(4., 4.5, "Đổi tay")]
        for policy in ("hold", "table", "none"):
            with patch("phone_actions.choose", side_effect=AssertionError):
                meta, _, plan = direction.casting(options(product_interaction=policy),
                    silhouette("phone"), "phone", [im], speech, {}, [])
                self.assertNotIn("event", plan or {})
                self.assertNotIn("phone_action", meta)

    def test_two_hands_share_a_loaded_interval(self):
        for t in np.linspace(-1., 1.6, 262):
            old, new = actions.hands(t)
            self.assertGreaterEqual(max(old[0], new[0]), .99999)
            if .06 < t < .42:
                self.assertEqual((old[0], new[0]), (1., 1.))
        self.assertEqual(actions.hands(-1.)[1][0], 0.)
        self.assertEqual(actions.hands(1.6)[0][0], 0.)

    def test_stroke_stays_on_glass_and_releases(self):
        for words, vector in (("Vuốt màn hình từ trái sang phải", [1, 0]),
                              ("Vuốt màn hình xuống", [0, 1]),
                              ("Vuốt từ phải sang trái", [-1, 0]),
                              ("Vuốt nhẹ lên", [0, -1])):
            axis = phone_cues.axis(cue(words), 4.)
            self.assertEqual(axis, vector)
            points = np.array([actions.swipe(t, axis)[:3] for t in np.linspace(.12, .79, 40)])
            self.assertTrue(((points[:, :2] > .14) & (points[:, :2] < .86)).all())
            self.assertLess(abs(points[:, 2]).max(), 1.e-6)
            self.assertTrue((np.diff(points[:, :2] @ vector) >= 0).all())
            self.assertGreater(actions.swipe(.99, axis)[2], .05)

    def test_short_or_long_timeline_reserves_the_complete_action(self):
        for duration in (7.6, 7.8, 9.8, 120., 600.):
            for at in np.linspace(.5, duration-2.45, 101):
                event = dict(action="ear", at=at)
                a, b = actions.window(event, duration, 2., 6.5)
                self.assertGreaterEqual(a, 1.29)
                self.assertGreaterEqual(duration-b, 1.19)
                self.assertGreaterEqual(b-a, 1.)
                if event["host"]=="before":
                    self.assertGreaterEqual(a, event["anchor"]+2.45)
                else:
                    self.assertLessEqual(b, event["anchor"]-.14)

    def test_ear_stays_in_one_live_shot_before_or_after_insert(self):
        image, speech = fixture()
        for at in (1., 4., 8.5):
            speech.words = [(at, at+.6, "Đưa máy lên tai")]
            with patch("phone_cues.side", return_value="back"), patch("direction.check_lift", return_value=.95):
                (shots, cuts), labels, _ = filming.arrange([image], "tech", "Điện thoại Mint",
                                                          speech, (720, 1280), options())
            self.assertEqual((cuts[0], cuts[-1]), (0., speech.duration))
            index = int(np.searchsorted(cuts, at, side="right"))-1
            self.assertEqual(labels[index], "handheld")
            self.assertLessEqual(cuts[index], at-.14)
            self.assertGreaterEqual(cuts[index+1], at+2.45)
            self.assertEqual(shots[index].grasp["event"]["action"], "ear")
            self.assertEqual(actions.ear_contact(1.2), (1., 1.))
            self.assertEqual(actions.ear_contact(2.5), (0., 0.))

    def test_plan_serializes_and_changes_support_after_transfer(self):
        image, speech = fixture()
        speech.words = [(4., 4.55, "Đổi tay")]
        with patch("direction.check_lift", return_value=.96):
            (shots, cuts), labels, _ = filming.arrange([image], "tech", "Điện thoại Mint",
                                                      speech, (720, 1280), options())
        self.assertFalse(shots[0].grasp.get("left"))
        self.assertTrue(shots[-1].grasp["left"])
        insert = shots[labels.index("pickup")]
        self.assertIs(insert.overlay, shots[-1].overlay)
        self.assertEqual(json.loads(json.dumps(insert.grasp)), insert.grasp)
        with patch("direction.check_lift", side_effect=[.96, ValueError("Test contact")]):
            (shots, _), _, notes = filming.arrange([image], "tech", "Điện thoại Mint",
                                                   speech, (720, 1280), options())
        self.assertTrue(any("Test contact" in note for note in notes))
        self.assertNotIn("phone_action", shots[0].direction)
        self.assertFalse(any((s.grasp or {}).get("event") for s in shots))

    def test_actual_gl_contact_and_missing_swipe_finger(self):
        cam = Camera((720, 1280))
        self.addCleanup(cam.close)
        piece = silhouette("phone")
        for action, axis in (("transfer", None), ("swipe", [0,-1]), ("swipe", [1,0])):
            plan = phone_grip.fit(piece, "expressive")
            plan["event"] = dict(action=action, anchor=4., vector=axis)
            phone_grip.time_grip(plan, [], 2., 6.5)
            shot = replace(pickup.shot_for(piece, "phone", plan), grasp=plan)
            cam.load(shot)
            item = pickup.Pickup(cam, shot)
            for sec in np.linspace(-1., 1.7, 37):
                u = (2.+sec)/4.5
                _, front, rear, visible, _ = item.draw(u)
                self.assertGreater(min(front, rear), 2.)
                self.assertGreater(visible, .6)
                tr = pickup.pose("phone", item.geo, u, plan)
                if action=="transfer" and .06 < sec < .43:
                    x = np.array([-.015, 1.015])
                    y = 1.-np.array([1.03, .77])*tr[2]/tr[3]
                    pads = _sample(item.rig.buffer, tr, x, y, 4)
                    self.assertGreater(pads[:, 3].min(), 125)
            if action=="swipe":
                tex = item.extra.layers["swipe"]
                tex.write(bytes(tex.width*tex.height*4))
                tex.build_mipmaps()
                with self.assertRaisesRegex(ValueError, "ngón trỏ"):
                    item.draw(2.45/4.5)
