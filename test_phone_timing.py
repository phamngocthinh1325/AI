"""Mode switching, contact intervals, checksums and timing on Motion 3."""
import os
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import phone_actions as actions
import phone_reach as base
import phone_timing as timing
import phone_grip
from test_phone_actions import cue
from test_pickup import silhouette


class PhoneTiming(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,LINH_KINETIC="1",LINH_ACTIONS="3"))
        timing.correction.cache_clear()
        self.addCleanup(timing.correction.cache_clear)

    def test_exact_rest_contact_and_aperture(self):
        ts=np.linspace(0.,1.,241)
        new=np.array([actions.reach(u) for u in ts])
        with patch.dict(os.environ,LINH_ACTIONS="2"):
            old=np.array([actions.reach(u) for u in ts])
        np.testing.assert_array_equal(old[:,2:],new[:,2:])
        np.testing.assert_array_equal(old[[0,-1]],new[[0,-1]])
        self.assertGreaterEqual(np.diff(new[:,:2],axis=0).min(),-1.e-12)
        self.assertGreater(abs(old-new).max(),.0001)
        self.assertLess(abs(old-new).max(),.003)
        for step in (4,8):
            def jerk(values):
                trace=np.pad(values[::step,:2],((3,3),(0,0)),mode="edge")
                return np.mean(np.diff(trace,n=3,axis=0)**2)**.5
            self.assertLess(jerk(new),jerk(old)*.97)
        with self.assertRaises(ValueError):
            actions.reach(float("nan"))

    def test_locked_intervals_and_event_metadata(self):
        for t in np.linspace(-1.,2.6,217):
            out,inc=actions.hands(t)
            self.assertEqual(max(out[0],inc[0]),1.)
            if .12<=t<=.79:
                self.assertAlmostEqual(actions.swipe(t,[0,-1])[2],0.)
            if .9<=t<=1.5:
                self.assertEqual(actions.ear_contact(t),(1.,1.))
        image=silhouette("phone")
        views=[(image,phone_grip.fit(image,"natural"))]
        _,plan=actions.choose(views,cue("Đổi tay"),[])
        self.assertEqual(plan["event"]["timing"],timing.DIGEST)
        self.assertEqual(plan["event"]["model"],base.MOTION_SHA256)

    def test_corruption_and_opt_out(self):
        with patch.object(timing,"ASSET",base.MOTION):
            with self.assertRaisesRegex(ValueError,"phone_timing"):
                actions.reach(.65)
            with patch.dict(os.environ,LINH_ACTIONS="2"):
                self.assertEqual(actions.reach(.65),base.phase(.65,fingers=True,motion=True))
            with patch.dict(os.environ,LINH_KINETIC="0"):
                self.assertEqual(actions.reach(.65),base.phase(.65,fingers=True))

    def test_30fps_clock_for_different_subframe_anchors(self):
        def trace(mode,offset):
            with patch.dict(os.environ,LINH_ACTIONS=mode):
                samples=[]
                for t in (np.arange(-39,90,dtype=float)+offset)/30.:
                    out,inc=actions.hands(t)
                    samples.append((inc[:2],out[:2],actions.swipe(t,[0,-1])[3:5],
                                    actions.ear_contact(t)))
                return np.mean(np.diff(samples,n=3,axis=0)**2,axis=(0,2))**.5

        for offset in np.arange(16)/16.:
            before=trace("2",offset)
            after=trace("3",offset)
            self.assertTrue((after<.98*before).all(),(offset,after,before))