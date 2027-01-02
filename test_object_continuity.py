"""30 Hz object paths in Motion 3, with the same contacts at every phase."""
import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from action_plan import schedule
import launch
import phone_actions
import phone_grip
import pickup
from test_pickup import silhouette


class ObjectContinuity(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,launch.MOTION_MODELS,LINH_KINETIC="1",LINH_ACTIONS="3"))

    def test_screen_scale_and_rail_contact_are_locked_through_swipe(self):
        im = silhouette("phone")
        geo = pickup.geometry(im,"phone")
        for axis in ((0,-1),(-1,0),(0,1),(1,0)):
            plan = phone_grip.fit(im,"expressive")
            plan["event"] = dict(action="swipe",anchor=4.,vector=axis)
            phone_grip.time_grip(plan,[],2.,6.5)
            tr = np.array([pickup.pose("phone",geo,(2.+t)/4.5,plan)
                           for t in np.linspace(.05,.79,33)])
            np.testing.assert_allclose(np.ptp(tr[:,:8],axis=0),0.,atol=1e-9)
            np.testing.assert_allclose(tr[:,3]/tr[:,2],geo[1]/geo[0])
            np.testing.assert_allclose(tr[:,7]*geo[0],tr[:,2])
            self.assertTrue((tr[:,11:13]==1.).all())
            self.assertGreater(phone_actions.swipe(.99,axis)[2],.05)

    def test_handoff_preserves_both_rails_and_full_travel(self):
        tr = (310.,567.,233.,490.,.5,.02,.03)
        times = np.arange(-30,49)/30
        points = np.asarray([phone_actions.adjust(tr,dict(action="transfer"),t,False) for t in times])
        np.testing.assert_allclose(points[[0,-1],0],[405.,308.])
        self.assertLess(np.max(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)),3.3)
        for t in times:
            self.assertEqual(max(q[0] for q in phone_actions.hands(t)),1.)
            if .06<t<.42:
                self.assertEqual(min(q[0] for q in phone_actions.hands(t)),1.)

    def test_unloaded_travel_retains_contact_anchors(self):
        for kind in ("beauty","handle","case","watch"):
            im = silhouette(kind)
            geo = pickup.geometry(im,kind)
            plan = schedule(pickup.plan_grasp(im,kind),[(1.45,1.65,"cầm"),(2.2,2.4,"xoay")],0.,4.6)
            p=plan["phases"]
            for t in np.linspace(p["contact"],p["release"],100):
                q = pickup.pose(kind,geo,t,plan)
                np.testing.assert_allclose(q[8:10],0.,atol=1e-7)
                if q[12]>0:
                    self.assertEqual(q[11],1.)
            poses=np.asarray([pickup.pose(kind,geo,t,plan) for t in np.arange(139)/138.])
            self.assertGreater(np.ptp(poses[:,1]),80.)
            self.assertGreater(np.ptp(poses[:,8]),600.)
            np.testing.assert_allclose(poses[0,:8],poses[-1,:8])
