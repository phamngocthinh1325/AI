"""Held poses, transient preservation, sub-frame and lens continuity."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import continuity
from coupling import Follow
from filming import lens_at
from motion import Shot
from wardrobe import connect_views, _lens


class TemporalRig(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,LINH_CONTINUITY="1"))
        self.addCleanup(continuity.weights.cache_clear)

    def test_frozen_evaluation_and_weights(self):
        root=Path(__file__).parent/"pilot"
        lock=(root/"continuity_selection.json").read_bytes()
        data=json.loads((root/"continuity_regression.json").read_text("utf8"))
        self.assertEqual(sha256(lock).hexdigest(),data["selection"])
        for report in [json.loads(lock),data]:
            self.assertTrue(report["passed"])
            self.assertEqual(report["model"],continuity.DIGEST)
            for row in report["groups"]:
                self.assertLess(row["candidate"]["score"],row["binomial"]["score"])
        self.assertFalse(continuity.weights().flags.writeable)
        continuity.weights.cache_clear()
        with patch.object(continuity,"MODEL",Path(__file__)):
            with self.assertRaisesRegex(RuntimeError,"continuity.npz"):
                continuity.weights()

    def test_affine_paths_and_loaded_holds(self):
        for n in (1,2,3,5,47):
            signal=np.arange(n)[:,None]*np.array([[.001,-.003,.002]])+.033
            for kind in continuity.GROUPS:
                np.testing.assert_allclose(continuity.correct(signal,kind),signal,atol=1.e-12)
        with self.assertRaises(ValueError):
            continuity.correct(np.array([[np.nan]]),"chest")
        x=np.zeros((90,3))
        x[40:50]=[.10,.04,.02]
        y=continuity.correct(x,"head")
        np.testing.assert_array_equal(y[41:49],x[41:49])
        np.testing.assert_array_equal(y[[0,-1]],x[[0,-1]])

    def test_noise_rejection_without_phase_lag(self):
        x=np.arange(121)[:,None]
        target=np.cos((x-60.)*.09)*.045
        for i,group in enumerate(continuity.GROUPS):
            noisy=target+(-1.)**x*.001
            clean=continuity.correct(noisy,group)
            self.assertLess(np.abs(clean-target).mean(),.00035)
            self.assertLess(abs(np.ptp(clean)/np.ptp(target)-1.),.02)
            self.assertEqual(np.argmax(clean),60)
            self.assertLessEqual(abs(clean-noisy).max(),continuity.CAP[i]+1e-9)

    def test_shutter_samples_monotone_and_checkpoint_compatible(self):
        f=Follow.__new__(Follow)
        f.rate=30
        f.samples=[dict(blink=v,gaze=(v,-v)) for v in (0.,.25,.9,.9,.32,0.)]
        f.outputs=np.zeros((len(f.samples),17))
        f.outputs[:,1]=np.arange(len(f.samples))
        a=[f.sample(t/30) for t in np.arange(0.,5.,.125)]
        f.samples=json.loads(json.dumps(f.samples))
        for index,p in enumerate(a):
            t=index/8.
            bounds=[0.,.25,.9,.9,.32,0.][int(t):int(t)+2]
            self.assertGreaterEqual(p["blink"],min(bounds)-1e-10)
            self.assertLessEqual(p["blink"],max(bounds)+1e-10)
            np.testing.assert_allclose(p["gaze"],f.sample(t/30)["gaze"])
            self.assertAlmostEqual(p["chest"][1],t)
        self.assertAlmostEqual(f.sample(-.01)["blink"],0.)
        self.assertAlmostEqual(f.sample(1.)["chest"][1],5.)

    def test_camera_changes_not_pose_jumps(self):
        source=object()
        shots=[Shot(source,gesture=1,direction=dict(wardrobe="top"),detail_view=_lens("top",key),
                    interaction="neckline" if key=="adjust" else "")
               for key in ("listen","adjust","worn_detail","portrait")]
        cuts=[0.,3.44,7.44,11.52,15.12]
        views=connect_views(shots,cuts)
        def trajectory(t):
            v=views[np.searchsorted(cuts,t,side="right")-1]
            return lens_at(v.detail_view,v.direction,t)
        for t in cuts[1:-1]:
            np.testing.assert_allclose(trajectory(t-1.e-7),trajectory(t+1.e-7),atol=1.e-6)
        for t in np.arange(3.44,7.44,.03):
            np.testing.assert_allclose(trajectory(t),shots[1].detail_view,atol=1e-10)
        x=np.array([trajectory(t) for t in np.arange(0,15.12,1/30.)])
        self.assertLess(abs(np.diff(np.log(x[:,0]))).max(),.03)
        self.assertTrue((abs(x[:,1:])<=x[:,:1]-1.+1.e-8).all())
        np.testing.assert_allclose(x[[0,-1]],[shots[0].detail_view,shots[-1].detail_view])
        cuts=[0.,1.85,4.1,6.]
        views=connect_views([shots[0],shots[1],shots[3]],cuts)
        short=np.array([trajectory(t) for t in np.arange(0,6.,1/30.)])
        self.assertLess(abs(np.diff(np.log(short[:,0]))).max(),.03)
        for value in short[56:123]:
            np.testing.assert_allclose(value,shots[1].detail_view,atol=1.e-10)
        other=replace(shots[1],image=object())
        pair=connect_views([shots[0],other],cuts[:3])
        self.assertTrue(all("lens_moves" not in s.direction for s in pair))
