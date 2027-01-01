"""Motion 3 offline regression. Assert timing, not photorealism."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import os
import unicodedata
import numpy as np

import action_plan as planner
import everyday
import flight
import gesture_timing
import launch
import phone_actions
import pickup
import reach_timing
from checkpoints import Journal, versions
from direction import casting
from filming import pad_motion
from motion import Action, scheduled_action
from movie import motion_tracks
from test_direction import fixture, options
from test_pickup import silhouette


class Timing(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,launch.MOTION_MODELS,LINH_KINETIC="1",LINH_ACTIONS="3"))
        for fn in (versions,gesture_timing.weights,reach_timing.weights,flight.weights):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)

    def test_assets_are_checked(self):
        for module in (gesture_timing,flight,reach_timing):
            with patch.object(module,"MODEL",Path(__file__)),self.assertRaises(RuntimeError):
                module.weights()

    def test_turn_limits_and_rest(self):
        x=np.r_[np.zeros(13),np.linspace(0,.18,19),np.linspace(.18,.07,31),[.07]*17]
        straight=np.column_stack((x,-x,.02*x))
        np.testing.assert_array_equal(gesture_timing.retime(straight),straight)
        eased=gesture_timing.basis(np.linspace(0,1,19))@gesture_timing.PRIOR
        x[13:32]=.18*eased
        h=np.column_stack((x,-x,.02*x))
        y=gesture_timing.retime(h)
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(abs(h-y).max(),.001)
        np.testing.assert_array_equal(h[[0,13,31,32,62,-1]],y[[0,13,31,32,62,-1]])
        np.testing.assert_array_equal(h[:,2],y[:,2])
        np.testing.assert_array_equal(np.sign(np.diff(h,axis=0)),np.sign(np.diff(y,axis=0)))
        self.assertLessEqual(abs(np.diff(y[:,0])).max(),1.04*abs(np.diff(x)).max())

    def test_caption_fallback_and_veto(self):
        line=unicodedata.normalize("NFD","Đừng xoay chai. Mình cầm lên, đặt xuống nhé.")
        data=[(0.,9.,line)]
        self.assertTrue(planner.forbidden(data,("turn",),0,9))
        self.assertIsNone(planner.cue(data,("turn",),0.,9.))
        self.assertAlmostEqual(planner.cue(data,("grip",),0.,9.),4.5)
        self.assertGreater(planner.cue(data,("release",),0.,9.),5.)
        self.assertIsNone(planner.cue([(0,2,"Máy cầm tay nâng cấp")],("grip","lift"),0,2))
        self.assertIsNotNone(planner.cue([(0,1,"Không"),(2,3,"Cầm chai")],("grip",),0,3))

    def test_negative_lift_prevents_demonstration(self):
        _,speech=fixture()
        piece=silhouette("beauty")
        speech.words=[(2.,3.,"Đừng nhấc chai")]
        picks={"palm":object()}
        _,_,plan=casting(options(product_interaction="demonstrate"),piece,"beauty",[],speech,picks,[])
        self.assertIsNone(plan)
        self.assertNotIn("palm",picks)
        speech.words=[(2.,3.,"Cầm chai, đừng xoay nhé.")]
        _,_,plan=casting(options(),piece,"beauty",[],speech,{},[])
        self.assertTrue(plan["no_rotate"])
        geo=pickup.geometry(piece,"beauty")
        for t in np.linspace(0,1,81):
            tr=pickup.pose("beauty",geo,t,plan)
            np.testing.assert_allclose(tr[2:4],geo[:2])
            self.assertEqual(tr[5:7],(0.,0.))

    def test_prohibited_contact_and_wear(self):
        _,speech=fixture()
        for line in ("Đừng đeo tai nghe nhé.","Đừng chạm vào chai nhé."):
            speech.words=[(2.,3.,line)]
            picks={k:object() for k in ("listen","adjust","portrait","side","table")}
            piece=silhouette("beauty")
            _,_,plan=casting(options(product_interaction="demonstrate"),piece,"beauty",[],speech,picks,[])
            self.assertEqual(set(picks),{"table"})
            if "chạm" in line:
                self.assertIsNone(plan)

    def test_no_rotate_phone_and_distant_cue(self):
        import phone_grip
        _,speech=fixture()
        piece=silhouette("phone")
        speech.words=[(2.,3.,"Cầm điện thoại, đừng xoay nhé.")]
        _,_,plan=casting(options(),piece,"phone",[],speech,{},[])
        self.assertTrue(plan["no_rotate"])
        for wide in (True,False):
            xy=[phone_grip.pose((183.,366.,.5),u,plan,wide=wide)[5:7] for u in np.linspace(0.,1.,51)]
            np.testing.assert_array_equal(np.ptp(xy,axis=0),0.)
        entries=[(8.,8.4,"mặt"),(23.,23.4,"cầm")]
        start=planner.focus(entries,7.,4.7,30.,pickup._PHASES)
        self.assertAlmostEqual(start+4.7*pickup._PHASES["contact"],23.2)

    def test_joint_contact_group_and_support_digits(self):
        entries=[(.06,.1,"cầm"),(2.68,2.85,"xoay"),(3.1,3.25,"đặt xuống")]
        for kind in ("beauty","watch","case","handle"):
            piece=silhouette(kind)
            geo=pickup.geometry(piece,kind)
            initial=pickup.plan_grasp(piece,kind)
            plan=planner.schedule(initial,entries,0,4.6)
            p=plan["phases"]
            self.assertLess(p["contact"],initial["phases"]["contact"])
            self.assertGreater(p["return"]-p["rotate"],.097)
            self.assertTrue(np.all(np.diff(list(p.values()))>0))
            changes=[]
            for t in np.linspace(0,1,167):
                tr=pickup.pose(kind,geo,t,plan)
                delta=np.array(pickup._loaded_digits(plan,t,tr))-tr[13:]
                self.assertEqual(delta[0],0.)
                if tr[12]>0:
                    self.assertEqual(tr[11],1.)
                    np.testing.assert_allclose(tr[8:10],0.,atol=1e-7)
                else:
                    np.testing.assert_array_equal(delta,0.)
                changes.append(delta)
            self.assertGreater(np.ptp(changes,axis=0)[1:].min(),.009)
            self.assertLess(abs(np.array(changes)).max(),.05)

    def test_reach_shapes(self):
        from reach_model import trajectory
        curves=[]
        for family in reach_timing.KINDS:
            x=trajectory(family)
            y=reach_timing.adapt(family,x)
            np.testing.assert_array_equal(y[[0,-1]],x[[0,-1]])
            np.testing.assert_array_equal(y[:,2:],x[:,2:])
            self.assertGreaterEqual(np.diff(y[:,:2],axis=0).min(),-1e-10)
            curves.append(y[:,0])
        for i,current in enumerate(curves):
            for other in curves[:i]:
                self.assertGreater(abs(current-other).max(),.001)

    def test_lift_lands_and_releases(self):
        speech=SimpleNamespace(words=[(1.2,1.38,"chạm")])
        for kind in ("point","ear","collar","neckline"):
            shot=SimpleNamespace(gesture=13 if kind=="ear" else 1,interaction=kind)
            act=scheduled_action(shot,0,3.3,speech,"friendly")
            self.assertGreaterEqual(act.lift,.64)
            self.assertLess(act.release+act.lower,3.3)
            self.assertEqual([act.hold(t) for t in (0,act.contact,act.release,3.3)],[0.,1.,1.,0.])
        a=Action(1.,1.75,.71,.72)
        np.testing.assert_allclose(pad_motion(a,1.2),(1.,1.))
        np.testing.assert_allclose(pad_motion(a,2.6),(0.,0.))
        self.assertLess(pad_motion(a,.55)[1],pad_motion(a,.55)[0])
        for duration in (.46,.8,1.13):
            x=flight.progress(np.linspace(-.3,1.2,90),duration)
            self.assertTrue((np.diff(x)>=0).all())
            self.assertEqual((x[0],x[-1]),(0.,1.))

    def test_minh_anticipates_only_an_intended_point(self):
        for text in ("Xin chào các bạn","Đừng chỉ vào đó"):
            reach=everyday.Reach.for_speech([],0.,3.5,captions=[(.86,1.36,text)])
            self.assertEqual(reach.take(0,3.5),"return")
            self.assertEqual(reach.frame(.98)[1:],(0.,0.,0.,0.))
        reach=everyday.Reach.for_speech([(4.,4.28,"Nhìn")],3.,6.)
        self.assertEqual(reach.take(2,3.),"photo")
        self.assertGreater(reach.frame(reach.start-.06)[3],.6)
        self.assertEqual(reach.frame(reach.start-.06)[1],0.)
        self.assertEqual(reach.frame(3.)[1:],(0.,0.,0.,0.))

    def test_phone_preload_and_ear_contact(self):
        for t in np.linspace(-1.1,2.75,181):
            self.assertAlmostEqual(max(q[0] for q in phone_actions.hands(t)),1.)
            if .12<t<.79:
                self.assertAlmostEqual(phone_actions.swipe(t,[0,-1])[2],0.)
            if .9<t<1.5:
                self.assertEqual(phone_actions.ear_contact(t),(1.,1.))
        with patch.dict(os.environ,LINH_ACTIONS="0"):
            self.assertEqual(everyday.Reach.for_speech([],0.,4.).take(0,4.),"photo")

    def test_loaded_paths_protect_both_peak_and_rms(self):
        from pilot.evaluate_actions import metrics, sample
        # Use offsets that are not on the 16-phase evaluation grid.
        for offset in (.11,.43,.71,.89):
            a,b=sample("0",offset),sample("3",offset)
            for kind in ("beauty","case","watch","handle"):
                for suffix in ("_xy","_object"):
                    k=kind+suffix
                    with self.subTest(offset=offset,key=k):
                        old,new=metrics(a[k]),metrics(b[k])
                        self.assertLess(new[1],old[1])
                        self.assertLess(new[0],old[0])
                        # A single frame's position relative to the peak can
                        # favour either version. Limit worst-case regression.
                        self.assertLess(new[2],old[2]*1.12)

    def test_minh_has_replayable_track_and_distinct_version(self):
        image,speech=fixture()
        tracks=motion_tracks([everyday.host()],speech,"friendly")
        with TemporaryDirectory() as d:
            job=Journal(Path(d),"c"*32)
            job.begin([image],{})
            _,built=job.motion(lambda:tracks)
            _,read=job.motion(lambda:self.fail("Motion rebuilt"))
            self.assertEqual(built.outputs.shape,(360,17))
            np.testing.assert_array_equal(built.outputs,read.outputs)
            with patch.dict(os.environ,LINH_ACTIONS="0"):
                versions.cache_clear()
                with self.assertRaisesRegex(ValueError,"phiên bản"):
                    job.open()
