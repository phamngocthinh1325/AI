"""Exercise the optional models through the actual renderer interfaces."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os

import numpy as np
from PIL import Image

import cinema
import coupling
import launch
import pickup
import reach_model
from checkpoints import Journal, versions
from choreography import Choreography
from filming import arrange, pad_track
from presenter import Performance
from scenes import Camera
from test_direction import fixture, options
from test_pickup import silhouette


class MotionModels(TestCase):
    def clear(self):
        for loader in (cinema._adapter, coupling.weights, reach_model.load, pickup.profile,
                       pad_track, versions):
            loader.cache_clear()

    def setUp(self):
        self.enterContext(patch.dict(os.environ, launch.MOTION_MODELS))
        self.clear()
        self.addCleanup(self.clear)

    def test_refined_lips_respect_bilabials_and_silence(self):
        t = np.arange(16000)/16000.
        samples = (.12*np.sin(190*2*np.pi*t)).astype("f4")
        samples[9000:] = 0.
        phones = np.resize(np.repeat([7, 3, 2, 10, 12], 8), 100)
        phones[58:] = 0
        for style in ("friendly","lively","elegant"):
            result = cinema.from_audio(samples, 16000, phones, style)
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue(((result>=0.) & (result<=1.)).all())
            np.testing.assert_array_equal(result[phones==2, 0], 0.)
            np.testing.assert_array_equal(result[phones==2, 3], 1.)
            np.testing.assert_array_equal(result[-8:], 0.)
            for previous in ("trial","base"):
                with patch.dict(os.environ, LINH_LIP_MODEL=previous):
                    old = cinema.from_audio(samples, 16000, phones, style)
                self.assertGreater(float(abs(old-result).max()),.001)

    def test_reject_model_substitution(self):
        with patch.object(cinema, "REFINED", cinema.TRIAL):
            with self.assertRaisesRegex(RuntimeError, "LINH_LIP_MODEL=base"):
                cinema._adapter("refined")
        with patch.object(coupling, "BALANCED", coupling.MODEL):
            with self.assertRaisesRegex(RuntimeError, "LINH_BODY_MODEL=base"):
                coupling.weights("balanced")
        with patch.object(reach_model, "ADAPTIVE_SHA256", "0"*64):
            with self.assertRaisesRegex(RuntimeError, "LINH_REACH_MODEL=best"):
                reach_model.trajectory("bottle")

    def test_load_only_the_two_approved_families(self):
        for kind in reach_model.TYPES:
            with patch.dict(os.environ, LINH_REACH_MODEL="best"):
                original = reach_model.trajectory(kind)
            new = reach_model.trajectory(kind)
            if kind in ("box", "bottle"):
                np.testing.assert_allclose(new[:, :2], original[:, :2], atol=1.e-10, rtol=0)
                self.assertGreater(abs(new[:, 2:]-original[:, 2:]).max(), .001)
                np.testing.assert_array_equal(new[-1], [1,1,0,0,0,0])
            else:
                np.testing.assert_array_equal(new, original)

    def test_balanced_static_response_mirror_and_limits(self):
        t = np.linspace(0., 5., 150)
        head = np.column_stack((.13*np.cos(t), .10*np.sin(t), .08*np.sin(2*t)))
        arms = np.column_stack((.25*np.sin(t), .08*np.cos(t)))
        current = coupling.follow(head,arms)
        reflected = coupling.follow(head*[1,-1,-1],arms[:,::-1])
        np.testing.assert_allclose(current*[1,-1,-1,1,-1,-1], reflected, atol=1.e-7)
        self.assertTrue((abs(current) <= [.074,.092,.072,.122,.139,.13]).all())
        constant = np.ones((80,3))*.07
        static = coupling.follow(constant,constant[:,:2])
        with patch.dict(os.environ, LINH_BODY_MODEL="base"):
            np.testing.assert_allclose(static, coupling.follow(constant,constant[:,:2]), atol=1.e-7)
            self.assertGreater(float(abs(current-coupling.follow(head,arms)).max()),1.e-6)

    def test_ear_and_switch_drive_separate_arm_inputs(self):
        image, speech = fixture()
        for word in ("Đổi tay", "Đưa máy lên tai"):
            speech.words = [(4., 4.5, word)]
            with patch("direction.check_lift", return_value=.97), patch("phone_cues.side", return_value="back"):
                plan, _, _ = arrange([image],"tech","Điện thoại Mint",speech,(720,1280),options())
            movement = Choreography(speech,plan,Performance(speech))
            self.assertTrue(np.isfinite(movement.arm_delta).all())
            if word=="Đổi tay":
                event = next(e for e in movement.events if e["intent"]=="follow_transfer")
                self.assertGreater(event["exit_side"],0.)
                self.assertGreater(movement.arm_delta[:,0].max(),0.)
                self.assertLess(movement.arm_delta[:,1].min(),0.)
            else:
                self.assertGreater(movement.arm_delta[154,1], .35)
                self.assertAlmostEqual(movement.arm_delta[154,0],-.16)
                self.assertAlmostEqual(movement.forearm_rest[154],1.)
                np.testing.assert_array_equal(movement.arm_delta[200:,1], 0.)
            with patch.dict(os.environ, LINH_BODY_MODEL="base"):
                original = Choreography(speech,plan,Performance(speech))
                np.testing.assert_array_equal(original.arm_delta,0.)

    def test_transfer_after_insert_still_changes_load(self):
        image, speech = fixture()
        speech.words = [(4.,4.5,"Đổi tay")]
        with patch("direction.check_lift",return_value=.97), patch("phone_cues.side",return_value="back"):
            (shots,cuts), _, _ = arrange([image],"tech","Điện thoại Mint",speech,(720,1280),options())
        i=next(i for i,s in enumerate(shots) if s.pickup)
        self.assertGreater(i,0)
        shots=list(shots)
        shots[i-1]=replace(shots[i-1],gesture=0,grasp=None,overlay=None)
        self.assertTrue(any(s.gesture==12 for s in shots[i+1:]))
        movement=Choreography(speech,(shots,cuts),Performance(speech))
        self.assertFalse(any(e["intent"]=="look_to_grip" for e in movement.events))
        at=shots[i].grasp["event"]["anchor"]
        self.assertGreater(movement.arm_delta[round((at+.25)*30),0],.19)
        self.assertLess(movement.arm_delta[:,1].min(),-.1)
        np.testing.assert_array_equal(movement.arm_delta[round((at+1.8)*30):,0],0.)

    def test_real_gl_support_in_bottle_and_box(self):
        cam = Camera((720,1280))
        self.addCleanup(cam.close)
        for name in ("beauty","case"):
            piece = silhouette(name)
            grasp = pickup.plan_grasp(piece,name)
            self.assertTrue(grasp["accepted"])
            shot = replace(pickup.shot_for(piece,name,grasp),grasp=grasp)
            cam.load(shot)
            item = pickup.Pickup(cam,shot)
            lifted = 0
            for t in np.linspace(0.,1.,61):
                _, front, back, visible, lift = item.draw(t)
                if lift > .01:
                    self.assertGreater(min(front,back),2.)
                    self.assertGreater(visible,.60)
                    lifted+=1
            self.assertGreater(lifted,10)

    def test_checkpoint_does_not_mix_any_selected_model(self):
        for key, env in (("lips","LINH_LIP_MODEL"), ("body","LINH_BODY_MODEL"),
                         ("reach","LINH_REACH_MODEL")):
            with self.subTest(key=key), TemporaryDirectory() as folder:
                versions.cache_clear()
                job = Journal(Path(folder),"b"*32)
                job.begin([Image.new("RGB",(32,64))],{})
                self.assertEqual(job.meta["versions"][key], launch.MOTION_MODELS[env])
                with patch.dict(os.environ, {env:"best" if key=="reach" else "base"}):
                    versions.cache_clear()
                    with self.assertRaisesRegex(ValueError, "phiên bản"):
                        job.open()

    def test_trained_timing_is_bounded_and_not_the_reference(self):
        import forearm
        t = np.linspace(0.,1.,121)
        baseline = 10*t**3-15*t**4+6*t**5
        np.testing.assert_allclose(forearm.basis(t) @ forearm.REST, baseline, atol=1.e-12)
        for up in (True,False):
            for seconds in (.25,.63,1.4):
                y = forearm.timing(t*seconds,0.,seconds,up,.34)
                self.assertEqual((y[0], y[-1]), (0.,1.))
                self.assertGreaterEqual(np.diff(y).min(),0.)
                self.assertLess(max(y[1],1.-y[-2]),.002)
                self.assertGreater(abs(y-baseline).max(),.01)
        with self.assertRaises(ValueError):
            forearm.timing(t,0.,0.,True,.34)

    def test_forearm_is_replayed_by_checkpoint(self):
        image, speech = fixture()
        speech.words = [(.65,.84,"chiếc"), (4.,4.45,"Đưa máy lên tai"),(8.7,9.3,"bạn?")]
        with patch("direction.check_lift",return_value=.97), patch("phone_cues.side",return_value="back"):
            plan, _, _ = arrange([image],"tech","Điện thoại Mint",speech,(720,1280),options())
        performance = Choreography(speech,plan,Performance(speech))
        from movie import motion_tracks
        with TemporaryDirectory() as folder:
            job = Journal(Path(folder),"c"*32)
            job.begin([image],{})
            _, first = job.motion(lambda:motion_tracks(plan[0],speech,"friendly",performance))
            _, replay = job.motion(lambda:self.fail("Unexpected recompute"))
            self.assertEqual(first.outputs.shape[1],11)
            np.testing.assert_array_equal(first.outputs,replay.outputs)
            self.assertGreater(np.ptp(first.outputs[:,10]), .1)
            self.assertAlmostEqual(replay.palm_rest(5.),1.)
            self.assertEqual(len(replay.sample(5.)["lag"]),4)
            self.assertLess(abs(np.diff(first.outputs[:,10])).max(),.15)

    def test_corrupted_arm_is_never_used(self):
        import forearm
        forearm.weights.cache_clear()
        self.addCleanup(forearm.weights.cache_clear)
        with patch.object(forearm, "MODEL",coupling.MODEL):
            with self.assertRaisesRegex(RuntimeError,"forearm.npz"):
                forearm.weights()
