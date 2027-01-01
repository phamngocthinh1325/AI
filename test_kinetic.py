"""Regression tests for the opt-in Motion 2 rig and its checkpoint data."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from checkpoints import Journal,versions
from choreography import Choreography
from filming import arrange
from movie import motion_tracks
from presenter import Performance
from scenes import Camera
from test_direction import fixture,options
from test_pickup import silhouette
import kinetic
import launch
import phone_actions
import phone_grip
import phone_reach
import pickup


class Kinetic(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,launch.MOTION_MODELS,LINH_KINETIC="1"))
        for fn in (kinetic.decoder,versions,phone_reach._curve,phone_reach.phase):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)

    def test_sparse_keys_offset_and_boundaries(self):
        mat=kinetic.decoder()
        for n in (1,5,6,18,19,23,31,49,361):
            t=np.arange(n)[:,None]/30.
            signal=np.sin(t*np.arange(1.,10.))*.045
            y=kinetic.reconstruct(signal,mat)
            self.assertEqual(y.shape,(n,9))
            np.testing.assert_allclose(kinetic.reconstruct(signal+.26,mat),y+.26,atol=1.e-9)
            # The single-grid reconstruction is forbidden to read the missing values.
            # The last frame is always the terminal pose for edge padding.
            ids=np.arange(n)
            signal[(ids%6!=0)&(ids<n-1)]=123.
            np.testing.assert_array_equal(kinetic.reconstruct(signal,mat),y)
        with self.assertRaises(ValueError):
            kinetic.reconstruct(np.full((9,9),np.nan),mat)

    def test_decoder_does_not_invent_movement_at_rest(self):
        for n in (1,173):
            h=np.tile([.02,.01,0.],(n,1))
            a=np.zeros((n,2))
            head,lift,wrist=kinetic.perform(h,a,a)
            np.testing.assert_allclose(head,h,atol=1.e-9)
            np.testing.assert_allclose(np.ptp(wrist,axis=0),0.,atol=1.e-9)
            np.testing.assert_allclose(np.ptp(lift,axis=0),0.,atol=1.e-9)

    def test_model_substitution_fails_closed(self):
        with patch.object(kinetic,'MODEL',phone_reach.MOTION):
            with self.assertRaisesRegex(RuntimeError,'kinetic.npz'):
                kinetic.decoder()
        with patch.object(phone_reach,'MOTION',phone_reach.FINGERS):
            with self.assertRaisesRegex(ValueError,'tiếp cận'):
                phone_actions.reach(.6)

    def test_cache_isolation_and_contact(self):
        t=np.linspace(0.,1.,121)
        with patch.dict(os.environ,LINH_KINETIC="0"):
            old=np.array([phone_actions.reach(v) for v in t])
        new=np.array([phone_actions.reach(v) for v in t])
        np.testing.assert_array_equal(new[:,2:],old[:,2:])
        self.assertGreater(abs(old-new).max(),1.e-4)
        self.assertGreaterEqual(np.diff(new[:,:2],axis=0).min(),-1.e-12)
        for ts in np.linspace(-1.2,2.8,123):
            hands=phone_actions.hands(ts)
            self.assertAlmostEqual(max(hand[0] for hand in hands),1.)
            if .12 <= ts <= .79:
                self.assertAlmostEqual(phone_actions.swipe(ts,[0,1])[2],0.)
            if .9 <= ts <= 1.5:
                self.assertEqual(phone_actions.ear_contact(ts),(1.,1.))

    def create_track(self):
        image,speech=fixture()
        speech.words=[(.65,.87,"chiếc"),(4.,4.6,"Đổi tay"),(8.8,9.4,"viền"),(10.5,11.08,"bạn?")]
        with patch("direction.check_lift",return_value=.98):
            plan,_,_=arrange([image],"tech","Điện thoại Mint",speech,(720,1280),options())
        performance=Choreography(speech,plan,Performance(speech))
        return image,plan,motion_tracks(plan[0],speech,"friendly",performance)

    def test_carry_is_alive_after_insert_and_resumes(self):
        image,plan,tracks=self.create_track()
        shot=plan[0][-1]
        self.assertTrue(shot.grasp["left"])
        self.assertEqual(shot.grasp["event"]["model"],phone_reach.MOTION_SHA256)
        with TemporaryDirectory() as directory:
            job=Journal(Path(directory),"a"*32)
            job.begin([image],{})
            _,track=job.motion(lambda:tracks)
            _,again=job.motion(lambda:self.fail("Unexpected rebuild"))
            self.assertEqual(track.outputs.shape,(360,17))
            np.testing.assert_array_equal(again.outputs,track.outputs)
            geo=pickup.geometry(shot.overlay,"phone")
            pose=phone_grip.pose(geo,2.,shot.grasp,wide=True)
            def states(model):
                return np.array([model.carried_pose(pose,i/30.,True,False) for i in range(292,360)])
            frames=states(track)
            np.testing.assert_array_equal(frames,states(again))
            self.assertGreater(np.ptp(frames[:,1]),3.)
            self.assertGreater(np.ptp(frames[:,13:],axis=0).min(),.01)
            self.assertLess(abs(np.diff(frames[:,:2],axis=0)).max(),4.)
            np.testing.assert_allclose(frames[:,2]/frames[:,3],pose[2]/pose[3])
            with patch.dict(os.environ,LINH_KINETIC="0"):
                versions.cache_clear()
                with self.assertRaisesRegex(ValueError,"phiên bản"):
                    job.open()

    def test_rim_still_hits_ear_after_wrist_displacement(self):
        image,plan,(_,track)=self.create_track()
        shot=plan[0][0]
        tr=phone_grip.pose(pickup.geometry(shot.overlay,"phone"),-.2,shot.grasp,wide=True)
        for i in range(0,360,7):
            state=track.carried_pose(tr,i/30.,False,False)
            x,y,w,h,_,yaw,roll,*_=phone_actions.adjust(state,{"action":"ear"},1.2,True,(208.,281.))
            dx=.43*w*np.cos(yaw)
            self.assertAlmostEqual(x+dx*np.cos(roll)+.35*h*np.sin(roll),208.)
            self.assertAlmostEqual(y+dx*np.sin(roll)-.35*h*np.cos(roll),281.)

    def test_wide_gl_contacts_both_sides(self):
        _,_,(_,track)=self.create_track()
        cam=Camera((720,1280))
        self.addCleanup(cam.close)
        cam.follow=track
        for left in (False,True):
            piece=silhouette("phone")
            grasp=phone_grip.fit(piece,"expressive")
            grasp["left"]=left
            phone_grip.time_grip(grasp,[],2.,6.)
            shot=replace(pickup.shot_for(piece,"phone",grasp),grasp=grasp,gesture=12)
            cam.load(shot)
            item=pickup.Pickup(cam,shot)
            for i in range(260,360,3):
                _,front,rear,visible,_=item.draw(i/30.)
                self.assertGreater(min(front,rear),2.)
                self.assertGreater(visible,.92)
