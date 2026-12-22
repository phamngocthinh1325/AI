"""Contracts for the opt-in director, inferred motion and rigid hand support."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import math
import numpy as np

import ai
from choreography import Choreography, lip_track, support_ik
import direction
from filming import arrange
from movie import motion_tracks
from presenter import Performance
from products import read_image
from speech import Speech
from timed import parse_srt


def fixture():
    root=Path(__file__).parent/"assets"
    image=read_image((root/"mint.png").read_bytes())
    cues=parse_srt((root/"mint.srt").read_bytes())
    words=[(a+(b-a)*i/len(c.split()),a+(b-a)*(i+1)/len(c.split()),w)
           for a,b,c in cues for i,w in enumerate(c.split())]
    t=np.arange(12000*12)/12000.
    audio=np.sin(2*np.pi*182*t)*.08
    lips=np.zeros((1200,6))
    lips[:,0]=.25
    return image,Speech(audio,12000,cues,[0.,3.388,6.27,8.955],lips,words)


def options(**kwargs):
    return direction.parse(dict(motion_quality="enhanced",**kwargs),"demo")


class MotionV3(TestCase):
    @patch("checkpoints.time.sleep")
    def test_manifest_access_denied_during_replace(self,pause):
        from checkpoints import read
        path=Path("job.json")
        with patch("checkpoints.os.name","nt"),patch.object(type(path),"read_text",
                side_effect=[PermissionError(),PermissionError(),'{"id":"ok"}']):
            self.assertEqual(read(path)["id"],"ok")
        self.assertEqual(pause.call_count,2)
        pause.reset_mock()
        with patch("checkpoints.os.name","nt"),patch.object(type(path),"read_text",side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                read(path)
        self.assertEqual(pause.call_count,3)

    def test_api_limits_and_standard(self):
        self.assertIsNone(ai.options({"presentation":"demo"})["motion"])
        for bad in (dict(motion_quality="cinematic"),dict(motion_quality="enhanced",presentation="flow"),
                    dict(product_interaction="noop"),dict(movement_intensity="fast"),
                    dict(motion_quality="standard",product_interaction="hold")):
            with self.subTest(bad=bad):
                resp=ai.app.test_client().post("/api/create",headers={"X-Linh-Studio":"1"},
                         data=dict({"presentation":"demo"},**bad))
                self.assertEqual(resp.status_code,400)
                self.assertTrue(resp.json["error"])

    def test_fk_matches_both_lengths_throughout_reach(self):
        rotate=lambda v,a: np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])@v
        shoulder=np.array([535.,857.])
        elbow=np.array([565.,1264.])
        hand=np.array([657.,1000.])
        for q in np.linspace(0.,1.21,121):
            x,y,a,b=support_ik(q,q*.75,q*.68,-.15*q)
            bent=shoulder+rotate(elbow-shoulder,a)
            result=bent+rotate(hand-elbow,b)
            np.testing.assert_allclose(result,hand+[x,y],atol=1.e-7)
            self.assertGreater(bent[1],result[1])
            self.assertLess(max(abs(a),abs(b)),.24)

    def test_gl_rejection_removes_lift(self):
        image,speech=fixture()
        with patch("direction.check_lift",side_effect=ValueError("bad contact")):
            (shots,_),labels,notes=arrange([image],"tech","Điện thoại Mint",speech,
                                           (720,1280),options(product_interaction="hold"))
        self.assertNotIn("pickup",labels)
        self.assertNotIn("palm",labels)
        self.assertTrue(any("kẹp" in msg for msg in notes))
        self.assertTrue(all(not s.grasp for s in shots))

    def test_untrusted_mask_never_forces_lift(self):
        image,speech=fixture()
        with patch("filming.isolate",return_value=None):
            (shots,_),labels,notes=arrange([image],"tech","Điện thoại Mint",speech,
                                           (720,1280),options(product_interaction="hold"))
        self.assertLessEqual(set(labels),{"photo","table"})
        self.assertTrue(notes)
        self.assertFalse(any(s.interaction or s.pickup for s in shots))

    def test_no_contact_policies_exclude_hand_and_fitted_shots(self):
        image,speech=fixture()
        for policy in ("table","none"):
            (shots,cuts),labels,_=arrange([image],"tech","Điện thoại Mint",speech,
                                           (720,1280),options(product_interaction=policy))
            self.assertEqual(len(cuts),len(shots)+1)
            self.assertLessEqual(set(labels),{"table","photo"})
            self.assertTrue(all(not s.pickup and not s.interaction for s in shots))
            if policy=="none":
                cues=Choreography(speech,(shots,cuts),Performance(speech))
                self.assertEqual(abs(cues.hand).max(),0.)

    def test_eye_lead_intensity_hold_and_return(self):
        image,speech=fixture()
        amplitudes=[]
        for intensity in ("low","natural","expressive"):
            plan,labels,_=arrange([image],"tech","Điện thoại Mint",speech,(720,1280),
                                  options(movement_intensity=intensity))
            cue=Choreography(speech,plan,Performance(speech))
            self.assertEqual(labels.count("pickup"),1)
            action=next(e for e in cue.events if e.get("gesture"))
            self.assertGreater(action["head"]-action["eye"],.09)
            self.assertFalse(any(e.get("gesture") for e in cue.events if e["intent"]=="return"))
            np.testing.assert_allclose(cue.hand[-12:],0.,atol=1.e-8)
            _,track=motion_tracks(plan[0],speech,"friendly",cue)
            turn=np.asarray([s["turn"] for s in track.samples])
            self.assertLessEqual(abs(turn).max(),.195)
            self.assertLess(abs(np.diff(turn,axis=0)).max(),.043)
            self.assertTrue(np.isfinite(track.outputs).all())
            amplitudes.append(cue.hand.max())
        self.assertTrue((np.diff(amplitudes)>0).all())

    def test_no_lip_leak_and_preserve_seal(self):
        _,speech=fixture()
        speech.samples[12000:36000]=0.
        speech.lips[402:406,3]=1.
        saved=speech.samples.copy()
        poses=lip_track(speech,360)
        np.testing.assert_equal(speech.samples,saved)
        self.assertEqual(abs(poses[35:85]).max(),0.)
        self.assertEqual(poses[120,0],0.)
        self.assertEqual(poses[120,3],1.)
        self.assertTrue((poses[:,4]<=poses[:,0]*3.81).all())
