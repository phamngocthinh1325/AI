"""Recovery, isolation, request replay and trained trajectory regression."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import hashlib
import json
import threading

import numpy as np
from PIL import Image

import ai
from checkpoints import Journal, read, write
from reach_model import inputs, infer, load, trajectory, TYPES

KEY = "a"*32
HEADERS = {"X-Linh-Studio":"1","Idempotency-Key":"upload-again"}


class Recovery(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path=Path(temp.name)
        for ctx in (patch.multiple(ai, OUTPUT=path, jobs={}, requests_by_token={},
                                   capacity=threading.BoundedSemaphore(1)),
                    patch.dict(ai.app.config,DURABLE=True)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.client=ai.app.test_client()
        self.cp=Journal(path,KEY)
        self.image=Image.new("RGB",(150,180),"white")
        self.image.info["product_alpha"]=Image.new("L",self.image.size,180)

    def test_damage_keeps_valid_parent_and_rebuilds_children(self):
        cp=self.cp
        cp.begin([self.image],ai.options({}))
        cp.script(lambda:("Mint",["Xanh"],"tech"))
        cp.meta["stages"]["audio"]={"voice.npz":"broken"}
        cp.save(blocks=[dict(name="chunk0000.mkv",frames=60,sha="invalid")])
        cp.file("script.json").write_bytes(b"broken")
        images,_=cp.open()
        self.assertEqual(list(cp.meta["stages"]),["product"])
        self.assertEqual(cp.meta["blocks"],[])
        self.assertEqual(images[0].info["product_alpha"].getpixel((0,0)),180)
        self.assertEqual(cp.script(lambda:("Mint",["Xanh"],"tech"))[0],"Mint")
        self.assertEqual(cp.script(lambda:self.fail("repeated script"))[0],"Mint")

    def test_product_integrity_and_model_version(self):
        cp=self.cp
        cp.begin([self.image],ai.options({}))
        record=read(cp.state)
        record["versions"]["schema"]=0
        write(cp.state,record)
        with self.assertRaisesRegex(ValueError,"phiên bản"):
            cp.open()
        record["versions"]["schema"]=2
        write(cp.state,record)
        cp.file("images.npz").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError,"tải lại"):
            cp.open()
        with self.assertRaises(ValueError):
            cp.file("../job.json")
        with self.assertRaises(ValueError):
            Journal(ai.OUTPUT,".." + KEY)

    def test_cancel_and_recovery_lock(self):
        cp=self.cp
        peer=Journal(ai.OUTPUT,"b"*32)
        for entry in (cp,peer):
            entry.begin([self.image],ai.options({}))
        ai.restore_queue()
        self.assertEqual(len(self.client.get("/api/recovery").json),2)
        def cancel():
            return self.client.post("/api/recovery/"+KEY,headers=HEADERS,data={"action":"cancel"})
        with cp.claim():
            self.assertEqual(cancel().status_code,409)
        self.assertTrue(cp.state.exists())
        with patch.object(Journal,"clear",side_effect=PermissionError):
            self.assertEqual(cancel().status_code,409)
        self.assertEqual(read(cp.state)["state"],"cancelled")
        self.assertEqual(self.client.post("/api/recovery/"+KEY,headers=HEADERS,
                                          data={"action":"resume"}).status_code,409)
        self.assertEqual(cancel().status_code,200)
        self.assertFalse(cp.root.exists())
        self.assertTrue(peer.state.exists())

    def test_published_replay_after_restart_is_private(self):
        with ai.app.test_request_context("/api/create",method="POST",data={"sample":"headphones"}):
            digest=ai.upload_digest()
        token=hashlib.sha256(HEADERS["Idempotency-Key"].encode()).hexdigest()
        out=ai.OUTPUT/(KEY+".mp4")
        for ext in (".mp4",".jpg",".srt"):
            out.with_suffix(ext).write_bytes(b"fixture")
        ai.publish(out,dict(id=KEY,checks={"frames":90},_request=[token,digest.hex()]))
        self.cp.begin([self.image],ai.options({}))
        ai.restore_queue()
        self.assertFalse(self.cp.root.exists())
        with patch.object(ai.pool,"submit") as submit:
            self.assertEqual(self.client.post("/api/create",headers=HEADERS,
                             data={"sample":"headphones"}).json,{"id":KEY})
            self.assertEqual(self.client.post("/api/create",headers=HEADERS,
                             data={"sample":"cardigan"}).status_code,409)
            submit.assert_not_called()
        self.assertNotIn("_request",self.client.get("/api/history").json[0])
        self.assertNotIn("_request",self.client.get("/api/job/"+KEY).json)


class Transparency(TestCase):
    def test_no_edge_streaks_on_tightly_cropped_photo(self):
        from products import read_image
        from presentation import original
        photo=read_image((Path(__file__).parent/"assets"/"mint.png").read_bytes())
        result=original(photo).image
        self.assertGreater(np.asarray(result)[20:110].min(),150)
        self.assertLess(np.ptp(np.asarray(result)[40,:,0]),35)
        expected=np.array(photo.getpixel((photo.width//2,photo.height//3)))
        actual=np.array(result.getpixel((360,205+700//3)))
        self.assertLess(abs(expected-actual).max(),3)


class Training(TestCase):
    def test_decoded_missing_product_is_rejected(self):
        from quality import verify_pickup
        from pickup import shot_for
        shot=shot_for(Image.new("RGBA",(180,345),"white"),"phone")
        frames=np.full((90,128,72,3),255,dtype=np.uint8)
        report=verify_pickup(frames,30,0,3,shot)
        self.assertGreater(report["samples"],80)
        self.assertEqual(report["max"],0.)
        frames[27:36]=0
        with self.assertRaisesRegex(RuntimeError,"ảnh gốc"):
            verify_pickup(frames,30,0,3,shot)

    def test_pad_contact_is_anchored_until_release(self):
        from filming import pad_motion, pad_track
        from motion import Action
        self.assertIsNotNone(pad_track())
        action=Action(1.,2.,.75,.82)
        samples=np.array([pad_motion(action,t) for t in np.arange(91)/30])
        np.testing.assert_allclose(samples[32:61],1.,atol=1e-6)
        np.testing.assert_allclose(samples[[0,-1]],0.)
        self.assertTrue((np.diff(samples[:31,0])>=0).all())
        self.assertTrue((np.diff(samples[60:,0])<=0).all())
        self.assertLess(abs(np.diff(samples[:,0])).max(),.15)
        self.assertGreater(abs(samples[16,0]-action.hold(16/30)),.001)

    def test_independent_splits_and_gate(self):
        root=Path(__file__).parent/"assets"
        report=json.loads((root/"reach_metrics.json").read_text())
        ids=sum(report["splits"],[])
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual([n for n,_ in report["counts"]],[288,144,141])
        self.assertGreater(report["activated"],0)
        self.assertEqual(json.loads((root/"reach_joint.json").read_text())["activated"],0)
        self.assertLess(report["test_candidate"]["aperture_mae_cm"],report["test_base"]["aperture_mae_cm"])

    def test_frozen_wrist_and_grasp_conditioning(self):
        curves=[]
        for name in TYPES:
            old,new=[infer(inputs(name),load(mode)) for mode in ("base","best")]
            np.testing.assert_allclose(old[:,:2],new[:,:2],atol=1e-10)
            self.assertGreater(np.abs(old[:,2:]-new[:,2:]).max(),.05)
            curve=trajectory(name)
            np.testing.assert_allclose(curve[-1],[1,1,0,0,0,0],atol=1e-8)
            self.assertTrue((np.diff(curve[:,:2],axis=0)>=0).all())
            curves.append(curve[:,2:])
        self.assertGreater(np.std(curves,axis=0).max(),.02)
