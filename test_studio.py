"""Local tests only. No requests to Google or other external services."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw
from presentation import placement, detail_path, isolate
from products import CATALOG, TIPS

import ai
import cinema
from motion import Action, action_for, performance
from movie import FPS, render, shot_plan
from prepare_models import ROOT
from products import make_review, read_image
from scenes import Camera, plates, sample_shots
from speech import Speech, caption_cues, narrate


class Tests(unittest.TestCase):
    def setUp(self):
        self.client = ai.app.test_client()
        self.headers = {"X-Linh-Studio": "1"}

    def test_grip(self):
        from everyday import grip
        self.assertEqual(grip(0).close,0)
        self.assertLess(grip(0).dx,-600)
        self.assertGreater(grip(3.32).height,210)
        self.assertGreater(grip(3.73).yaw-grip(2.55).yaw,.45)
        self.assertEqual(grip(5.25).height,0.)
        self.assertEqual(grip(5.25).close,1.)
        self.assertEqual(grip(5.76).close,0.)
        self.assertLess(grip(7.).dx,-600)
        trajectory = [grip(t/120) for t in range(860)]
        for g in trajectory:
            if g.height > .001:
                self.assertAlmostEqual(g.close,1.)
                self.assertAlmostEqual(g.dx,0.)
                self.assertLess(abs(g.dy),1.31)
        self.assertTrue(all(g.y==766 and g.x==397 for g in trajectory[:240]))
        self.assertTrue(all(g.y==766 and g.x==411 for g in trajectory[630:]))

    def test_minh_words(self):
        from everyday import Reach
        self.assertEqual(ai.options({"presentation":"minh"})["presentation"],"minh")
        reach = Reach.for_speech([(3.70,3.85,"Đây,")],2.,6.)
        self.assertEqual(reach.frame(0.)[1:],(0.,)*4)
        self.assertEqual(reach.frame(4.)[1:],(0.,)*4)
        self.assertGreater(reach.frame(1.78)[1],.99)
        self.assertGreater(reach.frame(1.78)[2],.98)
        self.assertGreater(reach.frame(1.78)[3],.99)

    def test_minh_photo(self):
        from everyday import review, TableStage, Reach
        from motion import Expression
        img = Image.new("RGB",(540,610),"#159830")
        img.info["product_alpha"] = Image.new("L",img.size,255)
        shots,masked = review([img],(720,1280))
        self.assertTrue(masked)
        self.assertIs(shots[0],shots[-1])
        self.assertLess(shots[0].contact[0],360)
        self.assertEqual(shots[1].image.getpixel((360,555)),(21,152,48))
        cam = Camera()
        try:
            cam.load(shots[0])
            studio = TableStage(cam)
            for t in (0.,1.27,2.92):
                studio.draw("photo",t,(0.,)*6,Expression(),Reach(0.,2.9),shots[0].contact)
                buf = cam.fbo.read(viewport=(444,200,1,1),components=3,alignment=1)
                self.assertGreater(buf[1],buf[0]+95)
        finally:
            cam.close()

    def test_subrip(self):
        from timed import parse_srt
        line="1\r\n00:00:00,140 --> 00:00:01.4\r\n<i>Đây</i>\r\nlà màu xanh.\r\n"
        for codec in ("utf-8-sig","utf-16"):
            self.assertEqual(parse_srt(line.encode(codec)),((.14,1.4,"Đây là màu xanh."),))
        for bad in (line+"\r\n"+line,line.replace("01.4","00.1"),line.replace("00:00:01","00:02:02"),
                    "không có thời gian",line.replace(",140",",9999")):
            with self.assertRaises(ValueError):
                parse_srt(bad.encode("utf8"))

    def test_srt_api(self):
        content="1\n00:00:00,200 --> 00:00:02,253\nBạn thích màu nào?".encode()
        with patch("ai.pool.submit") as submit:
            for extra in ({"srt":(BytesIO(b"bad"),"a.srt")},
                          {"voice":(BytesIO(b"bad"),"file.mp3")},
                          {"srt":(BytesIO(content),"a.srt"),"voice":(BytesIO(b"x"*400),"x.txt")}):
                r=self.client.post("/api/create",data={"sample":"cardigan",**extra},headers=self.headers)
                self.assertEqual(r.status_code,400)
            submit.assert_not_called()
            r=self.client.post("/api/create",data={"sample":"cardigan","srt":(BytesIO(content),"a.srt"),
                               "voice":(BytesIO(b"0"*128),"file.wav")},headers=self.headers)
            self.assertEqual(r.status_code,202)
            ai.capacity.release()
            ai.jobs.pop(r.get_json()["id"])
            opts=submit.call_args.args[-1]
            self.assertEqual(opts["presentation"],"flow")
            self.assertFalse(opts["music"])
            self.assertEqual(opts["timeline"].cues[0][1],2.253)

    def test_timed_voice_and_gaps(self):
        from timed import speech_from_timeline,Timeline,display_cues
        from movie import work_files
        from quality import preflight
        import presenter
        tmp=ROOT/"tmp"
        tmp.mkdir(exist_ok=True)
        cues=((.32,2.11,"Nhìn chiếc tai nghe này."),(3.21,5.40,"Bạn thích phần đệm này không?"))
        with work_files(tmp) as folder,patch("socket.socket.connect",side_effect=AssertionError("Network")):
            speech=speech_from_timeline(Timeline(cues),"friendly","natural",folder,[])
            self.assertAlmostEqual(speech.duration,5.4,places=4)
            self.assertEqual(speech.captions,list(cues))
            self.assertEqual(" ".join(c[2] for c in display_cues(speech))," ".join(c[2] for c in cues))
            np.testing.assert_array_equal(speech.lips[212:320],0)
            self.assertGreater(speech.lips[:,0].max(),.09)
            speech.save(folder/"voice.wav")
            audio=(folder/"voice.wav").read_bytes()
            read=speech_from_timeline(Timeline(cues,audio,".wav"),"friendly","natural",folder,[])
            self.assertFalse((folder/"recording.wav").exists())
            self.assertEqual(read.rate,48000)
            self.assertAlmostEqual(read.duration,5.4,places=3)
            self.assertEqual(read.srt(),speech.srt())
            self.assertGreater(read.lips[:,0].max(),.09)
            np.testing.assert_array_equal(read.lips[212:320],0)
            self.assertTrue(all(a<b for a,b,w in read.words))
            self.assertTrue(all(u[1]<=v[0] for u,v in zip(read.words,read.words[1:])))
            with self.assertRaisesRegex(ValueError,"sau bản thu"):
                speech_from_timeline(Timeline(((0.,9.,"Xin chào."),),audio,".wav"),"friendly","natural",folder,[])
            self.assertFalse((folder/"recording.wav").exists())
            self.assertGreater(len(presenter.Performance(speech).beats),0)

    def test_continuous_take(self):
        from presenter import prepare,Presenter
        from motion import Expression
        from quality import preflight
        speech=narrate(["Nhìn vào đây nhé.","Mình thích phần đệm này.","Bạn chọn màu nào?"])
        im=Image.new("RGB",(640,720),(26,155,93))
        im.info["product_alpha"]=Image.new("L",im.size,255)
        cam=Camera()
        try:
            host,masked=prepare(im,cam.size)
            shots,cuts=shot_plan([host],speech,None)
            self.assertEqual(cuts,[0.,speech.duration])
            self.assertTrue(masked)
            cam.load(host)
            rig=Presenter(cam,speech)
            values=[rig.track.sample(float(t),Expression()) for t in np.arange(0,speech.duration,1/FPS)]
            hand=np.array([p["hand"] for p in values])
            self.assertGreater(hand[:,0].max(),.29)
            self.assertLess(abs(np.diff(hand,axis=0)).max(),.37)
            self.assertGreater(np.max([p["blink"] for p in values]),.77)
            self.assertGreater(np.max([p["gaze"][1] for p in values]),2.)
            rendered=[]
            for index in (0,int(hand[:,0].argmax())):
                rig.draw(index/FPS,speech.pose(index/FPS),Expression())
                buf=cam.fbo.read(components=3,alignment=1)
                rendered.append(np.frombuffer(buf,np.uint8).reshape(1280,720,3)[::-1].copy())
            x,y=rendered
            np.testing.assert_array_equal(x[560:900,190:430],y[560:900,190:430])
            np.testing.assert_array_equal(x[1000:],y[1000:])
            self.assertGreater(abs(x[608:830,505:].astype(float)-y[608:830,505:]).mean(),3.)
        finally:
            cam.close()

    def test_coupling_model(self):
        from coupling import MODEL,follow,spring
        with np.load(MODEL,allow_pickle=False) as data:
            info=json.loads(str(data["stats"]))
        self.assertNotEqual(info["train_actor"],info["test_actor"])
        self.assertEqual(len(info["mae_deg"]),2)
        self.assertTrue(np.all(np.array(info["mae_deg"])<info["neutral_mae_deg"]))
        t=np.arange(105)/30
        head=np.stack((.15*np.sin(t*4),.09*np.sin(t*3),.13*np.cos(t*2.3)),1)
        rest=np.zeros((105,2))
        self.assertEqual(np.max(abs(follow(head*0,rest))),0)
        linked=follow(head,rest)
        self.assertTrue(np.isfinite(linked).all())
        self.assertGreater(np.ptp(linked[:,3:]),.018)
        self.assertGreater(np.ptp(linked[:,:3]),.005)
        self.assertLess(np.abs(np.diff(linked,axis=0)).max(),.04)
        target=np.r_[np.zeros(15),np.ones(45)]
        response=spring(target[:,None],3.1)
        self.assertLess(response[15,0],.5)
        self.assertAlmostEqual(response[-1,0],1.,places=4)

    def test_demo_plan(self):
        from filming import arrange,project_cans
        from timed import parse_srt
        self.assertEqual(ai.options({"presentation":"demo"})["presentation"],"demo")
        # A box, a solid background and an almost flat bar are not headphones.
        for size in ((320,400),(600,53)):
            self.assertIsNone(project_cans(Image.new("RGBA",size,"white")))
        cues=parse_srt((ROOT/"static/linh-demo.srt").read_bytes())
        im=read_image((ROOT/"static/headphones.png").read_bytes())
        words=[(a,b,w) for a,b,c in cues for w in c.split()]
        speech=Speech(np.zeros(round(1000*cues[-1][1])),1000,list(cues),
                      [a for a,b,c in cues],np.zeros((1,6)),words)
        (shots,cuts),angles,warnings=arrange([im],"headphones","Tai nghe",speech,(720,1280))
        self.assertEqual(cuts,[a for a,b,c in cues]+[cues[-1][1]])
        self.assertTrue({"listen","palm","adjust","side","photo"}<=set(angles))
        self.assertIs(shots[0].image,shots[-1].image)
        self.assertGreater(len(warnings),0)
        self.assertEqual(len(shots),len(cuts)-1)

    def test_user_angles_and_large_items(self):
        from filming import arrange
        from presentation import original
        main=Image.new("RGB",(160,320),"gray")
        main.info["product_alpha"]=Image.new("L",main.size,255)
        extra=Image.new("RGB",main.size,"orange")
        size=(720,1280)
        speech=Speech(np.zeros(6100),1000,[],[0.,3.],np.zeros((1,6)),[])
        (shots,_),labels,alerts=arrange([main,extra],"furniture","Ghế",speech,size)
        self.assertEqual(labels,["floor","photo"])
        self.assertEqual(shots[0].portrait,"floor")
        self.assertTrue(np.array_equal(np.asarray(shots[1].image),np.asarray(original(extra,size=size).image)))
        self.assertFalse(any("chưa dùng hết" in a for a in alerts))
        plain=Image.new("RGB",main.size,"white")
        (_, _),labels,alerts=arrange([plain],"headphones","Tai nghe",speech,size)
        self.assertEqual(labels,["table","photo"])
        self.assertTrue(any("Khó tách nền" in a for a in alerts))

    def test_demo_upload(self):
        with patch("ai.pool.submit") as submit:
            result=self.client.post("/api/create",headers=self.headers,data={
                "presentation":"demo","sample":"headphones",
                "srt":(BytesIO(b"1\n00:00:00,000 --> 00:00:02,120\nTai nghe"),"a.srt")})
            self.assertEqual(result.status_code,202)
            ai.capacity.release()
            ai.jobs.pop(result.get_json()["id"])
            self.assertEqual(submit.call_args.args[3]["presentation"],"demo")
            self.assertTrue(submit.call_args.args[3]["timeline"].cues)

    def test_directed_frames(self):
        from movie import local_frames
        from filming import arrange
        im=read_image((ROOT/"static/headphones.png").read_bytes())
        speech=narrate(["Đeo tai nghe nhé."])
        plan,labels,_=arrange([im],"headphones","Tai nghe",speech,(720,1280))
        frames=local_frames(plan[0],None,speech,lambda *a:None,plan=plan)
        try:
            rgb=np.frombuffer(next(frames),np.uint8).reshape(1280,720,4)
            self.assertGreater(rgb[:,:,:3].mean(),40)
            self.assertEqual(labels[0],"listen")
        finally:
            frames.close()

    def test_form(self):
        import re
        page = self.client.get("/").get_data(as_text=True)
        selectors = set(re.findall(r'\$\("([\w-]+)"\)', (ROOT / "static/app.js").read_text(encoding="utf-8")))
        self.assertFalse(selectors - set(re.findall(r' id="([\w-]+)"', page)))
        self.assertIn('for="files"', page)
        with self.client.get("/static/app.js?v=4") as response:
            self.assertEqual(response.mimetype, "text/javascript")
            self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(self.client.post("/api/create").status_code, 403)
        self.assertEqual(self.client.post("/api/create", headers=self.headers, data={}).status_code, 400)
        for _ in range(4):
            invalid = {"images": (BytesIO(b"invalid"), "file.jpg")}
            self.assertEqual(self.client.post("/api/create", headers=self.headers, data=invalid).status_code, 400)

    def test_offline_only(self):
        with patch("ai.pool.submit") as submit:
            for values in ({"engine": "ai", "confirm": "1"}, {"delivery": "wrong"}):
                r = self.client.post("/api/create", headers=self.headers, data=dict(sample="cardigan", **values))
                self.assertEqual(r.status_code, 400)
            submit.assert_not_called()
        page = self.client.get("/").get_data(as_text=True)
        self.assertNotIn('id="engine"',page)
        self.assertIn('id="delivery"',page)
        self.assertIn('/static/khau-hinh.mp4',page)
        with patch("prepare_models.urlopen", side_effect=AssertionError("Network access")):
            ai.prepare()

    def test_visual_dynamics(self):
        from train_dialogue import shots
        with np.load(cinema.DIALOGUE, allow_pickle=False) as weights:
            metrics = json.loads(str(weights["metrics"]))
            self.assertTrue(np.all(np.array(metrics["valid_mae"]) < np.array(metrics["input_mae"])))
        # No training window should cross a cut, even when the next face is close.
        t = np.arange(90)
        track = np.column_stack((t, 105+0*t, 10+50*(t>=40), t*0, .1*np.sin(t/3), .4+t*0))
        self.assertEqual([len(s) for s in shots(track)], [40,50])
        curve = np.zeros((1,6), dtype="f4")
        self.assertTrue(np.isfinite(cinema.phrasing(curve,np.ones(1))).all())

    def test_acoustic_head_motion(self):
        from prosody import fundamental
        rate = 16000
        t = np.arange(rate*6)/rate
        def voice(frequency):
            a = .35*np.sin(2*np.pi*np.cumsum(frequency)/rate)
            a[(t<.18)|((t>2.1)&(t<3.8))|(t>5.6)] = 0.
            return Speech(a, rate, [], [0.], np.zeros((600,6)))
        speech = voice(np.full_like(t, 240.))
        f0 = fundamental(speech.samples, rate, len(speech.lips))
        self.assertLess(abs(np.median(f0[30:160])-240.), 5.)
        self.assertFalse(np.any(f0[245:360]))
        def track(s):
            return np.array([(p.pitch,p.yaw,p.roll,p.carry) for p in performance(s,FPS)])
        neutral = track(speech)
        self.assertEqual(neutral.shape, (180,4))
        self.assertGreater(np.ptp(neutral[:,2]), .14)
        np.testing.assert_allclose(neutral[96:104],0.,atol=.002)
        changing = track(voice(240+45*np.sin(t*4)))
        self.assertGreater(np.max(abs(changing[:,0]-neutral[:,0])),.03)
        self.assertLess(np.max(abs(np.diff(changing,axis=0))),.065)
        silent = Speech(np.zeros(160), rate, [], [0.], np.zeros((1,6)))
        np.testing.assert_array_equal(track(silent),np.zeros((1,4)))

    def test_skull_stable_when_speaking(self):
        from motion import Expression, wearer
        frame = Image.open(ROOT/"static/linh.png").convert("RGB").resize((941,1672))
        cam = Camera()
        try:
            cam.load(wearer(frame,"top",""), Action(2.,3.,.45,.51))
            def pixels(expression, lips):
                cam.draw(.5,0,.8,lips,expression)
                rgb = np.frombuffer(cam.fbo.read(components=3,alignment=1),np.uint8)
                return rgb.reshape(1280,720,3)[::-1].astype(float)
            still = pixels(Expression(),(0.,)*6)
            for direction in (-1,1):
                rotation = Expression(pitch=-.064,yaw=.102*direction,roll=.127*direction)
                closed = pixels(rotation,(0.,)*6)
                vowel = pixels(rotation,(1.,.85,.05,0.,.6,0.))
                delta = np.abs(vowel-closed)
                # At identical gaze and orientation, jaw motion cannot shift
                # the eyes, forehead or nose bridge, even on rounded vowels.
                self.assertLess(delta[228:370,264:469].max(),2.)
                self.assertGreater(delta[388:488,294:464].mean(),5.)
                self.assertGreater(abs(closed-still)[237:364,258:490].mean(),8.)
        finally:
            cam.close()

    def test_head_surfaces(self):
        with np.load(ROOT/"assets/head_geometry.npz", allow_pickle=False) as data:
            keys = {"palm","front","floor","body","table"}
            for key in ("cardigan","headphones"):
                for shot in plates([], "", "", key):
                    if shot.mouth[2]:
                        keys.add(shot.surface or shot.portrait)
                        self.assertEqual(shot.surface, shot.crop((1,1,350,490)).surface)
            self.assertEqual(len(keys),11)
            for key in keys:
                self.assertEqual(data[key].shape, (192,192))
                self.assertTrue(np.isfinite(data[key]).all())
                self.assertTrue(.7 < data[key+"_pivot"][2] < 1.8)

    def test_face_reactions(self):
        talk = narrate(["Bạn có nghe thấy không?", "Ồ, mình thấy rồi."])
        poses = list(performance(talk,FPS))
        self.assertGreater(max(p.attention for p in poses), .8)
        self.assertGreater(max(p.intake for p in poses), .9)
        self.assertGreater(max(abs(p.refocus) for p in poses), .65)
        self.assertEqual(len(poses), int(np.ceil(FPS*talk.duration)))
        # Eye motion leads the head rather than moving with it as a single unit.
        cut = round(FPS*talk.cuts[1])
        samples = poses[cut:cut+18]
        self.assertLess(np.argmax([abs(p.refocus) for p in samples]),
                        np.argmax([abs(p.incline) for p in samples]))

    def test_voice_controls(self):
        from speech import voice
        with np.load(cinema.WEIGHTS, allow_pickle=False) as model:
            metrics=json.loads(str(model["metrics"]))
            self.assertTrue(np.all(np.array(metrics["test_mae"]) < np.array(metrics["constant_mae"])))
        chunk = next(voice().synthesize("Ba mẹ mua một bộ váy, Bi vui quá!", include_alignments=True))
        codes, _ = cinema.align(chunk)
        muscle = cinema.articulation(chunk, "friendly")
        self.assertEqual(muscle.shape,(len(codes),6))
        self.assertTrue(np.all((muscle>=0)&(muscle<=1)))
        self.assertGreater((codes==2).sum(),3)
        self.assertTrue(np.all(muscle[codes==2,0]==0.))
        self.assertTrue(np.all(muscle[codes==2,4]==0.))
        self.assertGreater(muscle[codes==12,1].mean(),muscle[codes==9,1].mean()+.1)
        self.assertGreater(muscle[codes==9,2].mean(),muscle[codes==12,2].mean()+.1)
        self.assertGreater(muscle[codes==3,5].max(),.14)

    def test_local_delivery(self):
        with patch("speech.articulation", wraps=cinema.articulation) as forward:
            track = narrate(["Bây giờ thử nhé.", "Bạn thấy sao?"], "friendly", "soft")
        self.assertGreaterEqual(forward.call_count,2)
        self.assertEqual(track.pose(0.), (0.,)*6)
        self.assertEqual(track.pose(track.duration), (0.,)*6)
        self.assertTrue(np.all(track.lips[:20]==0))
        self.assertLessEqual(track.lips[:,0].max(),.78+.001)

    def test_categories(self):
        for key, category in [("headphones", "headphones"), ("cardigan", "top")]:
            im = read_image((ROOT / "static" / f"{key}.png").read_bytes())
            _, lines, group = make_review([im])
            self.assertEqual(group, category)
            self.assertTrue(lines)
            self.assertEqual(len(list(sample_shots(key))), 4)

    def test_captions(self):
        text = "Cùng Linh thử chiếc áo mới này với quần bò xanh nhé!"
        cues = list(caption_cues(text, .1, 3.6, []))
        self.assertEqual(" ".join(c[2] for c in cues), text)
        self.assertTrue(all(a < b for a, b, _ in cues))

    def test_lips_and_gesture(self):
        speech = narrate(["Áo màu hồng, cùng thử nhé."])
        self.assertEqual(speech.pose(0), (0.,)*6)
        self.assertGreater(speech.lips[:, 0].max(), .4)
        self.assertEqual(speech.pose(speech.duration), (0.,)*6)
        image = read_image((ROOT / "static/cardigan.png").read_bytes())
        shots = plates([image], "top", "Áo len", None)
        self.assertEqual(shots[2].interaction, "collar")
        cam = Camera()
        try:
            cam.load(shots[0])
            closed = np.asarray(cam.frame(.5, 0, .6), dtype=float)
            opened = np.asarray(cam.frame(.5, 0, .6, (.8, .1)), dtype=float)
            self.assertGreater(np.abs(closed-opened)[395:465,320:434].mean(), 6)
            cam.load(shots[2])
            touched = np.asarray(cam.frame(.5, 2, 4.), dtype=float)
            # Exercise the fast-reach exposure, then draw a normal frame again.
            cam.load(shots[2], Action(1.2, 2., .5, .62))
            cam.draw(.3, 2, .95, (.25, .1), next(performance(speech, FPS)), 1/FPS)
            exposure = np.frombuffer(cam.fbo.read(components=3), dtype=np.uint8)
            self.assertGreater(exposure.std(), 15.)
            cam.load(shots[2])
            cam.arm = None
            still = np.asarray(cam.frame(.5, 2, 4.), dtype=float)
            self.assertGreater(np.abs(touched-still)[460:680,85:290].mean(), 10)
        finally:
            cam.close()

    def test_motion_timing(self):
        # 30 fps rarely lands on one of the 100 Hz articulation ticks.
        lips = np.array([[0., 0.], [0., 0.], [.2, .4], [.6, .6]], dtype="f4")
        speech = Speech(np.zeros(400), 100, [], [0., .3, 3.1, 3.9], lips)
        np.testing.assert_allclose(speech.pose(0.), (.4, .5))
        self.assertEqual(FPS, 30)
        shots, cuts = shot_plan(list(range(4)), speech, None)
        self.assertEqual(shots, [0, 2])
        self.assertTrue(all(np.diff(cuts) >= 1.25))
        self.assertEqual(cuts[-1], speech.duration)
        shots, cuts = shot_plan(list(range(8)), speech, None)
        self.assertEqual(len(cuts), len(shots) + 1)
        self.assertTrue(all(np.diff(cuts) > 0))

    def test_gesture_timing(self):
        shot = plates([], "top", "", "cardigan")[0]
        for tone in ("friendly", "elegant", "lively"):
            for length in (1.25, 3., 8.):
                action = action_for(shot, 0., length, [(0., length, "Nhìn kĩ nhé.")], tone)
                self.assertAlmostEqual(action.hold(0), 0.)
                self.assertAlmostEqual(action.hold(length), 0.)
                self.assertLess(action.contact, action.release)
                self.assertAlmostEqual(action.hold(action.contact), 1.)
                self.assertAlmostEqual(action.hold(action.release), 1.)
                self.assertLess(action.lift, .8)
        early = action_for(shot, 0., 5., [(1., 1.2, "nhìn")], "friendly")
        late = action_for(shot, 0., 5., [(2., 2.2, "nhìn")], "friendly")
        self.assertAlmostEqual(late.contact-early.contact, 1.)

    def test_portrait_textures(self):
        with np.load(ROOT / "assets/expressions.npz", allow_pickle=False) as atlas:
            for pose in ("palm", "table", "floor", "body"):
                self.assertEqual(atlas[pose+"_mouth"].shape, (4,92,128,3))
                self.assertEqual(atlas[pose+"_eyes"].shape, (3,88,200,3))
            for sample in ("cardigan", "headphones"):
                for shot in plates([], "", "", sample):
                    if shot.portrait:
                        mouth = atlas[shot.portrait+"_mouth"]
                        eyes = atlas[shot.portrait+"_eyes"]
                        self.assertEqual(mouth.shape, (7, 92, 128, 3))
                        self.assertEqual(eyes.shape, (3, 88, 200, 3))
                        self.assertFalse(np.array_equal(mouth[0], mouth[4]))
                        self.assertFalse(np.array_equal(eyes[0], eyes[2]))

    def test_catalog_and_layouts(self):
        self.assertEqual(set(CATALOG), set(TIPS))
        page = self.client.get("/").get_data(as_text=True)
        for key in CATALOG:
            self.assertIn(f'value="{key}"', page)
        with patch("products.recognizer") as net:
            for name, category, mode in [
                    ("Ghế sofa màu xám", "furniture", "floor"), ("Tủ lạnh", "appliance", "floor"),
                    ("Máy xay sinh tố", "appliance", "table"), ("Bàn phím", "tech", "table"),
                    ("Serum", "beauty", "palm"), ("Balo", "bag", "table"),
                    ("Sách", "stationery", "table"), ("Xe đạp", "sports", "floor"),
                    ("Mũ bảo hiểm", "sports", "table"), ("Nón", "accessory", "wear"),
                    ("Kính mắt", "accessory", "wear"), ("Máy tính xách tay", "tech", "table")]:
                with self.subTest(name=name):
                    title, _, group = make_review([], name=name, script="Xem thử nhé.")
                    self.assertEqual(group, category)
                    self.assertEqual(placement(group, title), mode)
            net.assert_not_called()
        self.assertEqual(placement("other", "Vật lạ"), "photo")
        self.assertEqual(placement("other", "Vật lạ", "table"), "table")
        self.assertEqual(placement("headphones", "Tai nghe", "photo"), "photo")
        with self.assertRaises(ValueError):
            ai.options({"presentation": "invalid"})

    def test_actual_alpha_and_trace(self):
        im = Image.new("RGBA", (140, 120))
        draw = ImageDraw.Draw(im)
        draw.rectangle((20,10,119,109), fill=(60, 95, 110, 255))
        draw.rectangle((50,35,89,80), fill=(0,0,0,0))
        data = BytesIO()
        im.save(data, "PNG")
        photo = read_image(data.getvalue())
        with patch("scenes.predict", side_effect=AssertionError("Already isolated")) as model:
            item = isolate(photo, model)
            self.assertEqual(item.size, (100,100))
            self.assertEqual(item.getpixel((50,50))[3], 0)
            for category in CATALOG:
                a, b = detail_path(item, category)
                for u, v in np.linspace(a, b, 10):
                    self.assertGreater(item.getpixel((int(u*100), int(v*100)))[3], 0, category)
            for mode, gesture in (("table",9), ("floor",10), ("palm",2)):
                actual = []
                shots = plates([photo,photo], "other", "Vật lạ", None, mode, actual.append)
                self.assertEqual(len(shots), 5)
                self.assertEqual(actual, [mode])
                self.assertEqual(shots[0].gesture, gesture)
                self.assertEqual(shots[-2].interaction, "point")

    def test_unsuitable_cutouts(self):
        blank = Image.new("RGB", (500, 100), "white")
        dark = blank.copy()
        ImageDraw.Draw(dark).rectangle((120,20,430,70), fill="#444466")
        for im in (blank, dark):
            with patch("scenes.predict", return_value=np.zeros((320,320), "f4")):
                actual = []
                shots = plates([im], "top", "Áo", None, "auto", actual.append)
                self.assertEqual(actual, ["photo"])
                self.assertIsNotNone(shots[0].overlay)
                self.assertEqual(shots[1].gesture, 0)
                self.assertEqual(shots[1].image.getpixel((360,555)), im.getpixel((250,50)))
        with patch("scenes.predict", side_effect=AssertionError("No segmentation")):
            self.assertEqual(plates([dark], "other", "Vật lạ", None)[0].gesture, 9)

    def test_palm_keeps_product_edges_straight(self):
        from motion import Expression
        from scenes import on_body
        box = Image.new("RGBA",(315,436),(0,36,248,255))
        cam = Camera()
        try:
            for shot in on_body(box, "palm", "", "phone"):
                cam.load(shot, Action(1.,2.,.55,.58))
                cam.arm = None  # Measure the whole box without the pointing finger.
                for t in (0.,1.5,3.):
                    cam.draw(t/3,0,t,(.4,.1),Expression(roll=.12,carry=-.10))
                    pixels = np.frombuffer(cam.fbo.read(components=3,alignment=1), np.uint8)
                    rgb = pixels.reshape(1280,720,3)
                    blue = (rgb[:,:,2]>209)&(rgb[:,:,0]<35)&(rgb[:,:,1]<73)
                    y,x = np.where(blue)
                    self.assertLess(x.max(),719)
                    rows = np.arange(y.min()+20,y.max()-20)
                    right = 719-blue[rows,::-1].argmax(axis=1)
                    line = np.polyval(np.polyfit(rows,right,1),rows)
                    self.assertLess(abs(line-right).max(),1.6)
        finally:
            cam.close()

    def test_rigid_display_and_contact(self):
        item = Image.new("RGB", (260,220), "#185a9d")
        item.info["product_alpha"] = Image.new("L", item.size, 255)
        shots = plates([item], "shoes", "Giày", None)
        cam = Camera()
        try:
            timing = Action(1., 2., .5, .5)
            cam.load(shots[0], timing)
            still = np.array(cam.frame(.5, 0, 0.), float)
            reached = np.array(cam.frame(.5, 0, 1.45), float)
            np.testing.assert_allclose(still[700:900,210:410], reached[700:900,210:410], atol=1)
            self.assertGreater(np.abs(still-reached)[550:815,500:690].mean(), 1.)
            with patch("scenes.predict", side_effect=AssertionError("Flat product shot")):
                cam.load(shots[-2], timing)
                for t, target in zip((1.,2.), shots[-2].trace):
                    cam.frame(.5, 2, t)
                    np.testing.assert_allclose(cam.arm.prog["anchor"].value, target, atol=.01)
        finally:
            cam.close()

    def test_upload(self):
        with patch("ai.pool.submit") as submit:
            with (ROOT / "static/headphones.png").open("rb") as stream:
                result = self.client.post("/api/create", headers=self.headers,
                                          data={"images": (stream, "ảnh sản phẩm.png"), "presentation": "photo"})
            self.assertEqual(result.status_code, 202)
            ai.capacity.release()
            key = result.get_json()["id"]
            ai.jobs.pop(key)
            self.assertEqual(submit.call_args.args[1], key)
            self.assertEqual(len(submit.call_args.args[2]), 1)
            self.assertIsNone(submit.call_args.args[3]["sample"])
            self.assertEqual(submit.call_args.args[3]["presentation"], "photo")

    def test_native_and_controls(self):
        from quality import PROFILES
        defaults = ai.options({})
        self.assertEqual(PROFILES[defaults["quality"]],((1080,1920),10))
        self.assertTrue(defaults["faithful"] and defaults["highlight"])
        with self.assertRaises(ValueError):
            ai.options({"quality":"unsupported"})
        cam = Camera((1080,1920))
        try:
            source = read_image((ROOT/"static/headphones.png").read_bytes())
            source.info["product_alpha"] = Image.new("L",source.size,255)
            shots = plates([source],"headphones","Tai nghe",None,size=(1080,1920),faithful=True)
            self.assertEqual(shots[0].gesture,9)
            self.assertEqual(shots[0].overlay.size,(1080,1920))
            self.assertEqual(shots[-1].source_id,id(shots[0].image))
            self.assertEqual(shots[1].image.size,(1080,1920))
            self.assertEqual(cam.rgb.size,cam.fbo.size)
            self.assertEqual(cam.fbo.size,(1080,1920))
            cam.load(shots[0])
            self.assertEqual(cam.frame(.5,0).size,(1080,1920))
        finally:
            cam.close()

    def test_caption_highlights(self):
        from subtitles import write_captions,layout,font
        from movie import work_files
        text = "Một lần nhìn gần. Bạn thấy gì?"
        s = narrate(["Một lần nhìn gần.","Bạn thấy gì?"])
        self.assertEqual(" ".join(w for _,_,w in s.words), text)
        self.assertLess(s.captions[0][1],s.cuts[1])
        (ROOT/"tmp").mkdir(exist_ok=True)
        with work_files(ROOT/"tmp") as d:
            path = d/"captions.ass"
            write_captions(path,s.captions,words=s.words)
            events = [v for v in path.read_text(encoding="utf8").splitlines() if v.startswith("Dialogue:")]
            self.assertEqual(len(events),len(s.words))
            for event,(a,b,w) in zip(events,s.words):
                self.assertIn(r"{\1c&H54E6FF&}"+w,event)
                self.assertLessEqual(event.count(r"\N"),1)
            write_captions(path,s.captions,words=s.words,highlight=False)
            self.assertNotIn("54E6FF",path.read_text(encoding="utf8"))
            tokens=["W"*27,"ạ"]
            size,idx=layout(tokens)
            self.assertEqual(idx,1)
            self.assertLessEqual(font(size).getlength(tokens[0]),820)

    def test_acoustic_gate_and_mix(self):
        from speech import mix_audio,envelope
        from motion import drive, Expression
        voice=narrate(["Ba mẹ mua áo.", "Mình thích quá!"])
        envelope_track=envelope(voice.samples,voice.rate)
        near=np.convolve(np.pad((envelope_track>.002).astype(float),8),np.ones(17),"valid")
        self.assertTrue(np.all(voice.lips[near==0]==0))
        program={}
        drive(program,1.,.5,0,(0.,)*6,Expression(intake=1.),None,1,Action(1.,2.,.5,.5))
        self.assertEqual(program["mouthPose"],(0.,0.))
        self.assertLessEqual(abs(mix_audio(voice.samples*9,voice.rate,True)).max(),.851)
        with self.assertRaises(ValueError):
            mix_audio(np.zeros(2000),voice.rate,False)

    def test_audit_detects_bad_frames(self):
        from quality import visual_check,preflight
        frames=np.full((70,128,72,3),100,np.uint8)
        warnings=[]
        visual_check(frames,30,[0,2.33],warnings)
        self.assertTrue(any("đứng hình" in w for w in warnings))
        frames[14]=250
        warnings=[]
        visual_check(frames,30,[0,2.33],warnings)
        self.assertTrue(any("nhấp nháy" in w for w in warnings))
        frames[16]=0
        with self.assertRaises(RuntimeError):
            visual_check(frames,30,[0,2.33],[])
        s = Speech(np.zeros(100),100,[(0,.5,"A")],[0],np.zeros((100,6)))
        with self.assertRaisesRegex(ValueError,"thiếu từ"):
            preflight(s,["B"],[],[],[],None,None)

    def test_review_and_cut_rhythm(self):
        image=Image.new("RGB",(200,200),"#af5566")
        note="Có hai ngăn."
        _,lines,group=make_review([image],name="Túi xách",notes=note+" "+note)
        self.assertEqual(lines.count(note),1)
        self.assertTrue(lines[-1].endswith("?"))
        self.assertLessEqual(len(lines[0].split()),8)
        s=Speech(np.zeros(3200),100,[(i,i+1,"A") for i in range(32)],[0.],np.zeros((3200,6)))
        shots,cuts=shot_plan(list(range(4)),s,None)
        self.assertEqual(len(cuts),len(shots)+1)
        self.assertLessEqual(max(np.diff(cuts)),4.5)
        self.assertTrue(all(a!=b for a,b in zip(shots,shots[1:])))

    def test_offline_video(self):
        im = read_image((ROOT / "static/headphones.png").read_bytes())
        tmp = ROOT / "tmp"
        tmp.mkdir(exist_ok=True)
        dest = tmp / f"{uuid4().hex}.mp4"
        try:
            with patch("socket.socket.connect", side_effect=AssertionError("Network access")):
                render([im], "Tai nghe", ["Bạn nghe rõ không?"], dest, group="headphones", delivery="clear")
            meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(dest)]))
            video, audio = meta["streams"]
            self.assertEqual((video["width"],video["height"],video["pix_fmt"]),(1080,1920,"yuv420p"))
            self.assertEqual(int(audio["sample_rate"]),48000)
            self.assertEqual([video["codec_name"], audio["codec_name"]], ["h264", "aac"])
            self.assertEqual(video["r_frame_rate"], "30/1")
            self.assertLess(abs(float(video["duration"]) - float(audio["duration"])), .05)
            self.assertTrue(dest.with_suffix(".srt").read_text(encoding="utf-8").strip())
        finally:
            for suffix in (".jpg", ".srt", ".mp4"):
                dest.with_suffix(suffix).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
