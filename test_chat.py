"""Tests of project memory, model gates, uploads and renderer boundaries."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

import ai
import chat_providers
from chat_director import interpret
from intent_model import PATH, classify
from pilot.train_intent import TEST
from studio_brief import finish, validate
from test_reliability import photo


class Intent(unittest.TestCase):
    def test_raw_model_and_safety_layer(self):
        result=json.loads((ai.ROOT/"pilot/intent_report.json").read_text("utf8"))
        self.assertEqual(sha256(PATH.read_bytes()).hexdigest(),result["sha256"])
        predictions={k:sum(classify(t)[0]==k for t in v.split("|")) for k,v in TEST.items()}
        self.assertEqual(result["correct"],predictions)
        self.assertGreaterEqual(sum(predictions.values()),36)
        for text in TEST["QUESTION"].split("|")+[
            "Bạn có thể tạo những loại video nào?", "Làm thế nào để dựng video",
            "Can you create a product video?", "đừng tạo video",
            "Không tạo video, chỉ hỏi cách mặc áo", "Tôi chưa muốn làm video",
            "Có thể tạo được video không", "How can I make a video?"]:
            self.assertEqual(interpret(text,{},True)["intent"],"QUESTION",text)
        self.assertEqual(interpret("Has rendering finished?",{},False)["intent"],"STATUS")

    def test_directions_not_dialogue(self):
        d=interpret("Create a video. Have Linh hold the phone. Do not bring it to her face. Script: Xin chào, bạn nhé!",{},True)
        self.assertEqual(d["form"]["script"],"Xin chào, bạn nhé!")
        self.assertIn("grip",d["actions"])
        self.assertIn("ear",d["negative_constraints"])
        self.assertEqual(d["form"]["name"],"điện thoại")
        self.assertTrue(interpret("Tạo video cho Linh bước vào khung hình",{},True)["blocked"])
        self.assertEqual(interpret("Tạo video giới thiệu tủ lạnh",{},True)["form"]["name"],"tủ lạnh")
        self.assertIn("wear",interpret("Tạo video Linh mặc áo và chỉnh cổ áo.",{},True)["actions"])

    def test_scene_edit_and_voice(self):
        d=interpret("Cho Linh cầm điện thoại. Kịch bản: Một. Hai. Ba.",{},True)
        d["scenes"]=[dict(dialogue=s) for s in ("Một.","Hai.","Ba.")]
        e=interpret("Sửa cảnh 2: Minh có thích không?",d,True)
        self.assertEqual(e["form"]["script"],"Một.\nMinh có thích không?\nBa.")
        self.assertEqual(e["form"]["presentation"],"demo")
        self.assertEqual(e["actions"],d["actions"])
        with self.assertRaises(ValueError):
            interpret("Sửa cảnh 5: Lời mới",d,True)
        voice=interpret("Giữ nguyên mọi thứ nhưng đổi sang giọng nhẹ nhàng.",d,True)
        self.assertEqual(voice["form"]["delivery"],"soft")
        for key,value in d["form"].items():
            if key not in ("delivery","tone"):
                self.assertEqual(voice["form"][key],value,key)
        self.assertEqual(voice["actions"],d["actions"])
        self.assertIn("grip",interpret("Không cầm sản phẩm",d,True)["negative_constraints"])

    def test_no_implicit_network_or_provider_commands(self):
        with patch("chat_providers.requests.Session.post") as post, patch.dict(os.environ,LINH_LLM_PROVIDER="offline"):
            d=interpret("Tạo video giới thiệu áo",{},True)
            chat_providers.assist(d,"tạo video")
            post.assert_not_called()
            os.environ.update(LINH_LLM_PROVIDER="openai-compatible",LINH_LLM_MODEL="foo",LINH_LLM_BASE_URL="https://example.com/v1")
            chat_providers.assist(d,"message")
            post.assert_not_called()
            os.environ["LINH_LLM_BASE_URL"]="http://127.0.0.1:8000/v1"
            response=post.return_value.__enter__.return_value
            response.status_code=200
            response.iter_content.return_value=[b'{"choices":[{"message":{"content":"[\\"grip\\"]"}}]}']
            chat_providers.assist(d,"message")
            self.assertNotIn("grip",d["actions"])
            response.iter_content.return_value=[b'{"choices":[{"message":{"content":"[\\"closeup\\"]"}}]}']
            chat_providers.assist(d,"message")
            self.assertIn("closeup",d["actions"])
            self.assertFalse(post.call_args.kwargs["allow_redirects"])


class Chat(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ,LINH_LLM_PROVIDER="offline"))
        self.enterContext(patch.dict(ai.app.config,DURABLE=False,TESTING=True))
        for k,v in dict(OUTPUT=self.root,jobs={},requests_by_token={},capacity=threading.BoundedSemaphore(3)).items():
            self.enterContext(patch.object(ai,k,v))
        self.submit=self.enterContext(patch.object(ai.pool,"submit"))
        self.c=ai.app.test_client()
        self.h={"X-Linh-Studio":"1"}
        self.api="/api/chat/projects"
        self.url=self.new()

    def new(self):
        return self.api+"/"+self.c.post(self.api,headers=self.h).json["id"]

    def send(self,msg,url=None,key=None,**kwargs):
        return self.c.post((url or self.url)+"/messages",headers={**self.h,"Idempotency-Key":key or uuid4().hex},
                           data=dict(message=msg,**kwargs))

    def picture(self):
        return (BytesIO(photo()),"test.png")

    def test_no_effect_and_project_isolation(self):
        for message,expected in [("Bạn có thể tạo những loại video nào?","QUESTION"),
                                 ("Tiến độ?","STATUS"),("Mở lịch sử","HISTORY")]:
            r=self.send(message)
            self.assertEqual(r.json["messages"][-1]["intent"],expected)
        self.assertEqual(self.c.get(self.new()).json["messages"],[])
        self.assertEqual(len(self.c.get(self.url).json["messages"]),6)
        self.submit.assert_not_called()
        self.assertEqual(self.c.post(self.api).status_code,403)
        self.assertEqual(self.c.get(self.api+"/fake").status_code,404)

    def test_follow_up_replay_and_conflict(self):
        self.assertTrue(self.send("Tạo video cho Linh mặc áo thun").json["pending"])
        self.submit.assert_not_called()
        key=uuid4().hex
        first=self.send("",key=key,images=self.picture(),references=self.picture())
        self.assertEqual(first.status_code,202,first.json)
        self.assertEqual(len(first.json["references"]),1)
        self.assertEqual(len(self.submit.call_args.args[2]),1)
        self.assertTrue(self.submit.call_args.args[3]["try_on"])
        again=self.send("",key=key,images=self.picture(),references=self.picture())
        self.assertEqual(first.json["versions"],again.json["versions"])
        self.assertEqual(self.send("lệnh khác",key=key).status_code,409)
        self.submit.assert_called_once()
        with self.c.get(first.json["images"][0]) as response:
            self.assertEqual(response.mimetype,"image/png")
        self.assertEqual(self.c.get(self.new()+"/assets/"+first.json["images"][0].split("/")[-1]).status_code,404)

    def test_failure_retry_and_multiple_images(self):
        self.submit.side_effect=RuntimeError("offline")
        key=uuid4().hex
        def post():
            return self.send("Tạo video không cầm sản phẩm",key=key,images=[self.picture(),self.picture()])
        with self.assertLogs(ai.app.logger,level="ERROR"):
            self.assertEqual(post().status_code,503)
        self.submit.side_effect=None
        self.assertEqual(post().status_code,202)
        self.assertEqual(len(self.submit.call_args.args[2]),2)
        self.assertEqual(self.submit.call_args.args[3]["motion"]["interaction"],"none")
        self.assertEqual(len(self.c.get(self.url).json["versions"]),1)

    def test_bad_input_and_timed_audio(self):
        self.assertEqual(self.send("Tạo video",images=(BytesIO(b"bad"),"a.png")).status_code,400)
        self.assertEqual(self.send("Tạo video",script=(BytesIO(b"x"*601),"x.txt")).status_code,400)
        self.assertEqual(self.send("Tạo video",images=[self.picture() for i in range(6)]).status_code,400)
        self.assertEqual(self.send("Tạo video",voice=(BytesIO(b"x"*50),"clip.wav")).status_code,400)
        self.submit.assert_not_called()
        cue="1\n00:00:00,100 --> 00:00:03,000\nCùng xem nhé!\n"
        r=self.send("",srt=(BytesIO(cue.encode()),"demo.srt"),images=self.picture())
        self.assertEqual(r.status_code,202,r.json)
        self.assertEqual(self.submit.call_args.args[3]["timeline"].cues[0][2],"Cùng xem nhé!")

    def test_script_and_quality_gate(self):
        r=self.send("",images=self.picture(),script=(BytesIO("Xin chào.".encode()),"review.txt"))
        self.assertEqual(r.status_code,202,r.json)
        b=r.json["brief"]
        self.assertEqual(b["script"],"Xin chào.")
        with self.assertRaises(ValueError):
            finish(b,"A","B",3,dict(frames=90,av_ms=64))
        bad=deepcopy(b)
        bad["negative_constraints"]=["arbitrary code"]
        with self.assertRaises(ValueError):
            validate(bad)
        with self.assertRaises(ValueError):
            validate(dict(b,duration=float("nan")))
        self.assertEqual(self.send("Tạo video phong cách cinematic").status_code,200)
        self.submit.assert_called_once()
