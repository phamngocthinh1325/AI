"""A/B tests use disposable clips and ballots, isolated from the Studio library."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from flask import Flask
from werkzeug.datastructures import MultiDict

from blind_review import CRITERIA, invite, register, summary

BASE = "a"*32
NEW = "b"*32
HEADERS = {"X-Linh-Studio":"1"}


class BlindReviewTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for i, key in enumerate([BASE, NEW]):
            (self.root/(key + ".mp4")).write_bytes(bytes([i])*100)
        self.app = Flask(__name__)
        register(self.app, lambda: self.root)
        self.client = self.app.test_client()
        self.url = "/blind/" + invite(self.root, BASE, NEW)
        self.answers = dict.fromkeys(CRITERIA, "tie")

    def test_no_information_leak_and_stream_ranges(self):
        page = self.client.get(self.url)
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.text.count("<fieldset>"), 5)
        self.assertNotIn(BASE, page.text)
        self.assertNotIn(NEW, page.text)
        self.assertEqual(page.headers["Referrer-Policy"], "no-referrer")
        samples = []
        for letter in "AB":
            with self.client.get(self.url+"/"+letter+".mp4",headers={"Range":"bytes=0-2"}) as resp:
                self.assertEqual(resp.status_code, 206)
                self.assertNotIn(BASE,str(resp.headers))
                self.assertNotIn(NEW,str(resp.headers))
                self.assertNotIn("Last-Modified",resp.headers)
                self.assertNotIn("ETag",resp.headers)
                samples.append(resp.data)
        self.assertCountEqual(samples,[bytes(3),bytes([1])*3])

    def test_path_rejection(self):
        for key in (BASE, "../hidden", "e"*32):
            with self.assertRaises(ValueError):
                invite(self.root, BASE, key)
        for path in (self.url+"/C.mp4","/blind/../one","/blind/empty","/blind/"+"b"*32):
            self.assertEqual(self.client.get(path).status_code,404)
        path = self.root/".blind"/(self.url.split("/")[-1]+".json")
        path.write_text('{"pair":["../outside","dummy"],"swap":false}')
        self.assertEqual(self.client.get(self.url+"/A.mp4").status_code,404)

    def test_input_validation(self):
        self.assertEqual(self.client.post(self.url,data=self.answers).status_code,403)
        self.assertEqual(self.client.post(self.url,json=self.answers,headers=HEADERS).status_code,415)
        duplicate=MultiDict(self.answers)
        duplicate.add("lips","A")
        for data in ({"lips":"A"},dict(self.answers,extra="x"),dict(self.answers,review="C"),duplicate):
            self.assertEqual(self.client.post(self.url,data=data,headers=HEADERS).status_code,400)
        self.assertEqual(summary(self.root,BASE,NEW)["votes"],0)

    def test_concurrent_submit_once(self):
        def submit(choice):
            with self.app.test_client() as client:
                return client.post(self.url,headers=HEADERS,data=dict(self.answers,lips=choice)).status_code
        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(submit,["A","B"]),[201,409])
        self.assertEqual(summary(self.root,BASE,NEW)["votes"],1)
        self.assertNotIn("<form",self.client.get(self.url).text)

    def test_pair_order_and_ties(self):
        with patch("blind_review.secrets.randbelow",side_effect=[0,1]):
            urls=["/blind/"+invite(self.root,BASE,NEW) for _ in range(2)]
        for url,choice in zip(urls,"BA"):
            with self.client.get(url+"/"+choice+".mp4") as resp:
                self.assertEqual(resp.data,bytes([1])*100)
            self.assertEqual(self.client.post(url,headers=HEADERS,data=dict(self.answers,lips=choice)).status_code,201)
        result=summary(self.root,BASE,NEW)
        self.assertEqual(result["votes"],2)
        self.assertEqual(result["issued"],3)
        self.assertEqual(result["criteria"]["lips"],dict(base=0,tie=0,candidate=2))
        self.assertEqual(result["criteria"]["movement"]["tie"],2)
        self.assertEqual(summary(self.root,NEW,BASE)["votes"],0)
