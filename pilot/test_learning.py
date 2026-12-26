"""Synthetic fixtures verify gates and mathematics, not viewer preference."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from checkpoints import checksum, write
from pilot import ballot, draft, offline, reshoot, retime, review, train_ranker as ranker
from pilot import test_draft


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.table = dict(meter=ranker.VERSION, trial_sha256="c"*64, suggested_keys=[],
                          candidates=[dict(scene_id=1, key=k*64, state="needs_review",
                                           sha256=h*64, image_sha256="0"*64,
                                           score=score, features={"appearance":score/100},
                                           flags=[], reasons=["<x>"])
                                      for k,h,score in (("a","d",60),("b","e",85))])
        self.a, self.b = [r["key"] for r in self.table["candidates"]]
        self.path = self.base/"candidates.json"
        write(self.path, self.table)

    def group(self, folder=None, split="train", subject="p01", session="s01", rights=True):
        write((folder or self.base)/"group.json",
              dict(split=split, subject=subject, session=session, rights=rights))

    def ballot(self, name, choice="A", flipped=False, uid="2"):
        pair = [self.b,self.a] if flipped else [self.a,self.b]
        write(self.base/(name+".ballot.json"),
              dict(source="viewer", trial_sha256=self.table["trial_sha256"],
                   table_sha256=checksum(self.path), ballot_id=uid*32,
                   votes=[dict(pair=pair,choice=choice)]))

    def test_empty_and_small_data_never_fit(self):
        with patch.object(ranker, "fit") as fit:
            self.assertEqual(ranker.train(self.base)["missing_groups"], 1)
            self.group()
            self.ballot("first")
            self.ballot("copy","B",True)
            result = ranker.train(self.base)
            self.assertEqual(result["state"], "insufficient_labels")
            self.assertEqual(result["counts"]["train"], 1)
            self.assertNotIn("weights", result)
            fit.assert_not_called()
            self.ballot("other","B",uid="3")
            self.assertEqual(ranker.train(self.base)["counts"]["train"], 0)

    def test_neither_is_not_a_vote_for_one_of_the_clips(self):
        self.group()
        self.ballot("discard","neither")
        result = ranker.train(self.base)
        self.assertEqual(result["neither_skipped"],1)
        self.assertFalse(any(result["counts"].values()))

    def test_stale_ballot_and_rejected_clip(self):
        self.group()
        self.ballot("old")
        self.table["candidates"][0]["state"]="rejected"
        write(self.path,self.table)
        with self.assertRaisesRegex(ValueError,"không khớp"):
            ranker.dataset(self.base)
        self.ballot("old")
        with self.assertRaisesRegex(ValueError,"đã loại"):
            ranker.dataset(self.base)

    def test_rights_and_group_leakage(self):
        self.group(rights=False)
        with self.assertRaisesRegex(ValueError,"quyền"):
            ranker.train(self.base)
        self.group()
        extra = self.base/"heldout"
        extra.mkdir()
        write(extra/"candidates.json",self.table)
        for person,session in (("p01","s02"),("p02","s01"),("p02","s02")):
            self.group(extra,"test",person,session)
            with self.assertRaisesRegex(ValueError,"Trùng người|nhiều tập"):
                ranker.train(self.base)

    def test_reference_bank_cannot_see_test_subject(self):
        self.group(split="test")
        self.table["candidates"][0]["features"]["reference"]=.7
        self.table["reference_groups"]=[dict(subject="p01", session="s02")]
        write(self.path,self.table)
        with self.assertRaisesRegex(ValueError,"tham chiếu"):
            ranker.train(self.base)

    def test_loss_and_rollback_with_toy_arrays_only(self):
        delta = np.ones(len(ranker.FIELDS))
        samples = {split:[(delta,-1.)] for split in ranker.MINIMUM}
        self.assertEqual(ranker.fit(samples)["state"],"candidate_only")
        samples["test"] = [(delta,1.)]
        result = ranker.fit(samples)
        self.assertEqual(result["state"],"keep_rules")
        self.assertNotIn("weights",result)

    def test_summary_escapes_user_content(self):
        page = ballot.summary(self.table)
        self.assertIn("&lt;x&gt;", page)
        self.assertNotIn("<x>", page)


class SafetyTests(unittest.TestCase):
    def test_excluded_clip_and_wrong_product(self):
        fixtures = test_draft.DraftTests()
        self.addCleanup(fixtures.doCleanups)
        fixtures.setUp()
        take = fixtures.selection["takes"][0]
        take.update(key="a"*64,sha256="b"*64)
        fixtures.selection["excluded"]=[dict(key=take["key"])]
        with self.assertRaisesRegex(ValueError,"loại"):
            draft.reviewed_inputs(fixtures.folder, fixtures.selection)
        fixtures.selection.pop("excluded")
        take["product_status"]="wrong_product"
        with self.assertRaisesRegex(ValueError,"sai sản phẩm"):
            draft.reviewed_inputs(fixtures.folder, fixtures.selection)

    def test_budget_and_negative_rejected_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for args in (dict(minutes=0),dict(ram=-1),dict(vram=0)):
                with self.assertRaisesRegex(ValueError,"ngân sách"):
                    reshoot.attempt(folder,{},1,seed=4,**args)
            self.assertFalse((folder/"compare-v2").exists())
            with self.assertRaisesRegex(ValueError,"loại trừ"):
                offline.build("motion",[], "move",4,(288,512),65,None,negative="<lora>")
            with patch.object(offline,"build",return_value=[]), self.assertRaises(FileNotFoundError):
                offline.run("motion", [], "move",4,(288,512),65,None,folder,folder/"cache")

    def test_unchanged_request_resumes_and_new_seed_respects_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shot = dict(keyframe_sha256="f",audio_sha256="audio",prompt="step",
                        frames=65,action="step",negative="drift",fallback_prompt="shift")
            select = dict(trial_sha256="trial",takes=[dict(approved_frame="f")])
            checked = (dict(sha256="audio"),[(None,65,(288,512),0,65)])
            with (patch.object(reshoot,"reviewed_inputs",return_value=checked),
                  patch.object(reshoot,"plan",return_value=[shot]),
                  patch.object(reshoot,"budget"), patch.object(reshoot,"memory"),
                  patch.object(reshoot,"_cached") as cached,
                  patch.object(offline,"run") as run):
                run.side_effect=TimeoutError
                with self.assertRaises(TimeoutError):
                    reshoot.attempt(root,select,1,seed=1)
                run.side_effect=None
                run.return_value=root/"first.avi",dict(sha256="ok",elapsed_s=1),False
                first=reshoot.attempt(root,select,1,seed=1,ram=1.5)
                self.assertEqual(first["state"],"needs_review")
                self.assertEqual(first,reshoot.attempt(root,select,1,seed=1,ram=1.5))
                cached.assert_called_once()
                with self.assertRaisesRegex(ValueError,"mã lượt đầu"):
                    reshoot.attempt(root,select,1,seed=2,retry_of="other")
                run.return_value=root/"second.avi",dict(sha256="ok",elapsed_s=2),False
                second=reshoot.attempt(root,select,1,seed=2,retry_of=first["key"])
                self.assertEqual(second["plan"]["action"],"shift")
                self.assertEqual(second["request"]["prompt"],"shift")
                with self.assertRaisesRegex(ValueError,"hai lượt"):
                    reshoot.attempt(root,select,1,seed=3,retry_of=first["key"])
                self.assertEqual(run.call_count,3)

    def test_crouch_in_standing_shot_is_held_out_of_suggestions(self):
        from pilot.candidates import _unexpected_drop, rank_combinations
        shot=dict(action="shift",start=1,end=3)
        seen=[dict(tips=5,y=.30)]*7+[dict(tips=5,y=.48)]*3
        flags=_unexpected_drop(seen,shot)
        self.assertAlmostEqual(flags[0]["start"],2.4)
        self.assertFalse(_unexpected_drop(seen,dict(shot,action="detail")))
        self.assertFalse(_unexpected_drop(seen[:-1]+[None],shot))
        self.assertEqual(rank_combinations([[dict(state="needs_review",score=100,hold=True)]]),[])

    def test_pts_and_caption_rounding(self):
        self.assertEqual(draft.display_time(800/48000),.03)
        self.assertNotIn("settb=1/30,setpts=N",retime.filter_chain("mci",65,120,30))
        for log in (b"showinfo@shot0 n: 0 pts: 1",b"",b"showinfo@shot0 n: 0 pts: 2"):
            with self.assertRaises(ValueError):
                retime.check_filters(log,[0,1],30)
        video = dict(codec_type="video",width=160,height=288,avg_frame_rate="16/1",time_base="1/16")
        raw = dict(streams=[video], frames=[dict(media_type="video",pts=t) for t in (0,1,4)])
        with patch("subprocess.check_output",return_value=json.dumps(raw)):
            for fps,reason in ((24,"FPS"),(16,"PTS")):
                with self.assertRaisesRegex(ValueError,reason):
                    retime.inspect("x.avi",3,(160,288),fps)

    def test_direct_is_disclosed_in_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"shirt"
            out = folder/"draft"
            out.mkdir(parents=True)
            for path in ("draft/review.mp4","draft/review.srt","voice.srt","trial.json",
                         "1.png","2.png","3.png","4.png"):
                (folder/path).write_bytes(b"example")
            digest = checksum(folder/"trial.json")
            write(out/"selection.json", dict(trial_sha256=digest,audio_sha256=digest,
                  takes=[dict(reviewed=True,approved_frame=digest)]*4))
            write(out/"checks.json", dict(state="needs_review",sha256=digest,source_sizes=[[384,672]],
                  warnings=[],width=720,height=1280,fps=30,requested_audio="direct",actual_audio="voice-over"))
            text = review.video_preview(folder, {"sha256":digest})
            self.assertIn("yêu cầu nói trực tiếp",text)
            self.assertIn("chưa đồng bộ môi",text)

@unittest.skipUnless(find_spec("scipy"), "Optional shirt checks")
class ShirtTests(unittest.TestCase):
    def test_denim_motion_is_relative_and_missing_is_unknown(self):
        from pilot.candidates import _garment
        frame = np.zeros((320,180,3),"u1")
        frame[95:155,62:122] = [50,80,106]
        frame[150:280,62:85] = [50,80,106]
        frame[150:270,100:122] = [50,80,106]
        mark = dict(y=.22,x=.50,area=.003)
        scene = dict(action="step",start=0.,end=4.)
        info,flags = _garment([frame,np.roll(frame,2,axis=0)],[mark]*2,scene)
        self.assertEqual(info["relative_cuff_range_px_320"],0)
        self.assertIn("gấu quần",flags[0]["reason"])
        step = frame.copy()
        step[255:,100:122] = 0
        info,flags = _garment([frame,step],[mark]*2,scene)
        self.assertGreater(info["relative_cuff_range_px_320"],10)
        info,flags = _garment([frame,step],[mark,None],scene)
        self.assertNotIn("relative_cuff_range_px_320",info)
        self.assertEqual(info["cuff_coverage"],.5)

    def test_fabric_change_ignores_global_light_offset(self):
        from pilot.candidates import _garment
        frame = np.full((320,180,3),[180,12,12],"u1")
        mark = dict(y=.45,x=.50,area=.04)
        scene = dict(action="fabric",start=2.,end=5.)
        info,_ = _garment([frame,frame+5],[mark]*2,scene)
        self.assertAlmostEqual(info["fabric_luma_p90"],0)
        changed = frame.copy()
        changed[:,25:65,0] = 95
        info,_ = _garment([frame,changed],[mark]*2,scene)
        self.assertGreater(info["fabric_luma_p90"],10)
