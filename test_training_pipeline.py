"""Offline training guardrails, paired renders and recovery across model switches."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from checkpoints import Journal, versions
from pilot import train_grip as grip
from pilot.compare_models import ReuseVoice, check_pair, compare_tracks, paired_subtitles
import reach_model as r


class GripTraining(TestCase):
    def test_interpolator_matches_the_renderer_endpoints(self):
        basis = grip.kernel()
        np.testing.assert_allclose(basis.sum(axis=1), 1., atol=1e-12)
        self.assertTrue((basis >= 0).all())
        x = np.arange(61)
        np.testing.assert_allclose(basis @ x, x, atol=1e-12)
        np.testing.assert_array_equal(basis[[0,-1]], np.eye(61)[[0,-1]])

    def test_gains_are_shape_specific_and_require_both_subjects(self):
        base = grip.old.raw_pred(r.load("best"))
        predicted = base.copy()
        predicted[:, :, 2:] += .09*(1.-r.POINTS[None, :, None])
        # First shape matches the update twice. The second harms participant 9.
        # The remaining four should bypass it.
        truth = np.tile(grip.old.render_pred(base), (2,1,1))
        truth[[0,1,6]] = grip.old.render_pred(predicted)[[0,1,0]]
        valid = np.repeat([8,9],6), np.tile(np.arange(6),2), truth, {}
        gains, _ = grip.choose(base, predicted, valid, grip.kernel())
        self.assertGreater(gains[0], 0.)
        self.assertEqual(gains[1:].tolist(), [0.]*5)
        with self.assertRaisesRegex(ValueError, "overlap"):
            grip.train(r.load("best"), valid, valid)

    def test_sparse_fit_never_modifies_bypassed_trajectories(self):
        baseline = r.load("best")
        pred = grip.old.raw_pred(baseline)
        target = pred.copy()
        target[:, :, 2:] += .06*(1.-r.POINTS[None, :, None])
        split = np.zeros(6), np.arange(6), target, {}
        sparse = grip.old.fit(baseline, split, .35, .0003, gains=[0,1,0,1,0,0])
        delta = grip.old.raw_pred(sparse)-pred
        np.testing.assert_allclose(delta[[0,2,4,5]],0.,atol=1e-11)
        np.testing.assert_allclose(delta[:, -1, :],0.,atol=1e-11)
        np.testing.assert_allclose(delta[:, :, :2],0.,atol=1e-11)
        self.assertGreater(np.abs(delta[3]).max(), .01)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            grip.subject_medians((np.arange(6), np.arange(6), target, {}))

    def test_regression_on_one_shape_vetoes_average_gain(self):
        a = dict(raw_mae_cm=1., anchored_mae_cm=1., interpolated_cm=1.,
                 interpolated_object_cm={"box":1., "bar":1.})
        b = dict(a, interpolated_cm=.8, interpolated_object_cm={"box":1.1, "bar":.5})
        scores = dict(validation=dict(best=a,guarded=a),test=dict(best=a,guarded=b))
        audit = grip.audit(scores)
        self.assertEqual(audit["regressions"], ["test/interpolated/box"])
        self.assertFalse(audit["deployed"])


class PairedModels(TestCase):
    def test_replaying_audio_refuses_prompt_or_style_drift(self):
        cfg = SimpleNamespace(length_scale=1.1, noise_scale=.45, noise_w_scale=.245)
        chunks = [(("Màu gì?", 1.1, .45, .245, True), [object()])]
        kwargs = dict(syn_config=cfg, include_alignments=True)
        voice = ReuseVoice(22050, chunks)
        with self.assertRaises(ValueError):
            list(voice.synthesize("Sai chữ", **kwargs))
        self.assertIs(next(voice.synthesize("Màu gì?", **kwargs)), chunks[0][1][0])
        cfg.length_scale = 1.
        with self.assertRaises(ValueError):
            list(ReuseVoice(22050, chunks).synthesize("Màu gì?", **kwargs))

    def test_comparison_rejects_different_inputs_and_nonfinite_motion(self):
        row = dict(frames=300, angles=["palm","pickup","palm"], cuts=[0,2,7,10],
                   renderer="GPU", image_sha256="image", pcm_sha256="audio")
        metadata = {"code":"abc", "assets":{}, "models":{}, "provider":"CPU"}
        row["versions"] = metadata
        check_pair(row, row.copy())
        with self.assertRaises(ValueError):
            check_pair(row, dict(row, versions=dict(metadata, code="def")))
        for key in row.keys()-{"versions"}:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_pair(row, dict(row, **{key:None}))
        with self.assertRaises(ValueError):
            compare_tracks(np.ones((3,1)),np.full((3,1),np.nan))
        self.assertEqual(compare_tracks(np.zeros((3,1)),np.array([[0.],[1.],[0.]]))["changed"],1)

    def test_srt_keeps_original_bytes_and_rejects_cue_drift(self):
        cue = "1\n00:00:00,000 --> 00:00:03,440\nÁo thun đỏ.\n".encode()
        original = cue.replace(b"\n", b"\r\n")+b"\r\n"
        self.assertEqual(paired_subtitles(cue, cue), cue)
        self.assertEqual(paired_subtitles(cue, cue, original), original)
        for drift in (cue.replace(b"440", b"441"), cue.replace(b"thun", b"len")):
            with self.assertRaises(ValueError):
                paired_subtitles(cue, drift)
            with self.assertRaises(ValueError):
                paired_subtitles(drift, drift, original)

    def test_shirt_pair_requires_wearing_scene_and_same_recording(self):
        row = dict(frames=454, angles=["listen","adjust","photo","portrait"],
                   cuts=[0,3.44,7.44,11.52,15.12], source="recording", srt_cues=4,
                   renderer="GPU", image_sha256="shirt", pcm_sha256="voice",
                   versions=dict(code="abc", assets={}, models={}, provider="CPU"))
        check_pair(row, row.copy(), shirt=True)
        for change in (dict(source="piper"), dict(srt_cues=3), dict(pcm_sha256="other")):
            with self.assertRaises(ValueError):
                check_pair(row, dict(row, **change), shirt=True)
        for change in (dict(angles=["photo"]), dict(source="piper")):
            bad = dict(row, **change)
            with self.assertRaises(ValueError):
                check_pair(bad, bad, shirt=True)

    def test_resume_rejects_mixing_either_model(self):
        self.addCleanup(versions.cache_clear)
        for field, env in (("lips","LINH_LIP_MODEL"),("body","LINH_BODY_MODEL")):
            with self.subTest(field=field), TemporaryDirectory() as folder, patch.dict(os.environ,{env:"trial"}):
                versions.cache_clear()
                job = Journal(Path(folder),"a"*32)
                job.begin([Image.new("RGB",(32,64))],{})
                self.assertEqual(job.meta["versions"][field],"trial")
                os.environ[env] = "base"
                versions.cache_clear()
                with self.assertRaisesRegex(ValueError,"phiên bản"):
                    job.open()
