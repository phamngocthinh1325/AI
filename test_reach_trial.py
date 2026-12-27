"""Regression tests for the opt-in grip model, with no training or GL context."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from checkpoints import Journal, versions
from filming import pad_track
import pickup
import reach_model as reach
from test_pickup import CASES, silhouette


class ReachTrial(TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.clear_caches)
        self.select("trial")

    @staticmethod
    def clear_caches():
        # The setting is read on startup. Simulate a fresh process per selection.
        for func in (reach.load, pickup.profile, pad_track, versions):
            func.cache_clear()

    def select(self, name):
        os.environ["LINH_REACH_MODEL"] = name
        self.clear_caches()

    def test_opt_in_and_rollback(self):
        del os.environ["LINH_REACH_MODEL"]
        self.assertEqual(reach.selected(), "best")
        for name in ("base", "best", "trial", "candidate2", "../trial", ""):
            self.select(name)
            expected = name if name in ("base", "trial") else "best"
            self.assertEqual(reach.selected(), expected)
            self.assertEqual(reach.load(expected)[1].shape, {
                "base": (20,), "best": (40,), "trial": (100,)
            }[expected])

    def test_missing_corrupted_and_substituted_trial_stop_render(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "assets"
            folder.mkdir()
            baseline = (reach.ROOT / "assets" / "reach_best.npz").read_bytes()
            with patch.object(reach, "ROOT", Path(temp)):
                for data in (None, b"bad", baseline):
                    if data is not None:
                        (folder / "reach_trial.npz").write_bytes(data)
                    for call in (pad_track, lambda: pickup.profile("phone")):
                        with self.assertRaisesRegex(RuntimeError, "LINH_REACH_MODEL=best"):
                            call()

    def test_approach_and_endpoints_frozen(self):
        for kind in reach.TYPES:
            with self.subTest(kind=kind):
                old, new = (reach.infer(reach.inputs(kind), reach.load(model))
                            for model in ("best", "trial"))
                np.testing.assert_allclose(old[:, :2], new[:, :2], atol=1e-11, rtol=0)
                np.testing.assert_allclose(old[-1], new[-1], atol=1e-11, rtol=0)
                self.assertGreater(abs(new[:, 2:] - old[:, 2:]).max(), 1e-4)
                curve = reach.trajectory(kind)
                self.assertTrue(np.isfinite(curve).all())
                self.assertTrue((np.diff(curve[:, :2], axis=0) >= 0).all())
                np.testing.assert_array_equal(curve[-1], [1, 1, 0, 0, 0, 0])

    def test_real_planned_and_legacy_controls_change_only_free_digits(self):
        for kind in CASES:
            piece = silhouette(kind)
            geo = pickup.geometry(piece, kind)
            plan = pickup.plan_grasp(piece, kind)
            self.assertTrue(plan["accepted"])
            for grasp in (None, plan):
                with self.subTest(kind=kind, planned=bool(grasp)):
                    samples = []
                    for model in ("best", "trial"):
                        self.select(model)
                        samples.append(np.array([pickup.pose(kind, geo, t, grasp)
                                                 for t in np.linspace(0, 1, 101)]))
                    old, new = samples
                    np.testing.assert_allclose(new[:, :13], old[:, :13], rtol=0, atol=1e-10)
                    held = new[:, 12] > .001
                    self.assertTrue(held.any())
                    np.testing.assert_allclose(new[held, 13:], 0., atol=1e-10)
                    self.assertGreater(abs(new[:, 13:] - old[:, 13:]).max(), 1e-5)

    def test_checkpoint_forbids_mixing_models_after_restart(self):
        with TemporaryDirectory() as temp:
            job = Journal(Path(temp), "a" * 32)
            job.begin([Image.new("RGB", (32, 64))], {})
            self.assertEqual(job.meta["versions"]["reach"], "trial")
            self.assertEqual(job.meta["versions"]["assets"]["reach_trial.npz"], reach.TRIAL_SHA256)
            self.select("best")
            with self.assertRaisesRegex(ValueError, "phiên bản"):
                job.open()
