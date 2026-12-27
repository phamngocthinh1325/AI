"""Regression checks for the optional velocity-aware torso and neck model."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import coupling


class BodyModel(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LINH_BODY_MODEL="base"))
        coupling.weights.cache_clear()
        self.addCleanup(coupling.weights.cache_clear)
        t = np.arange(180)/30.
        self.head = np.stack((.15*np.sin(t*4), .09*np.sin(t*3), .13*np.cos(t*2.3)), axis=1)
        self.arms = np.stack((.24*np.sin(t*2), .08*np.sin(t*3)), axis=1)

    def test_default_is_identical_to_original(self):
        del os.environ["LINH_BODY_MODEL"]
        self.assertEqual(coupling.selected(), "base")
        with np.load(coupling.MODEL, allow_pickle=False) as z:
            baseline = z["matrix"]
        signal = np.column_stack((self.head,self.arms))
        limits = np.array([.074,.092,.072,.122,.139,.13])
        expected = limits*np.tanh((coupling.features(signal)@baseline)/limits)
        np.testing.assert_array_equal(coupling.follow(self.head,self.arms), expected)
        os.environ["LINH_BODY_MODEL"] = "trial"
        alternate = coupling.follow(self.head,self.arms)
        self.assertGreater(abs(alternate-expected).max(), 1.e-4)
        os.environ["LINH_BODY_MODEL"] = "../trial"
        np.testing.assert_array_equal(coupling.follow(self.head,self.arms), expected)

    def test_bounded_and_mirror_symmetric_trial(self):
        os.environ["LINH_BODY_MODEL"] = "trial"
        self.assertEqual(coupling.selected(), "trial")
        actual = coupling.follow(self.head, self.arms)
        reflected = coupling.follow(self.head*[1,-1,-1], self.arms[:,::-1])
        np.testing.assert_allclose(actual*[1,-1,-1,1,-1,-1], reflected, atol=1.e-7)
        self.assertTrue(np.isfinite(actual).all())
        self.assertLess(abs(np.diff(actual, axis=0)).max(), .04)
        self.assertGreater(np.ptp(actual[:,:3]), .005)
        self.assertGreater(np.ptp(actual[:,3:]), .018)
        np.testing.assert_array_equal(coupling.follow(self.head*0,self.arms*0), np.zeros_like(actual))
        extreme = coupling.follow(self.head*100, self.arms*100)
        self.assertTrue((abs(extreme) <= [.074,.092,.072,.122,.139,.13]).all())

    def test_trial_refuses_missing_truncated_or_substituted_weights(self):
        os.environ["LINH_BODY_MODEL"] = "trial"
        with TemporaryDirectory() as temp:
            path = Path(temp)/"trial.npz"
            with patch.object(coupling, "TRIAL", path):
                for raw in (None, b"truncated", coupling.MODEL.read_bytes(), bytes(32768)):
                    if raw is not None:
                        path.write_bytes(raw)
                    with self.assertRaisesRegex(RuntimeError, "LINH_BODY_MODEL=base"):
                        coupling.follow(self.head, self.arms)

    def test_training_differences_do_not_bridge_clip_boundaries(self):
        try:
            from pilot.train_body import fit
        except ModuleNotFoundError as exc:
            if exc.name == "scipy":
                self.skipTest("Training-only dependency scipy absent")
            raise
        # Each clip is constant. A temporal penalty must not see any jumps.
        rng = np.random.default_rng(187)
        clips = [(np.tile(rng.normal(size=5), (35,1)), np.tile(rng.normal(size=6), (35,1)))
                 for _ in range(3)]
        first = fit(clips, (.2,32,50,0))
        again = fit(clips, (.2,32,50,15))
        np.testing.assert_allclose(first, again, atol=1.e-7)
