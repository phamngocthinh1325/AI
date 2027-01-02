import os
import unittest
from unittest.mock import patch

import numpy as np

import drape


class SleeveModelTests(unittest.TestCase):
    def test_direct_default_and_orientation(self):
        with patch.dict(os.environ, LINH_DRAPE_MODEL=""):
            self.assertEqual(drape.selected(), "direct")
            x = np.array([[0., 0., 0., -.2, .3]])
            with patch.object(drape, "weights", side_effect=AssertionError):
                y = drape.predict(x)
            self.assertLess(y[0, 1], 0.)
            self.assertGreater(y[0, 0], 0.)
            self.assertEqual(drape.predict(np.zeros((0, 5))).shape, (0, 2))

    def test_checked_model_neutral_mirror_and_limits(self):
        with patch.dict(os.environ, LINH_DRAPE_MODEL="ridge"):
            self.assertEqual(drape.selected(), "ridge")
            np.testing.assert_array_equal(drape.predict(np.zeros((1, 5))), np.zeros((1, 2)))
            x = np.random.default_rng(17).normal(size=(80, 5))
            y = drape.predict(x)
            self.assertLessEqual(abs(y).max(), drape.LIMIT)
            flipped = x[:, [0, 1, 2, 4, 3]] * [1, -1, -1, 1, 1]
            np.testing.assert_allclose(y[:, ::-1], drape.predict(flipped), atol=1e-7)

    def test_neckline_reach(self):
        def ramp(t):
            x = np.clip(t, 0., 1.)
            return x**3 * (10.+x*(6.*x-15.))

        t = np.arange(150)/30.
        reach = ramp((t-1.2)/.8) * (1.-ramp((t-3.)/.8))
        x = reach[:, None] * [-.09, .08, 0., 0., .24]
        for backend in ("direct", "ridge"):
            with patch.dict(os.environ, LINH_DRAPE_MODEL=backend):
                y = drape.predict(x)
                self.assertTrue(.03 < y[:, 0].max() < .04)
                self.assertLess(abs(y[:, 1]).max(), .005)
                self.assertLess(abs(np.diff(y, axis=0)).max(), .003)
                self.assertLess(abs(np.diff(y, n=2, axis=0)).max(), .0005)
                np.testing.assert_allclose(y[[0, -1]], 0., atol=1e-8)

    def test_invalid_input(self):
        for x in (np.zeros((12, 6)), np.array([1]), np.full((2, 5), np.nan)):
            with self.assertRaises(ValueError):
                drape.predict(x)

    def test_bad_model_is_refused(self):
        with patch.object(drape, "DIGEST", "invalid"), patch.dict(os.environ, LINH_DRAPE_MODEL="ridge"):
            drape.weights.cache_clear()
            with self.assertRaisesRegex(RuntimeError, "drape.npz"):
                drape.predict(np.zeros((1, 5)))