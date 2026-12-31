"""Checks specific to the offline, phone-only palm and wrist head."""
from hashlib import sha256
from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

import phone_reach as phone
import reach_model as base


class PhoneReach(TestCase):
    def test_checkpoint_changes_only_palm_and_wrist(self):
        raw = phone.ASSET.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), phone.SHA256)
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            self.assertEqual(set(data.files), set(phone.KEYS))
            weights = tuple(data[k] for k in phone.KEYS)
        original = base.load("best")
        for i in (0, 1, 3):
            np.testing.assert_array_equal(weights[i], original[i])
        np.testing.assert_array_equal(weights[2][:, 2:], original[2][:, 2:])
        self.assertGreater(np.count_nonzero(weights[2][:, :2]-original[2][:, :2]), 0)
        expected = phone.controls(weights)
        np.testing.assert_array_equal(phone.read(phone.ASSET), expected)
        for t in (.13, .37, .5, .83):
            np.testing.assert_allclose(phone.phase(t), phone.basis(t) @ expected, atol=1.e-12)

    def test_c2_contact_no_overshoot_or_reversal(self):
        samples = np.asarray([phone.phase(float(t)) for t in np.linspace(0., 1., 501)])
        self.assertEqual(samples.shape, (501, 6))
        self.assertTrue(np.isfinite(samples).all())
        self.assertTrue((abs(samples) <= 1.).all())
        self.assertGreaterEqual(np.diff(samples[:, :2], axis=0).min(), -1.e-12)
        self.assertGreater(np.ptp(samples[:, 2:], axis=0).min(), .3)
        np.testing.assert_array_equal(samples[0, :2], [0., 0.])
        np.testing.assert_array_equal(samples[-1], [1., 1., 0., 0., 0., 0.])
        self.assertEqual(phone.phase(-.3), phone.phase(0.))
        self.assertEqual(phone.phase(1.1), phone.phase(1.))
        # First and second derivatives vanish at the ends iff the three
        # outer Bernstein coefficients coincide at each respective end.
        controls = phone.read(phone.ASSET)
        for side in (controls[:3], controls[-3:]):
            np.testing.assert_array_equal(np.diff(side, axis=0), np.zeros((2, 6)))

    def test_reject_corrupt_missing_and_oversized_payloads(self):
        file = Mock()
        file.open.side_effect = FileNotFoundError()
        with self.assertRaises(ValueError):
            phone.read(file)
        valid = phone.ASSET.read_bytes()
        for raw in (valid[:-1], valid + b"x", bytes(65536)):
            file = Mock()
            file.open.return_value = BytesIO(raw)
            with self.assertRaises(ValueError):
                phone.read(file)

    def test_reject_invalid_phase_or_weights(self):
        for t in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                phone.phase(t)
        weights = list(base.load("best"))
        with self.assertRaises(ValueError):
            phone.controls(weights[1:])
        for bad in (np.zeros((1, 6)), np.zeros_like(weights[2]),
                    np.full_like(weights[2], np.nan)):
            with self.assertRaises(ValueError):
                phone.controls([*weights[:2], bad, weights[3]])
