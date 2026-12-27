"""Tests for offline fitting. No files are created and no model is activated."""
from unittest import TestCase

import numpy as np

from pilot import train_shared as shared
from pilot import train_aperture as old
import reach_model as reach


def batch(person):
    labels = np.arange(len(reach.TYPES))
    y = old.render_pred(old.raw_pred(reach.load("best")))
    # Synthetic residual reaches zero at contact.
    y[:, :, 2:] += .04*(1.-reach.POINTS)[None, :, None]
    return np.full_like(labels, person), labels, y, {}


class SharedGrip(TestCase):
    def test_actor_overlap_missing_proxy_and_nonfinite_rejected(self):
        train = batch(0)
        shared.validate_split(train, batch(1))
        with self.assertRaises(ValueError):
            shared.validate_split(train, batch(0))
        bad = batch(1)
        bad[1][-1] = 0
        with self.assertRaises(ValueError):
            shared.validate_split(train, bad)
        bad = batch(1)
        bad[2][0, 2, 1] = np.nan
        with self.assertRaises(ValueError):
            shared.validate_split(train, bad)

    def test_anchored_shared_curves_freeze_approach_and_contact(self):
        base = reach.load("best")
        model = shared.fit(base, batch(0), 3., .8)
        a, b = old.raw_pred(base), old.raw_pred(model)
        np.testing.assert_allclose(a[:, :, :2], b[:, :, :2], rtol=0, atol=1.e-11)
        np.testing.assert_allclose(a[:, -1], b[:, -1], rtol=0, atol=1.e-11)
        self.assertGreater(np.max(abs(a-b)), .001)
        np.testing.assert_array_equal(old.render_pred(b)[:, -1, 2:], 0.)

    def test_shared_penalty_preserves_common_component(self):
        _, _, f = shared.features()
        p = shared.penalty(f, 18.)-shared.penalty(f, .5)
        self.assertGreater(float(np.max(abs(p))), 1.e-4)
        self.assertGreater(np.linalg.eigvalsh(p).min(), -1.e-11)
        np.testing.assert_allclose(p @ np.ones(len(p)), 0., rtol=0, atol=1.e-11)

    def test_better_overall_error_cannot_override_validation_failure(self):
        previous = dict(interpolated_cm=1., anchored_mae_cm=1., raw_mae_cm=1.,
                        interpolated_actor_cm={"0":1.}, interpolated_finger_cm={"1":1.},
                        interpolated_object_cm={"a":1., "b":1.})
        better = dict(previous, interpolated_cm=.9, anchored_mae_cm=.9)
        biased = dict(better, interpolated_object_cm={"a":1.1, "b":.7})
        good = shared.compare(previous, better)
        bad = shared.compare(previous, biased)
        self.assertEqual(good["failed"], [])
        self.assertIn("interpolated_object_cm/a", bad["failed"])
        result = shared.audit(dict(validation=dict(gate=bad), test=dict(gate=good)))
        self.assertEqual(result, dict(status="rejected", rejected_on=["validation"], deployed=False))
        with self.assertRaises(ValueError):
            shared.compare(previous, dict(better, interpolated_cm=np.nan))
