"""Selective grip model checks on the real runtime signals, CPU only."""
from unittest import TestCase

import numpy as np
from PIL import Image, ImageDraw

import pickup
import reach_model as reach
from pilot import train_aperture
from pilot import train_product_grip as training


class ProductGrip(TestCase):
    def setUp(self):
        self.base = reach.load("best")
        path = reach.ROOT/"assets"/training.NAME
        with np.load(path, allow_pickle=False) as z:
            self.trial = tuple(z[k] for k in train_aperture.FIELDS)

    def test_locked_families_and_unaffected_kinematics(self):
        training.check(self.base, self.trial, ("bottle", "box"))
        for name in ("bottle", "box"):
            x = reach.inputs(name)
            delta = abs(reach.infer(x, self.trial)-reach.infer(x, self.base))
            self.assertGreater(delta[:, 2:].max(0).min(), .00001)

    def test_different_aspects_preserve_lifted_product(self):
        for name, size in (("bottle", (205, 418)), ("beauty", (192, 382)),
                           ("case", (315, 245)), ("compact", (250, 310))):
            with self.subTest(product=name):
                im = Image.new("RGBA", size)
                ImageDraw.Draw(im).rounded_rectangle((0, 0, size[0]-1, size[1]-1),
                                                     radius=12, fill="#25394c")
                grasp = pickup.plan_grasp(im, name)
                self.assertTrue(grasp["accepted"], grasp["reason"])
                geo = pickup.geometry(im, name)
                poses = []
                for model in (self.base, self.trial):
                    with train_aperture.use_model(model):
                        poses.append(np.array([pickup.pose(name, geo, u, grasp)
                                               for u in np.linspace(0., 1., 151)]))
                old, new = poses
                np.testing.assert_allclose(old[:, :13], new[:, :13], atol=1.e-10, rtol=0)
                self.assertGreater(abs(new[:, 13:]-old[:, 13:]).max(), .001)
                lifted = new[:, 12] > .001
                self.assertTrue(lifted.any())
                np.testing.assert_allclose(new[lifted, 13:], 0., atol=1.e-10, rtol=0)

    def test_overall_gain_cannot_override_individual_regression(self):
        scores = dict(raw_cm=1., linear_cm=1., planned_cm=1., final_cm=1.,
                      jerk_cm=.01, people={"8": 1., "9": 1.}, digits={"index": 1.})
        trial = dict(scores, planned_cm=.96, people={"8": .90, "9": 1.02})
        self.assertEqual(training.gate(scores, trial), ["person9"])
