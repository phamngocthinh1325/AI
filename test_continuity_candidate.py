"""Offline regression checks for the separate adaptive candidate."""
import json
from hashlib import sha256
from pathlib import Path
import unittest

import numpy as np

from continuity import CAP, DIGEST, GROUPS
from pilot import train_continuity_candidate as candidate


class AdaptiveMotion(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1028)
        self.params = np.r_[.09,self.rng.normal(size=candidate.SIZE)]

    def test_reversal_and_holds(self):
        sample = self.rng.normal(size=(64,6))*.003
        sample[25:35] = .02
        for i,key in enumerate(GROUPS):
            y = candidate.predict(sample,key,self.params)
            backward = candidate.predict(sample[::-1],key,self.params)[::-1]
            np.testing.assert_allclose(y,backward,atol=1e-13)
            np.testing.assert_array_equal(y[26:34],sample[26:34])
            np.testing.assert_array_equal(y[[0,-1]],sample[[0,-1]])
            self.assertLessEqual(abs(y-sample).max(),CAP[i]+1e-12)

    def test_linear_and_invalid_inputs(self):
        for count in (0,1,2,3,7,33):
            x = np.arange(count)[:,None]*np.array([.02,-.03,.05])
            np.testing.assert_allclose(candidate.predict(x,"head",self.params),x,atol=1e-12)
        with self.assertRaises(ValueError):
            candidate.predict(np.array([[np.nan]]),"head",self.params)
        with self.assertRaises(ValueError):
            candidate.predict(np.ones((7,3)),"head",np.zeros_like(self.params))

    def test_independent_fit_and_bounded_trajectory(self):
        rows = []
        for n in (59,122,134):
            x = np.sin(np.arange(n)[:,None]*.04)*.02
            rows.append(candidate.equations(x,[x,x+self.rng.normal(size=x.shape)*.001],"head",.09))
        params = candidate.fit(candidate.omitted(rows,1),.09,1e-6,1.)
        np.testing.assert_array_equal(params,candidate.fit([rows[0],rows[2]],.09,1e-6,1.))
        x = np.sin(np.arange(110)[:,None]*.06)*.02
        noisy = x+self.rng.normal(size=x.shape)*.001
        out = candidate.predict(noisy,"head",params)
        self.assertLess(abs(x-out).mean(),abs(x-noisy).mean())

    def test_frozen_record(self):
        source = Path(candidate.__file__)
        record = json.loads(source.with_name("continuity_candidate.json").read_text("utf8"))
        self.assertEqual(record["baseline"],DIGEST)
        self.assertEqual(record["source"],sha256(source.read_text("utf8").encode()).hexdigest())
        self.assertEqual([r["group"] for r in record["groups"]],list(GROUPS))
        for row in record["groups"]:
            for name in ("cross_val_ratios","historical_ratios"):
                self.assertEqual(len(row[name]),4)
                self.assertTrue(all(0. < v < 1. for v in row[name]))
            self.assertTrue(all(.98 < v < 1.02 for v in row["clean_range"]))