from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import os
import json

import numpy as np

import continuity as c
import checkpoints


class ResidualMotion(TestCase):
    def test_stable_fallback_and_locks(self):
        rng=np.random.default_rng(45)
        for i,key in enumerate(c.GROUPS):
            x=rng.normal(0,.001,(200,3))
            x[60:100]=.03
            with patch.dict(os.environ,LINH_CONTINUITY="1"):
                a=c.correct(x,key)
            with patch.dict(os.environ,LINH_CONTINUITY="residual"):
                b=c.correct(x,key)
                np.testing.assert_allclose(c.correct(x[::-1],key),b[::-1],atol=1.e-10)
            self.assertLessEqual(np.max(abs(b-x)),c.CAP[i]+1.e-10)
            np.testing.assert_array_equal(b[61:99],x[61:99])
            np.testing.assert_array_equal(b[[0,-1]],x[[0,-1]])
            delta=lambda y:np.linalg.norm(np.diff(y,n=3,axis=0),axis=0)
            self.assertTrue((delta(b)<=delta(a)+1e-10).all())
            self.assertTrue((abs(b.std(axis=0)/a.std(axis=0)-1)<=.01).all())
            self.assertTrue((delta(b)<delta(a)).any())

    def test_timing_training_contract(self):
        report=json.loads((Path(__file__).parent/"pilot"/"temporal_selection.json").read_text("utf8"))
        self.assertTrue(report["passed"] and report["timing"] and report["passive"])
        self.assertEqual(report["baseline"],c.DIGEST)
        self.assertEqual(report["model"],c.RESIDUAL_DIGEST)
        self.assertEqual(report["actor"],18)
        self.assertEqual([r["group"] for r in report["groups"]],list(c.GROUPS))
        for row in report["groups"]:
            self.assertTrue(max(row["ratios"])<1.)
        omega=np.linspace(0,np.pi,65)[:,None]
        gains=1.-(1.-np.cos(omega*np.arange(1,c.RADIUS+1)))@c.residual_weights().T
        self.assertTrue(((gains>=-1.e-7)&(gains<=1.0000001)).all())

    def test_model_integrity(self):
        self.addCleanup(c.residual_weights.cache_clear)
        c.residual_weights.cache_clear()
        with patch.object(c,"MODEL",Path(__file__)):
            with self.assertRaises(RuntimeError):
                c.residual_weights()
        self.assertFalse(c.residual_weights().flags.writeable)

    def test_checkpoint_does_not_mix_modes(self):
        self.addCleanup(checkpoints.versions.cache_clear)
        for flag,mode in (("1",False),("residual",True)):
            with patch.dict(os.environ,LINH_CONTINUITY=flag):
                checkpoints.versions.cache_clear()
                self.assertEqual(checkpoints.versions()["residual"],mode)
