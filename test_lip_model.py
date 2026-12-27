"""Opt-in articulation correction, runtime bounds and train/validation isolation."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import cinema
from pilot import train_articulation as trainer


class LipTrial(TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        cinema._adapter.cache_clear()
        self.addCleanup(cinema._adapter.cache_clear)

    def test_batched_context_matches_individual_phone_filters(self):
        channels = len(cinema.PHONES)
        center = cinema.CONTEXT.index(0)*(8+channels)
        for n in (1, 3, 40):
            x = np.zeros((n, len(cinema.CONTEXT)*(8+channels)+1), "f4")
            ids = np.arange(n)
            phones = np.eye(channels, dtype="f4")[ids % channels]
            x[:, center+8:center+8+channels] = phones
            out = cinema._temporal_features(x, np.zeros((n, 6), "f4"))
            pos = 22  # Skip the predictions, acoustic features and their products.
            for sigma, offset in ((1.6, 0), (3., 0), (3., 4), (5., -3)):
                ref = np.stack([cinema.smooth(c, sigma) for c in phones.T], axis=1)
                ref = ref[np.clip(ids+offset, 0, n-1)].astype("f4")
                np.testing.assert_array_equal(out[:, pos:pos+channels], ref)
                pos += channels*(2 if offset else 3)
            self.assertEqual(pos, out.shape[1])

    def test_default_never_needs_adapter(self):
        os.environ.pop("LINH_LIP_MODEL", None)
        sound = np.zeros(160, "f4")
        ids = np.zeros(1, "i4")
        with patch.object(cinema, "_adapter", side_effect=AssertionError):
            self.assertEqual(cinema.selected(), "base")
            classic = cinema.from_audio(sound, 16000, ids, "friendly")
            for mode in ("base", "other", "../trial"):
                os.environ["LINH_LIP_MODEL"] = mode
                self.assertEqual(cinema.selected(), "base")
                np.testing.assert_array_equal(classic, cinema.from_audio(sound, 16000, ids, "friendly"))

    def test_missing_or_replaced_adapter_blocks_trial(self):
        os.environ["LINH_LIP_MODEL"] = "trial"
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"trial.npz"
            for key in ("TRIAL", "DIALOGUE", "WEIGHTS"):
                with patch.object(cinema, key, p):
                    with self.assertRaisesRegex(RuntimeError, "LINH_LIP_MODEL=base"):
                        cinema.from_audio(np.zeros(160), 16000, np.zeros(1, "i4"), "friendly")
                    p.write_bytes(b"not a model")
                    with self.assertRaisesRegex(RuntimeError, "LINH_LIP_MODEL=base"):
                        cinema._adapter()

    def test_silence_seals_and_replay(self):
        t = np.arange(16000)/16000.
        sound = (.12*np.sin(190*2*np.pi*t)).astype("f4")
        sound[9000:] = 0.
        original = sound.copy()
        ids = np.resize(np.repeat([7, 3, 2, 10, 12], 8), 100)
        ids[58:] = 0
        os.environ["LINH_LIP_MODEL"] = "base"
        base = cinema.from_audio(sound, 16000, ids, "friendly")
        os.environ["LINH_LIP_MODEL"] = "trial"
        self.assertEqual(cinema.selected(), "trial")
        for tone in ("elegant", "lively", "friendly"):
            y = cinema.from_audio(sound, 16000, ids, tone)
            self.assertEqual(y.shape, (100, 6))
            self.assertTrue(((y >= 0) & (y <= 1)).all())
            np.testing.assert_array_equal(y[ids == 2, 0], 0.)
            np.testing.assert_array_equal(y[ids == 2, 3], 1.)
            np.testing.assert_array_equal(y[-8:], 0.)
            np.testing.assert_array_equal(y, cinema.from_audio(sound, 16000, ids, tone))
        self.assertGreater(float(np.max(abs(y-base))), .001)
        np.testing.assert_array_equal(sound, original)
        os.environ["LINH_LIP_MODEL"] = "base"
        np.testing.assert_array_equal(base, cinema.from_audio(sound, 16000, ids, "friendly"))

    def test_no_overlap_by_sentence(self):
        parts = trainer.splits()
        for part in ("validation", "test"):
            self.assertGreaterEqual(len(parts[part]), 10)
        with patch.object(trainer, "VALID", [parts["test"][0].upper().rstrip(".")]):
            with self.assertRaises(ValueError):
                trainer.splits()

    def test_gate_guards_runtime_and_contact(self):
        base = dict(raw_mae=.05, final_mae=.1, delta_mae=.03, bilabial_ticks=2, sealed_jaw_max=0.)
        improved = dict(base, raw_mae=.04, final_mae=.09)
        self.assertTrue(trainer.passes(base, improved))
        for key, value in (("raw_mae", .06), ("final_mae", .11), ("delta_mae", .04),
                           ("bilabial_ticks", 0), ("sealed_jaw_max", .1)):
            self.assertFalse(trainer.passes(base, {**improved, key:value}))
