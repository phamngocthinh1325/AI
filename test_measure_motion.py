"""Known-motion controls for the decoded palm shot A/B analysis."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from measure_motion import MARKS, movement, templates, track, lip_lead, subtitle_cues


class Tracking(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.frame = rng.integers(40, 170, (400, 540), dtype=np.uint8)
        self.kernels = templates(self.frame)

    def sequence(self, offsets):
        frames = [np.roll(self.frame, shift, 1) for shift in offsets]
        return (0, frames, np.zeros(len(frames)))

    def test_recover_translation_despite_level_change(self):
        shifted = np.roll(self.frame, (6, -9), (0,1)) + 30
        pts, score, _ = track([shifted], self.kernels)
        self.assertGreater(score.min(), .995)
        np.testing.assert_allclose(pts[0], np.array(MARKS)+[-9,6], atol=.06)

    def test_measure_jitter_and_ignore_cut(self):
        smooth = self.sequence(range(15))
        shifted = self.sequence(range(-9,6))
        baseline = movement([smooth,shifted],self.kernels)
        self.assertAlmostEqual(baseline['speed_mean'],1.,places=3)
        self.assertLess(baseline['accel_p95'],.004)
        self.assertEqual(baseline['motion_steps'],28)
        jitter = movement([self.sequence([0,1,2,3,10,5,6,7,8,9,10,11,12,13,14])],self.kernels)
        self.assertGreater(jitter['speed_max'],6.)
        self.assertGreater(jitter['accel_p95'],4.)
        still = movement([self.sequence([0]*15)],self.kernels)
        self.assertEqual(still['speed_mean'],0.)

    def test_blank_has_no_metrics(self):
        clip = (0, [np.zeros_like(self.frame)]*15, np.ones(15))
        failed = movement([clip],self.kernels)
        self.assertEqual(failed['good_marks_pct'],0.)
        self.assertNotIn('accel_p95',failed)

    def test_lag_sign_and_silence(self):
        signal = np.random.default_rng(3).random(80)
        self.assertEqual(lip_lead([(signal,np.roll(signal,2))])['lead_ms'],67)
        self.assertEqual(lip_lead([(signal,np.roll(signal,-1))])['lead_ms'],-33)
        self.assertIsNone(lip_lead([(signal,np.zeros(80))]))

    def test_multiline_subtitles(self):
        sample = "1\n00:00:00,205 --> 00:00:01,006\nMàu xanh\nnày có\n\n2\n00:00:01,006 --> 00:00:01,900\nhợp gu bạn không?\n"
        with patch.object(Path,'read_text',return_value=sample):
            self.assertEqual(subtitle_cues(Path('demo.mp4')),[
                (205,1006,"Màu xanh này có"),(1006,1900,"hợp gu bạn không?")])


if __name__ == '__main__':
    unittest.main()
