"""Audio-relative reactions for Enhanced, including the shared body track."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from choreography import Choreography, pause_blinks
from motion import Shot, performance, spoken_phrases
from movie import motion_tracks
from speech import Speech, envelope


def recording():
    rate = 12000
    t = np.arange(5 * rate) / rate
    sound = .12 * np.sin(2*np.pi*192*t)
    sound[(t < .32) | (t >= 1.72)] = 0.
    lips = np.zeros((500, 6))
    lips[32:172, 0] = .5
    # The question's SRT extends well past the phonation. The final cue
    # contains no speech and must not trigger a surprised expression.
    return Speech(sound, rate, [(0., 2.95, "Bạn thấy sao?"), (3., 4.5, "Ồ!")],
                  [0., 3.], lips)


def enhanced(speech):
    shot = Shot(None, gesture=12, direction=dict(style="natural", intensity="natural",
                                                interaction="none"))
    observed = SimpleNamespace(blinks=[(1.51, .06, .11)])
    cues = Choreography(speech, ([shot], [0., speech.duration]), observed)
    return motion_tracks([shot], speech, "friendly", cues)


class ExpressionTiming(TestCase):
    def test_audio_leads_subtitle_expiry_and_silent_cue_is_ignored(self):
        speech = recording()
        original = speech.srt(), speech.samples.copy(), speech.lips.copy()
        poses, _ = enhanced(speech)
        eyes = np.abs([p.refocus for p in poses])
        tilt = np.abs([p.incline for p in poses])
        self.assertGreater(eyes.max(), .9)
        self.assertLess(np.argmax(eyes)/30, 1.72)
        self.assertGreaterEqual(np.argmax(tilt) - np.argmax(eyes), 3)
        self.assertLess(eyes[52], .01)
        self.assertLess(np.argmax([p.brow for p in poses])/30, 1.72)
        self.assertLess(max(max(p.attention, p.brow, p.smile) for p in poses[84:]), .001)
        self.assertEqual(speech.srt(), original[0])
        np.testing.assert_array_equal(speech.samples, original[1])
        np.testing.assert_array_equal(speech.lips, original[2])

    def test_caption_wrap_does_not_restart_reaction_or_change_body(self):
        speech = recording()
        a, first = enhanced(speech)
        speech.captions[:1] = [(0., .79, "Bạn"), (.79, 2.95, "thấy sao?")]
        speech.cuts.insert(1, .79)
        b, second = enhanced(speech)
        self.assertEqual(a, b)
        self.assertEqual(first.samples, second.samples)
        np.testing.assert_array_equal(first.outputs, second.outputs)

    def test_multiple_sentences_in_one_caption_follow_words(self):
        speech = recording()
        speech.captions = [(0., 2.95, "Đỏ. Đẹp không?")]
        speech.words = [(0., .72, "Đỏ."), (.72, 1., "Đẹp"), (1., 2.95, "không?")]
        rms = envelope(speech.samples, speech.rate)
        self.assertEqual(list(spoken_phrases(speech, rms)),
                         [(.32, .72, "Đỏ."), (.72, 1.72, "Đẹp không?")])

    def test_blink_keeps_one_clock_across_shots_and_avoids_short_dips(self):
        speech = recording()
        poses, follow = enhanced(speech)
        blink = [p.blink for p in poses]
        self.assertAlmostEqual(np.argmax(blink)/30, 1.78, delta=1/30)
        np.testing.assert_allclose(blink, [s["blink"] for s in follow.samples], atol=.0001)
        energy = np.ones(300)
        energy[147:153] = 0.
        original = [(1.51, .06, .11)]
        self.assertEqual(list(pause_blinks(original, energy)), original)

    def test_insert_does_not_return_to_closed_eyes(self):
        rms = np.ones(300)
        rms[135:158] = 0.
        original = [(1.82, .06, .11)]
        self.assertAlmostEqual(list(pause_blinks(original, rms))[0][0], 1.47)
        self.assertEqual(list(pause_blinks(original, rms, [1.45])), original)
        self.assertEqual(list(pause_blinks([(1.46, .06, .11)], rms, [1.45])), [])

    def test_standard_and_render_replay(self):
        speech = recording()
        classic, _ = motion_tracks([Shot(None)], speech, "friendly")
        self.assertEqual(classic, list(performance(speech, 30)))
        a, first = enhanced(speech)
        b, second = enhanced(speech)
        self.assertNotEqual(classic[90].attention, a[90].attention)
        self.assertEqual(a, b)
        self.assertEqual(first.samples, second.samples)
