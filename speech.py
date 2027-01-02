"""Vietnamese speech, subtitles and backing track."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
import sys
import wave

import numpy as np

from prepare_models import ROOT, MODELS
from cinema import articulation, align
from vietnamese import pronunciation

sys.path.insert(0, str(ROOT / ".deps"))
from piper_tts import PiperVoice, SynthesisConfig


@lru_cache(maxsize=1)
def voice():
    return PiperVoice.load(MODELS / "vi.onnx", include_alignments=True)


@dataclass
class Speech:
    samples: np.ndarray
    rate: int
    captions: list
    cuts: list
    lips: np.ndarray
    words: tuple | list = ()

    def pose(self, seconds):
        # Align a contact slightly ahead of the acoustic onset.
        tick = min(len(self.lips)-1, max(0., (seconds+.025)*100))
        left = int(tick)
        a, b = self.lips[left], self.lips[min(left+1, len(self.lips)-1)]
        return tuple(map(float, a + (b-a)*(tick-left)))

    @property
    def duration(self):
        return len(self.samples) / self.rate

    def save(self, path, music=False):
        audio = mix_audio(self.samples, self.rate, music)
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, self.rate, 0, "NONE", ""))
            out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())

    def srt(self):
        def stamp(t):
            secs, ms = divmod(round(t * 1000), 1000)
            return f"{secs//3600:02}:{secs//60%60:02}:{secs%60:02},{ms:03}"
        return "\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}"
                           for i, (a, b, text) in enumerate(self.captions, 1)) + "\n"


def word_times(words, start, stop, boundaries):
    # Preserve real phoneme boundaries when Piper maps whitespace one-to-one.
    times = np.asarray([start, *boundaries, stop], dtype=float)
    if len(times) == len(words)+1 and np.all(np.diff(times)>.015):
        return times
    # Numbers and abbreviations can expand into multiple spoken words.
    # Match a monotone subsequence of the available boundaries to the text.
    weights = [min(9,len(w.strip(".,!?")))**.5+.55+.5*w.endswith(",") for w in words]
    expected = start+(stop-start)*np.cumsum([0.,*weights])/sum(weights)
    expected[-1] = stop
    candidates = sorted(set(v for v in boundaries if start<v<stop))
    for i in range(1,len(words)):
        near = [b for b in candidates if (expected[i-1]+expected[i])*.5 < b < (expected[i]+expected[i+1])*.5]
        if near:
            expected[i] = min(near,key=lambda v: abs(v-expected[i]))
    return expected


def caption_cues(line, start, stop, boundaries):
    words = line.split()
    times = word_times(words,start,stop,boundaries)
    i = 0
    while i < len(words):
        j = min(len(words), i+6)
        if len(words)-j == 1:
            j -= 1
        while j>i+1 and (len(" ".join(words[i:j]))>30 or times[j]-times[i]>2.05):
            j -= 1
        # Balance the last two groups. Avoid flashing a one- or two-word
        # tail for a fraction of a second when both groups have room.
        if j < len(words) and times[-1]-times[j] < .62:
            candidates = [k for k in range(i+2, j+1)
                          if len(words)-k <= 6 and len(" ".join(words[k:])) <= 30
                          and times[-1]-times[k] <= 2.05]
            if candidates:
                j = min(candidates, key=lambda k: abs(2*times[k]-times[i]-times[-1]))
        for k in range(i+3, j):
            if words[k-1].endswith((",", "?", "!", ".")) and len(words)-k>=2:
                j = k
                break
        yield float(times[i]), float(times[j]), " ".join(words[i:j])
        i = j


def envelope(samples, rate):
    edges = (np.arange(ceil(len(samples)*100/rate)+1)*rate//100).clip(max=len(samples))
    cumulative = np.cumsum(np.r_[0.,samples.astype("f8")**2])
    return np.sqrt(np.diff(cumulative[edges])/np.maximum(1,np.diff(edges)))


def mix_audio(samples, rate, music):
    rms = envelope(samples, rate)
    active = rms[rms>.002]
    if not len(active) or not np.isfinite(samples).all():
        raise ValueError("Không tìm thấy tiếng nói rõ trong bản thu.")
    # Keep a few loud transients from pushing the entire narration down.
    level = np.minimum(active, np.percentile(active, 97))
    voice_gain = np.clip(.119/np.sqrt(np.mean(level**2)),.6,3.)
    voice_track = samples*voice_gain
    audio = voice_track.copy()
    if music:
        level = np.clip(rms*voice_gain/.016,0,1)
        window = np.hanning(39)
        duck = np.convolve(np.pad(level,(13,25),mode="edge"),window/window.sum(),"valid")
        gain = np.interp(np.arange(len(audio))*100/rate,np.arange(len(duck)),1.35-.72*duck)
        audio += backing_track(rate,len(audio))*gain
    # Leave headroom for AAC overshoot. Only compress exceptional peaks.
    peak = np.abs(audio)
    return np.where(peak>.69, np.sign(audio)*(.69+.16*np.tanh((peak-.69)/.16)),audio)


def narrate(lines, tone="friendly", delivery="natural", *, speaker=None, phone_events=None, directed=False):
    speaker = speaker or voice()
    rate = speaker.config.sample_rate
    scale = {"friendly": 1.10, "lively": 1., "elegant": 1.19}[tone]
    # Keep existing jobs unchanged. In chat, delivery also changes actual
    # Piper pacing and variation before phoneme alignment and lip animation.
    noise, rhythm = .45, .245
    if directed:
        tempo, noise, rhythm = {"soft":(1.065,.37,.20), "clear":(1.025,.40,.215),
                                "natural":(1.,.45,.245)}[delivery]
        scale *= tempo
    audio = [np.zeros(round(rate*.205), dtype="f4")]
    cursor = len(audio[0])
    captions, cuts, events, timings = [], [], [], []
    for index,line in enumerate(lines):
        start = cursor / rate
        cuts.append(start)
        boundaries = []
        phrases = pronunciation(line)
        spoken = " ".join(phrases)
        if not spoken or len(spoken) > 1400:
            raise ValueError("Lời đọc trống hoặc quá dài sau khi đọc số. Hãy chia ngắn câu.")
        pace = .94 if not index and len(line.split())<=7 else (1.045 if line.endswith("?") else 1.)
        if len(spoken)>70:
            pace *= .975
        if any(c.isdigit() for c in line):
            pace *= 1.035
        config = SynthesisConfig(length_scale=scale*pace, noise_scale=noise, noise_w_scale=rhythm)
        for chunk in speaker.synthesize(spoken, syn_config=config, include_alignments=True):
            raw = chunk.audio_float_array
            if not len(raw):
                continue
            # Trim only the unused tail, never the interior of a consonant.
            voice_frames = np.flatnonzero(envelope(raw,rate)>.002)
            if not len(voice_frames):
                continue
            end = min(len(raw),round((voice_frames[-1]+6)*rate/100))
            part = raw[:end].copy()
            fade = min(len(part), round(rate*.006))
            part[-fade:] *= np.linspace(1.,0.,fade)
            if cursor/rate>start:
                boundaries.append(cursor/rate)
            if phone_events is not None:
                phone_events.append((round(cursor*100/rate),align(chunk)[0][:ceil(end*100/rate)]))
            events.append((round(cursor*100/rate), articulation(chunk,tone)[:ceil(end*100/rate)]))
            offset = cursor
            for phoneme in chunk.phoneme_alignments or []:
                offset += int(phoneme.num_samples)
                if phoneme.phoneme == " " and offset<cursor+end:
                    boundaries.append(offset/rate)
            audio.append(part)
            cursor += len(part)
        if cursor/rate <= start:
            raise ValueError("Linh chưa đọc được câu này. Hãy thử viết bằng tiếng Việt.")
        stop = cursor/rate
        # Use the actual Piper word spans for expanded prices and units.
        if len(phrases) == len(line.split()) and len(spoken.split()) > len(phrases):
            detailed = word_times(spoken.split(), start, stop, boundaries)
            offsets = np.cumsum([0, *(len(p.split()) for p in phrases)])
            times = detailed[offsets]
        else:
            times = word_times(line.split(), start, stop, boundaries)
        timings.extend((float(a),float(b),word) for a,b,word in zip(times,times[1:],line.split()))
        captions.extend(caption_cues(line,start,stop,times[1:-1]))
        pause = .185 if line.endswith("?") else (.142 if line.endswith((".", "!")) else .084)
        if index + 1 < len(lines) and (len(line.split()) > 12 or any(c.isdigit() for c in line)):
            pause += .062
        if directed and delivery=="soft":
            pause += .045
        audio.append(np.zeros(round(rate*pause), dtype="f4"))
        cursor += len(audio[-1])
    audio.append(np.zeros(round(rate*.135),dtype="f4"))
    cuts[0] = 0
    samples = np.concatenate(audio)
    levels = envelope(samples,rate)
    lips = np.zeros((len(levels),6),"f4")
    for start, track in events:
        length = min(len(track),len(lips)-start)
        lips[start:start+length] = track[:length]
    jaw, detail, teeth = {"natural": (1.,1.,1.), "soft": (.78,.83,.66),
                          "clear": (1.14,1.10,1.08)}[delivery]
    lips *= np.array((jaw, detail, detail, 1., teeth, 1.),dtype="f4")
    # Ease into rest across real pauses. Keep voiced m/b/p seals authoritative.
    gate = np.convolve(np.pad((levels>.002).astype(float),6),np.hanning(13)/6,"valid")
    lips *= np.clip(gate[:,None]*2.7,0.,1.)
    lips[:20] = 0
    np.minimum(lips, 1., out=lips)
    return Speech(samples,rate,captions,cuts,lips,timings)


def backing_track(rate, size):
    """Original soft electric-piano arpeggio, deliberately below the voice."""
    result = np.zeros(size, dtype="f4")
    chords = ((53, 60, 64, 69), (55, 62, 65, 71), (52, 59, 62, 67), (57, 60, 64, 71))
    beat = rate * 60 / 94
    for step in range(int(size * 2 / beat) + 1):
        index = int(step * beat / 2)
        chord = chords[(step // 8) % 4]
        midi = chord[(0, 1, 2, 3, 1, 2, 3, 2)[step % 8]]
        t = np.arange(min(int(rate * 1.6), size-index)) / rate
        phase = 2 * np.pi * 440 * 2**((midi-69)/12) * t
        envelope = np.minimum(1, 50*t) * np.exp(-3.8*t)
        result[index:index+len(t)] += .018 * (np.sin(phase) + .21*np.sin(phase*2)) * envelope
    fade = min(size, rate)
    result[-fade:] *= np.linspace(1, 0, fade)
    return result
