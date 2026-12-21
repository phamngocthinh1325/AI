"""Linh's local speech-to-expression network. Inference needs NumPy and the fitted weights."""
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("assets") / "articulation.npz"
DIALOGUE = WEIGHTS.with_name("dialogue.npz")
# Keep tone marks attached to their vowels, including the Vietnamese eSpeak
# conventions for rising tones and the unrounded vowel in "tư".
PHONES = ("^$.,!?;:", " ", "mbpɓ", "fv", "szʃʒ", "tdɗnlɲ", "kɡxhcŋɣ",
          "aɑɐæ", "ɛe", "ijɪ", "ɔɒ", "o", "uwʊ", "əɤɯɨy", "rɹ")
IDS = {symbol: i for i, group in enumerate(PHONES) for symbol in group}
CONTEXT = (-13, -8, -5, -3, -1, 0, 1, 3, 5, 8, 13)
SMOOTH = (1.75, 2.4, 2.2, 1.15, 1.9, 1.65)


def align(chunk):
    n = int(np.ceil(len(chunk.audio_float_array)*100/chunk.sample_rate))
    codes = np.zeros(n, dtype=np.int32)
    marks = np.zeros(n, dtype="f4")
    phones = chunk.phoneme_alignments or []
    cursor, previous = 0, 0
    for pos, mark in enumerate(phones):
        begin = round(cursor*100/chunk.sample_rate)
        cursor += mark.num_samples
        stop = round(cursor*100/chunk.sample_rate)
        symbol = mark.phoneme[0]
        if symbol in "ˈˌ" and pos+1 < len(phones):
            symbol = phones[pos+1].phoneme[0]
            marks[begin:stop] = 1. if mark.phoneme[0] == "ˈ" else .6
        if symbol in "0123456789ːˑ̪-ˈˌ" or (symbol == "ɜ" and previous in range(7,14)):
            code = previous
        else:
            code = IDS.get(symbol, 6)
        codes[begin:stop] = code
        previous = code
    if not phones:
        codes[:] = 13
    return codes, marks


def smooth(x, sigma):
    r = int(np.ceil(3*sigma))
    kernel = np.exp(-.5*(np.arange(-r,r+1)/sigma)**2)
    return np.convolve(np.pad(x, r, mode="edge"), kernel/kernel.sum(), "valid")


def features(audio, rate, codes, style):
    # 32 ms spectral windows every 10 ms. Relative bands reduce sensitivity to gain.
    n = len(codes)
    half = round(.016*rate)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, (half,half)), 2*half)
    frames = frames[np.arange(n)*rate//100]
    rms = np.sqrt(np.mean(frames*frames, axis=1))
    energy = np.clip(np.log1p(160*rms)/3.4, 0, 1.3)
    spectrum = abs(np.fft.rfft(frames*np.hanning(2*half), axis=1))
    bins = np.rint(np.array([70, 250, 500, 950, 1700, 2700, 4200, 7300])*2*half/rate).astype(int)
    bands = np.stack([spectrum[:,a:b].sum(1) for a,b in zip(bins,bins[1:])], 1)
    bands = np.sqrt(bands/(bands.sum(1, keepdims=True)+.05))
    data = np.column_stack((energy, bands, np.eye(len(PHONES))[codes]))
    context = [data[np.clip(np.arange(n)+dt,0,n-1)] for dt in CONTEXT]
    return np.column_stack([*context, np.full(n,style)]).astype("f4")


@lru_cache(maxsize=2)
def network(weights=WEIGHTS):
    with np.load(weights, allow_pickle=False) as src:
        if int(src["version"]) != 1:
            raise RuntimeError("Cần cập nhật mô hình khẩu hình của Linh.")
        return tuple((src[f"w{i}"], src[f"b{i}"]) for i in range(3))


def forward(x, layers):
    for i, (weight,bias) in enumerate(layers):
        x = x @ weight + bias
        if i < 2:
            np.maximum(x,0,out=x)
    return x


def phrasing(y, strength):
    """Refine synthetic speech using the dynamics learned from visual dialogue."""
    # Map phonetic controls into normalized aperture and width. Sample the
    # 100 Hz voice clock at the nine relative frame times of a 30 fps window.
    t = np.arange(len(y))
    jaw = y[:,0]
    width = .46+.44*y[:,2]-.34*y[:,1]
    z = np.clip(np.column_stack((jaw, width)),0,1)
    pos = t[:,None] + np.arange(-4,5)*(100/30)
    taps = np.stack([np.interp(pos,t,v) for v in z.T],axis=2)
    fitted = forward(taps.reshape(-1,18).astype("f4"), network(DIALOGUE)).clip(0,1)
    # Soften brief gaps but leave pressed lips and genuine pauses to the
    # alignment pass. The jaw can stay open between adjacent vowels.
    y[:,0] = .36*jaw + .64*fitted[:,0] + .105*strength*(1.-jaw)
    width_change = np.clip(fitted[:,1]-width,-.2,.2)
    y[:,2] += .86*width_change
    y[:,1] -= .62*width_change
    y[:,4] *= 1.-.21*y[:,1]
    return y


def articulation(chunk, tone):
    codes, _ = align(chunk)
    return from_audio(chunk.audio_float_array,chunk.sample_rate,codes,tone)


def from_audio(samples,rate,codes,tone):
    style = {"elegant":-1,"friendly":0,"lively":1}[tone]
    x = features(samples,rate,codes,style)
    prediction = forward(x, network())
    y = np.stack([smooth(v,s) for v,s in zip(prediction.T,SMOOTH)], axis=1)
    # Keep true silence silent. A short energy tail carries the end of a word.
    energy = x[:,CONTEXT.index(0)*(8+len(PHONES))]
    strength = np.clip((smooth(energy,2.6)-.045)*5.0, 0.,1.)
    # A short valley inside a word is not a full stop.
    active = np.clip((smooth(energy,5.1)-.065)*4.6,0.,1.)
    strength = np.maximum(strength,active*.80)
    y = phrasing(y, strength)
    y *= strength[:,None]
    # Guarantee a complete contact even for voiced "m", where audio energy
    # alone cannot determine whether the lips are closed.
    seal = (codes==2).astype("f4")
    y[:,3] = np.maximum(y[:,3], np.clip(smooth(seal,1.65)*1.56,0,1))
    y[seal>0,3] = 1.
    y[:,4] *= (1.-np.clip(y[:,3],0,1))
    y[:,0] *= 1.-np.clip(y[:,3],0,1)
    # Bound the approach to a lip seal from both directions. 0.073 per
    # 10 ms corresponds to about .03 eye distances per video frame.
    jaw = y[:,0].clip(0.,1.)
    for sequence in (jaw,jaw[::-1]):
        for i in range(1,len(sequence)):
            sequence[i] = min(sequence[i], sequence[i-1]+.073)
    y[:,0] = np.minimum(smooth(jaw,1.05),jaw+.018)
    y[seal>0,0] = 0.
    y[:,4] = np.minimum(y[:,4],3.8*y[:,0])
    return np.clip(y,0.,1.).astype("f4")
