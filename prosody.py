"""Offline head and upper-body motion from the clean voice (before music)."""

import numpy as np


def fundamental(samples, rate, count):
    """Normalized autocorrelation in 44 ms windows, one estimate every 10 ms."""
    contour = np.zeros(count)
    if rate < 1600 or not len(samples):
        return contour
    stride = max(1, rate//7600)
    hz = rate/stride
    size = 2*round(.022*hz)
    signal = np.pad(samples[::stride].astype(float), size//2)
    lo, hi = int(hz/435), int(hz/95)
    lags = np.arange(lo, hi+1)
    for first in range(0, count, 384):
        pos = np.arange(first, min(count, first+384))
        idx = np.minimum(np.rint(pos*hz/100).astype(int), len(signal)-size)
        data = signal[idx[:,None]+np.arange(size)]
        data -= data.mean(axis=1, keepdims=True)
        energy = np.cumsum(np.pad(data*data, ((0,0),(1,0))), axis=1)
        spectrum = np.fft.rfft(data, n=size*2)
        corr = np.fft.irfft(abs(spectrum)**2, n=size*2)[:,lags]
        norm = energy[:,size-lags]*(energy[:,[-1]]-energy[:,lags])
        ac = corr/np.sqrt(np.maximum(norm,1e-12))
        # Favor the first strong peak over octave errors on harmonics.
        peak = (ac[:,1:-1] > ac[:,:-2]) & (ac[:,1:-1] >= ac[:,2:])
        score = np.where(peak, ac[:,1:-1], 0.)
        pick = (score-.13*lags[1:-1]/hi).argmax(axis=1)
        good = (score[np.arange(len(pos)),pick]>.54) & (energy[:,-1] > size*1e-6)
        contour[pos[good]] = hz/lags[pick[good]+1]
    return contour


def head_track(speech, time, energy, stress, amount):
    """Connect held poses with smooth turns. Brief accent nods are independent."""
    track = np.zeros((4, len(time)))
    f0 = fundamental(speech.samples, speech.rate, len(energy))
    voiced = (f0>0) & (energy>.105)
    if not np.any(energy>.12):
        return track
    pitch = np.zeros_like(energy)
    if voiced.sum() >= 5:
        hz = np.log2(f0[voiced])
        pitch[voiced] = np.clip((hz-np.median(hz))/max(.16, np.std(hz)), -2., 2.)
    # Integrate across syllables so lexical tones never drive a twitch per vowel.
    def smooth(values, radius):
        window = np.hanning(radius*2+1)
        return np.convolve(np.pad(values, radius, mode="edge"), window/window.sum(), "valid")
    contour = smooth(pitch, 21)
    prominence = smooth(.47*energy.clip(0,1) + .53*stress + .18*abs(pitch), 10)
    # Place transitions at audible onsets, pauses, or strong accents inside a
    # long utterance. Caption wrapping must not produce a spurious head turn.
    active = np.flatnonzero(energy>.12)
    onsets = active[np.r_[True, np.diff(active)>18]]
    last = active[-1]
    cues = [int(onsets[0])]
    while last-cues[-1] > 112:
        prev = cues[-1]
        pauses = onsets[(onsets>=prev+84)&(onsets<=prev+188)]
        if pauses.size:
            target = int(pauses[0])
        else:
            region = active[(active>=prev+98)&(active<=prev+182)]
            if region.size:
                target = int(region[np.argmax(prominence[region]-.003*abs(region-prev-141))])
            else:
                target = int(active[active>=prev+98][0])
        if target > last-23:
            break
        cues.append(target)
    # Vary the initial side and the sequence of held poses with the opening.
    # The initial direction is an artistic choice.
    opening = next((text for _,_,text in speech.captions
                    if text.rstrip().endswith(("?", "!", "."))), "")
    lead = float(contour[cues[0]:cues[0]+44].mean())
    side = 1. if opening.endswith("?") or lead >= 0 else -1.
    offset = 0 if opening.endswith("?") or not opening else (3 if opening.endswith("!") else 4)
    previous = np.zeros(4)
    for i, (start, stop) in enumerate(zip(cues, cues[1:]+[last+1])):
        end = min(stop, start+180)
        beat = start+np.argmax(prominence[start:end])
        lift = float(contour[start:end].mean())
        swing = float(np.clip(contour[beat]-contour[start], -1., 1.))
        emphasis = float(np.clip(prominence[beat], .22, 1.))
        # Tilt, facing direction and chin height have different time scales.
        # Keep some poses near neutral so each accent needn't reverse a turn.
        k = i+offset
        tilt = side*(.87, -.94, -.31, .68, -.85, .14, .74, -.67)[k%8]
        facing = side*(-.42, .95, -.82, .25, .77, -.65, -.12)[k%7]
        height = (.55, -.57, .79, -.14, -.64, .64, .20)[k%7]
        # Keep orientation through an uninterrupted breath instead of
        # reversing left/right at every accent.
        pose = np.array((.112*height+.058*lift, .148*facing-.039*lift+.026*swing,
                         tilt*(.094+.068*emphasis)+.018*swing, .066*facing-.067*tilt))
        onset = start/100
        if i:
            # Return to rest during an extended silence.
            rest = active[active<start][-1]/100+.22
            if onset-rest > .92:
                track -= previous[:,None]*transition(time-rest, .78)
                previous[:] = 0
        if i and onset-rest < 0.:
            pose = .76*pose + .24*previous
        delay = np.array((.035, -.055, .025, .16))[:,None]
        duration = np.array((.65, .83, .88, .96))[:,None] * (1.1-.22*emphasis)
        move = transition(time-onset+.18-delay, duration)
        track += (pose-previous)[:,None]*move
        previous = pose
    track -= previous[:,None]*transition(time-last/100+.12, .79)
    track[0] += .061*np.interp(time-.08, np.arange(len(contour))/100, contour)
    return track * amount**.78


def transition(elapsed, duration):
    t = np.clip(elapsed/duration, 0., 1.)
    return t*t*t*(10.+t*(6.*t-15.))
