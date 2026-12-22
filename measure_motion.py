"""Compare two Linh Studio 30 fps portrait renders with palm shots.

The same fixed grayscale landmark templates from the reference are used for
both clips. Units are pixels at 540 x 960, including any camera motion.
No cloud service, optional ML library, or render-time motion data is used.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np


FPS, WIDTH, ROWS = 30, 540, 400
# Calibrated on Linh's palm portrait. The nose is the lip-area anchor.
MARKS = ((191, 307), (145, 243), (225, 238), (111, 247), (267, 241))
HALF = 12
MIN_NCC = .72


def decode(*args):
    return subprocess.check_output(args, timeout=150)


def ncc(frame, kernel, previous, radius=5):
    """Search an integer grid then refine the correlation peak per axis."""
    x, y = np.rint(previous).astype(int)
    h = HALF
    window = frame[y-h-radius:y+h+radius+1, x-h-radius:x+h+radius+1].astype('f4')
    size = 2*h + 1
    if window.shape != (size+2*radius, size+2*radius):
        return previous, -1.
    patches = np.lib.stride_tricks.sliding_window_view(window, (size, size))
    # Integral sums avoid materializing thousands of normalized templates.
    def sums(a):
        t = np.pad(a, ((1, 0), (1, 0))).cumsum(0, dtype='f8').cumsum(1)
        s = t[size:,size:] - t[:-size,size:] - t[size:,:-size] + t[:-size,:-size]
        return s
    norm = np.sqrt(np.maximum(1., sums(window**2) - sums(window)**2 / size**2))
    scores = np.einsum('ijxy,xy->ij', patches, kernel) / norm
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    def offset(v, i):
        if 0 < i < len(v)-1:
            a, b, c = v[i-1:i+2]
            if 2*b > a + c:
                return .5 * (c-a) / (2*b-a-c)
        return 0.
    dx = col + offset(scores[row], col)
    dy = row + offset(scores[:,col], row)
    return np.array([x+dx-radius, y+dy-radius]), float(scores[row,col])


def templates(frame):
    result = []
    for x,y in MARKS:
        tile = frame[y-HALF:y+HALF+1, x-HALF:x+HALF+1].astype('f4')
        tile -= tile.mean()
        result.append(tile / max(1., np.linalg.norm(tile)))
    return result


def track(frames, kernels):
    points = np.full((len(frames), len(MARKS), 2), np.nan)
    dark = np.full(len(frames), np.nan)
    confidence = np.zeros(points.shape[:2])
    for i, frame in enumerate(frames):
        if np.ptp(frame) < 4:
            continue
        for j, (anchor, kernel) in enumerate(zip(MARKS, kernels)):
            prev = points[i-1,j] if i else np.full(2, np.nan)
            if np.isfinite(prev).all():
                match, score = ncc(frame, kernel, prev)
                if score < MIN_NCC or np.linalg.norm(match-prev, ord=np.inf) > 4.95:
                    match, score = ncc(frame, kernel, anchor, 39)
            else:
                match, score = ncc(frame, kernel, anchor, 39)
            confidence[i,j] = score
            if score >= MIN_NCC and np.linalg.norm(match-anchor) < 45:
                points[i,j] = match
        if np.isfinite(points[i,0]).all():
            x, y = np.rint(points[i,0]).astype(int)
            region = frame[y+8:y+45, x-19:x+27]
            # Darkness inside the mouth only approximates lip aperture.
            dark[i] = np.maximum(70.-region, 0.).mean()
    return points, confidence, dark


def lip_lead(tracks):
    """Positive lag means image leads sound. This is not phoneme alignment."""
    scores = []
    for lag in range(-5, 6):
        pairs = []
        for aperture, loudness in tracks:
            if len(aperture) > 10:
                pairs.append(np.column_stack((aperture[5:-5],
                                              loudness[5+lag:len(aperture)-5+lag])))
        if not pairs:
            return None
        xy = np.concatenate(pairs)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) < 30 or min(xy.std(0)) < 1e-6:
            return None
        scores.append(float(np.corrcoef(xy.T)[0,1]))
    best = int(np.argmax(scores))
    return dict(peak_r=round(max(scores), 3), zero_r=round(scores[5], 3),
                lead_ms=round((best-5)*1000/FPS) if max(scores) > .25 and best not in (0,10) else None,
                samples=len(xy))


def movement(clips, kernels):
    """Estimate screen motion only where at least three marks survived."""
    confidence, speed, acceleration, timestamps, spread, lips = [], [], [], [], [], []
    accepted = 0
    for start, frames, energy in clips:
        pts, score, aperture = track(frames, kernels)
        confidence.append(score)
        good = np.isfinite(pts[:,:,0])
        accepted += int(good.sum())
        lips.append((aperture, energy))
        # Only compare frames in one shot, using shared visible landmarks.
        for order, values in ((1,speed), (2,acceleration)):
            for i,row in enumerate(np.diff(pts,n=order,axis=0)):
                valid = row[np.isfinite(row).all(axis=1)]
                if len(valid) >= 3:
                    values.append(float(np.linalg.norm(np.median(valid,axis=0))))
                    if order == 1:
                        timestamps.append(round((start+i+1)/FPS,3))
        span = np.linalg.norm(pts[:,1]-pts[:,2],axis=1)
        span = span[np.isfinite(span)]
        if len(span):
            spread.append(float(np.percentile(span,95)-np.percentile(span,5)))
    scores = np.concatenate(confidence)
    result = dict(palm_frames=len(scores), good_marks_pct=round(100*accepted/scores.size,2),
                  ncc_median=round(float(np.median(scores)),4), motion_steps=len(speed),
                  lip_proxy=lip_lead(lips))
    if len(acceleration) >= .8*len(scores):
        result.update(speed_mean=round(float(np.mean(speed)),4),
                      speed_max=round(max(speed),4), peak_s=timestamps[int(np.argmax(speed))],
                      accel_p95=round(float(np.percentile(acceleration,95)),4),
                      brow_span_range=round(max(spread),4) if spread else None)
    return result


def subtitle_cues(path):
    text = path.with_suffix('.srt').read_text(encoding='utf-8-sig')
    def millis(s):
        h,m,sec,ms = map(int,re.split('[:,.]',s))
        return ((60*h+m)*60+sec)*1000+ms
    result = []
    for block in re.split(r'\n\s*\n',text.strip()):
        _, timing, words = block.split('\n',2)
        a,b = timing.split('-->')
        result.append((millis(a),millis(b),' '.join(words.split())))
    return result


def measure(path, kernels=None):
    checks = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['checks']
    data = json.loads(decode('ffprobe','-v','error','-show_streams','-of','json',str(path)))
    video, audio = (next(s for s in data['streams'] if s['codec_type']==kind)
                    for kind in ('video','audio'))
    if video['r_frame_rate']!='30/1' or video['width']*16!=video['height']*9:
        raise ValueError('Expected a 9:16 render at 30 fps.')
    ranges = []
    for i,angle in enumerate(checks['angles']):
        if angle=='palm':
            a,b = np.ceil(np.array(checks['cuts'][i:i+2])*FPS).astype(int)
            if b-a > 14:
                ranges.append((a+4,b-4))  # Skip dissolves on both boundaries.
    if not ranges:
        raise ValueError('No usable palm shots. The templates are specific to Linh.')
    select = '+'.join(f'between(n,{start},{stop-1})' for start, stop in ranges)
    vf = f"select='{select}',scale=540:960:flags=area,crop=540:400:0:0,format=gray"
    raw = decode('ffmpeg','-v','error','-i',str(path),'-an','-vf',vf,
                 '-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','-')
    frames = np.frombuffer(raw,'u1').reshape(-1,ROWS,WIDTH)
    if sum(b-a for a,b in ranges)!=len(frames):
        raise ValueError('Decoded frame count disagrees with the shot plan.')
    pcm = np.frombuffer(decode('ffmpeg','-v','error','-i',str(path),'-vn','-ac','1',
                              '-ar','48000','-f','f32le','-'),'<f4')
    # RMS centred exactly on each video timestamp, not half a frame later.
    available = (len(pcm)+800)//1600
    energy = np.sqrt(np.mean(np.pad(pcm**2,(800,0))[:available*1600].reshape(-1,1600),1))
    clips, cursor = [], 0
    for a,b in ranges:
        clips.append((a,frames[cursor:cursor+b-a],np.log1p(energy[a:b]*100)))
        cursor += b-a
    kernels = kernels or templates(frames[0])
    result = movement(clips,kernels)
    result['av_ms'] = round(1000*max(abs(float(video[k])-float(audio[k]))
                                      for k in ('duration','start_time')))
    return result, kernels, pcm, subtitle_cues(path)


def compare(before, after):
    a, kernels, wave_a, cues_a = measure(before)
    b, _, wave_b, cues_b = measure(after,kernels)
    matching = [s[2] for s in cues_a]==[s[2] for s in cues_b]
    delta = max(abs(x[i]-y[i]) for x,y in zip(cues_a,cues_b) for i in (0,1)) if matching else None
    return dict(base=a,new=b,pcm_equal=bool(np.array_equal(wave_a,wave_b)),
                srt_text_equal=matching,srt_max_delta_ms=delta)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline,args.candidate),allow_nan=False))
