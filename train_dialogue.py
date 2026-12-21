"""Train a short-range expression model from 30 fps local dialogue clips.

Only two ratios per frame are learned. No face image, identity, speaker waveform,
or source text is embedded in the exported weights. Use separate scenes for validation.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

# Coordinates are measured in units of outer eye distance.
def measure(net, path):
    import mediapipe as mp
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-vf",
           r"fps=30,crop=min(iw\,ih):min(iw\,ih),scale=480:480", "-pix_fmt", "rgb24",
           "-f", "rawvideo", "pipe:1"]
    rows = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            frame = 0
            while raw := proc.stdout.read(480*480*3):
                pixels = np.frombuffer(raw, np.uint8).reshape(480,480,3)
                result = net.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=pixels))
                frame += 1
                if not result.face_landmarks:
                    continue
                p = np.array([(pt.x*480,pt.y*480) for pt in result.face_landmarks[0]])
                eyes = p[263]-p[33]
                scale = np.linalg.norm(eyes)
                if scale < 25:
                    continue
                c, s = eyes/scale
                x,y = ((p-p[1]) @ np.array([[c,-s],[s,c]])/scale).T
                rows.append((frame-1,scale,*p[1],y[14]-y[13],x[291]-x[61]))
        finally:
            proc.stdout.close()
        if proc.wait():
            raise ValueError("Could not read " + str(path))
    return np.asarray(rows).reshape(-1,6)


def shots(track):
    if len(track)<24:
        return
    cuts = ((np.diff(track[:,0]) != 1) | (abs(np.diff(np.log(track[:,1]))) > .095) |
            (np.linalg.norm(np.diff(track[:,2:4], axis=0),axis=1) > track[:-1,1]*.25))
    for s in np.split(track, np.flatnonzero(cuts)+1):
        if len(s)<24 or np.min(s[:,1])<68 or np.ptp(s[:,4])<.042:
            continue
        yield s[:,4:6]


def examples(tracks, seed, repeats):
    rng = np.random.default_rng(seed)
    clean = np.concatenate([np.stack([s[i-4:i+5] for i in range(4,len(s)-4)]) for s in tracks])
    clean = np.clip((clean-[0.,.33])/[.16,.25],0,1)
    # Corrupt only the inputs with timing noise, gaps and over-articulation.
    # Each target is measured from the original, uncorrupted shot.
    target = .20*clean[:,3] + .60*clean[:,4] + .20*clean[:,5]
    x,y = [],[]
    for _ in range(repeats):
        noisy = clean + rng.normal(size=clean.shape)*rng.uniform(.025,.115,(len(clean),1,1))
        missing = rng.random((len(clean),9))<.07
        noisy[missing,0] *= .22
        x.append(np.clip(noisy,0,1).reshape(-1,18))
        y.append(target)
    return np.vstack(x).astype("f4"), np.vstack(y).astype("f4")


def train(train_tracks,valid_tracks,dest):
    from sklearn.neural_network import MLPRegressor
    from threadpoolctl import threadpool_limits
    from cinema import forward
    if not train_tracks or not valid_tracks:
        raise ValueError("Use clear, centered speaking faces in both partitions.")
    x,y = examples(train_tracks,13,18)
    xv,yv = examples(valid_tracks,17,4)
    net = MLPRegressor(hidden_layer_sizes=(32,16), random_state=77, learning_rate_init=.003,
                       batch_size=160,alpha=.002)
    best = np.inf
    with threadpool_limits(limits=1):
        for epoch in range(32):
            net.partial_fit(x,y)
            layers = list(zip(net.coefs_,net.intercepts_))
            errors = np.abs(forward(xv,layers)-yv).mean(axis=0)
            if float(errors.mean())<best:
                best = float(errors.mean())
                weights = {f"w{i}":w.copy() for i,(w,b) in enumerate(layers)}
                weights.update({f"b{i}":b.copy() for i,(w,b) in enumerate(layers)})
                metrics = dict(train_frames=sum(map(len,train_tracks)),valid_frames=sum(map(len,valid_tracks)),
                               train_shots=len(train_tracks),valid_shots=len(valid_tracks),
                               epoch=epoch+1,valid_mae=errors.tolist(),
                               input_mae=np.abs(xv[:,8:10]-yv).mean(axis=0).tolist())
    if not np.isfinite(best) or np.any(np.array(metrics["valid_mae"])>=metrics["input_mae"]):
        raise ValueError("Validation failed. Previous weights were kept.")
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,version=1,metrics=json.dumps(metrics),**weights)
    tmp.replace(dest)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--valid", type=Path, nargs="+", required=True)
    parser.add_argument("--landmarker", type=Path)
    parser.add_argument("--output", type=Path, default=Path("assets/dialogue.npz"))
    args = parser.parse_args()
    if {p.resolve() for p in args.train} & {p.resolve() for p in args.valid}:
        parser.error("Separate training clips and validation clips.")
    net = None
    if args.landmarker:
        import mediapipe as mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(
            model_asset_path=str(args.landmarker)), num_faces=1,
            min_face_detection_confidence=.34,min_face_presence_confidence=.4)
        net = vision.FaceLandmarker.create_from_options(options)
    def read(paths):
        out = []
        for path in paths:
            track = np.load(path,allow_pickle=False) if path.suffix==".npy" else measure(net,path)
            out.extend(shots(track))
        return out
    try:
        if not net and any(p.suffix!=".npy" for p in args.train+args.valid):
            parser.error("--landmarker is required for video inputs")
        train(read(args.train), read(args.valid), args.output)
    finally:
        if net:
            net.close()
