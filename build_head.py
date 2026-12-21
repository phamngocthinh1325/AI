"""Offline calibration of the eleven studio portraits. Only used to rebuild the asset."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter

from motion import wearer, example
from prepare_models import ROOT
from presentation import with_host
from scenes import sample_shots, presented


def portraits():
    blank = Image.new("RGBA", (40, 40))
    for key, file, group in (("front", "static/linh.png", "top"), ("body", "assets/body.png", "outfit")):
        yield key, wearer(Image.open(ROOT/file).convert("RGB").resize((941,1672)), group, "")
    yield "palm", wearer(presented(blank, "palm", ""), "palm", "")
    for key in ("floor", "table"):
        yield key, with_host(blank, key)
    for key in ("cardigan", "headphones"):
        for i, shot in enumerate(example(list(sample_shots(key)), key)):
            if shot.mouth[2]:
                yield key+str(i), shot


def fit(net, shot, mp):
    # Local coordinates stay valid when a scene is cropped for a close-up.
    x, y, w, _ = shot.mouth
    side = 6*w
    box = (x-3*w, y-4*w, x+3*w, y+2*w)
    rgb = shot.image.crop(box).convert("RGB").resize((512,512), Image.Resampling.LANCZOS)
    out = net.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb)))
    if not out.face_landmarks:
        raise ValueError("Face not found")
    points = np.array([(p.x,p.y,p.z) for p in out.face_landmarks[0][:468]])*(side/w) - (3,4,0)
    if np.linalg.norm(points[[13,14], :2].mean(axis=0)) > .32:
        raise ValueError("Check lip anchor")
    points[:,2] -= points[[13,14],2].mean()
    pivot = points[[234,454]].mean(axis=0)
    print("ear centre", pivot.round(2), "chin", points[152].round(2), "nose", points[1].round(2))
    # A smooth continuation over the hairline limits curvature at the silhouette.
    yy, xx = np.mgrid[-4:2:192j, -3:3:192j]
    xy, z = points[:,:2], points[:,2]
    depth = LinearNDInterpolator(xy, z)(xx, yy)
    outside = ~np.isfinite(depth)
    smooth = gaussian_filter(NearestNDInterpolator(xy, z)(xx, yy), 7)
    depth[outside] = smooth[outside]
    depth = gaussian_filter(depth, 2.6)
    return depth.astype("f4"), pivot.astype("f4")


def main():
    import mediapipe as mp
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarker", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("assets/head_geometry.npz"))
    args = parser.parse_args()
    vision = mp.tasks.vision
    config = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.landmarker)),
        min_face_detection_confidence=.32, min_face_presence_confidence=.36)
    data = {}
    with vision.FaceLandmarker.create_from_options(config) as net:
        for key, shot in portraits():
            print(key, end=" ", flush=True)
            data[key], data[key+"_pivot"] = fit(net, shot, mp)
    np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()
