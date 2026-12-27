"""Bake the two reviewed local hand textures. Offline build only (SciPy).

See HANDHELD_PHONE.md for the exact FLUX seeds and calibration. No product,
real hand, film or face reference is needed. Never run this during a render.
"""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as nd


def isolate(file, wide):
    with Image.open(file) as im:
        if im.size != (640, 896):
            raise ValueError("Expected the calibrated 640x896 plate")
        rgb = np.array(im.convert("RGB"), dtype=float)
    y, x = np.indices(rgb.shape[:2])
    r, g, b = rgb.transpose(2, 0, 1)
    # Exclude both chroma keys and the black rim. Only the largest hand
    # components survive. Extend skin behind the object for depth testing.
    skin = (r > .94*b) & (r > .97*g) & (r > 84)
    labels, _ = nd.label(skin)
    skin &= np.bincount(labels.ravel())[labels] > 550
    skin = nd.binary_fill_holes(nd.binary_closing(skin, iterations=2, border_value=0))
    skin[-2:] = skin[-3]
    skin[:, -2:] = skin[:, -3, None]
    if wide:
        x0, y0, x1, left, right, bottom = 150, 170, 493, 212, 429, 504
    else:
        x0, y0, x1, left, right, bottom = 105, 265, 640, 175, 434, 646
    # Pad the rear index behind the left rail. Only the three lower
    # fingertips and the pad of the thumb may cross in front of the glass.
    span = right-left
    u, v = (x-left)/span, (y-bottom)/span
    rear = ((u > .13) & (u < .955) & (v > -.76) & (v < 0))
    rear |= ((u > .86) & (u < 1.006) & (v > -.87) & (v < -.01))
    rear |= ((u > -.005) & (u < .1) & (v > -1.34) & (v < -1.22))
    rear |= ((u > (.04 if wide else .245)) & (u < .95) & (v > -.16) & (v < .02))
    alpha = nd.gaussian_filter((skin | rear).astype(float), .64)
    # Pull colour from *inside* the fingers at the AA boundary, avoiding
    # blue fringing, green pixels or bezel remnants when minified.
    core = nd.binary_erosion(skin & (r > g*.985) & (r > b), iterations=1)
    iy, ix = nd.distance_transform_edt(~core, return_distances=False, return_indices=True)
    colour = rgb[iy, ix].copy()
    if wide:
        # Match the studio's soft fill on the forearm and the elbow.
        # Neutralise the warm key light on the palm, blend into the
        # original arm's cross-sectional light profile at the elbow.
        colour *= np.array([.975, 1., 1.])
        colour[:, :, 2] += np.minimum(47., (r-b).clip(0)*.44)
        colour[:, :, 1] += np.minimum(18., (r-g).clip(0)*.22)
        ramp = np.clip((v-.31)/.97, 0., 1.)[..., None]
        arm = np.stack([np.interp(x, [229, 258, 309, 355, 401],
                                  stops) for stops in [(255, 254, 244, 224, 195),
                                  (253, 232, 199, 179, 151), (244, 219, 182, 165, 137)]], axis=2)
        colour += ramp*(arm-colour)*.91
    colour[alpha < .001] = 0.
    rgba = np.dstack([colour, alpha*255]).clip(0, 255).astype("uint8")
    return rgba[y0:, x0:x1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as out:
        np.savez_compressed(out, close=isolate(args.folder/"grip5731.png", False),
                            wide=isolate(args.folder/"grip5732.png", True))
