"""Prepare three local UV textures for phone_actions. Requires SciPy only here.

Only use the calibrated FLUX plates documented in PHONE_ACTIONS.md.
The receiving hand uses a four-finger rear surface and separate thumb.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from scipy import ndimage as nd


def surface(folder, seed):
    with Image.open(folder/f"grip{seed}.png") as src:
        if src.size != (640, 896):
            raise ValueError("Unexpected texture calibration.")
        rgb = np.array(src.convert("RGB"), float)
    y, x = np.indices(rgb.shape[:2])
    r, g, b = rgb.transpose(2, 0, 1)
    foreground = (r > b*.91) & (r > 83)
    labels, counts = nd.label(foreground)
    if not counts:
        raise ValueError("Missing hand")
    fg = nd.binary_fill_holes(labels == np.argmax(np.bincount(labels.ravel())[1:])+1)
    a = nd.gaussian_filter(fg.astype(float), .73)
    if seed == 6312:
        # Only the thumb and thenar eminence, feathered into the palm.
        edge = np.interp(y,[220, 315, 345, 363, 380, 428, 495, 561],
                          [368, 371, 378, 378, 369, 315, 312, 375])
        a *= np.clip((x-edge)/np.clip((y-345)*.32, 1., 40.), 0., 1.)
        a *= np.clip((563-y)/49., 0., 1.)
    core = nd.binary_erosion(fg & (r > b), iterations=1)
    iy, ix = nd.distance_transform_edt(~core, return_distances=False, return_indices=True)
    tex = rgb[iy, ix].copy()
    tex[:, :, 2] += (tex[:, :, 0]-tex[:, :, 2])*(.27 if seed!=8839 else .19)
    tex *= [.976, .941, .98]
    tex[a < .001] = 0
    return np.dstack((tex, a*255)).clip(0, 255).astype("uint8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("xb") as handle:
        np.savez_compressed(handle, swipe=surface(args.folder,716), palm=surface(args.folder,8839),
                            thumb=surface(args.folder,6312))
