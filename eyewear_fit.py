"""Conservative front-view eyewear registration for the calibrated Linh portrait."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def _axis(piece):
    """Return the roll of two connected, approximately frontal lens silhouettes."""
    # Work on a bounded matte. Transparent lenses still need a complete rim.
    w, h = 256, round(256 * piece.height / piece.width)
    if not 63 <= h <= 132:
        return None
    rgba = np.asarray(piece.resize((w, h), Image.Resampling.BOX))
    mask = rgba[:, :, 3] >= 96
    center = np.flatnonzero(mask[:, w // 2])
    if not len(center) or not .10 <= center.mean() / h <= .65:
        return None
    if np.ptp(center) + 1 > .37 * h or np.max(np.diff(center), initial=0) > 2:
        return None

    # A bridge must actually join both frames. Ignore sparse edge noise.
    # Image.fromarray can borrow read-only memory. Floodfill needs a writable copy.
    connected = Image.fromarray(mask.astype("uint8")).copy()
    ImageDraw.floodfill(connected, (w // 2, int(center[0])), 2)
    main = np.asarray(connected) == 2
    if main.sum() < .97 * mask.sum():
        return None
    padded = ImageOps.expand(Image.fromarray(main.astype("uint8")), 1)
    ImageDraw.floodfill(padded, (0, 0), 3)
    solid = np.asarray(padded)[1:-1, 1:-1] != 3
    if not .43 <= solid.mean() <= .89:
        return None

    heights, coverage, opacity = [], [], []
    for start in (26, 158):
        region = solid[:, start:start + 72]
        if region.sum(0).min() < .42 * h or region.mean() < .62:
            return None
        y = np.nonzero(region)[0].mean()
        heights.append(y)
        coverage.append(region.sum())
        lens = rgba[round(y) - h // 7:round(y) + h // 7, start + 12:start + 60]
        opacity.append(lens[:, :, 3].mean())
        # White background trapped inside the rim would hide both eyes.
        if (lens.min(axis=2) > 223).mean() > .6:
            return None
    if min(coverage) < .80 * max(coverage) or abs(opacity[0] - opacity[1]) > 70:
        return None
    dy = heights[1] - heights[0]
    if abs(dy) > .15 * h:
        return None
    return math.atan2(dy, 132)


def fit(base, piece):
    """Fit isolated RGBA eyewear once, or return None for a table/photo fallback."""
    if (base is None or base.size != (941, 1672) or piece is None or
            piece.mode != "RGBA"):
        return None
    box = piece.getchannel("A").point(lambda a: 255 if a > 40 else 0).getbbox()
    if not box or box[2] - box[0] < 120:
        return None
    piece = piece.crop(box)
    angle = _axis(piece)
    if angle is None:
        return None

    # Same eye line as motion.wearer. Positive PIL angles turn anticlockwise.
    # Use one isotropic scale so the original rims and logos keep their shape.
    width = 300
    frame = piece.resize((width, round(width * piece.height / piece.width)),
                         Image.Resampling.LANCZOS)
    frame = frame.rotate(math.degrees(angle + .05), Image.Resampling.BICUBIC, expand=True)
    x, y = 488 - frame.width // 2, 432 - frame.height // 2
    plate = base.convert("RGB")
    alpha = frame.getchannel("A")
    shadow = alpha.filter(ImageFilter.GaussianBlur(3)).point(lambda a: a * .22)
    plate.paste((46, 26, 29), (x + 2, y + 4, x + frame.width + 2, y + frame.height + 4), shadow)
    plate.paste(frame, (x, y), alpha)
    return plate
