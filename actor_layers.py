"""Separate a calibrated presenter from the room without segmenting the uploaded SKU."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from prepare_models import ROOT


def _box(x, radius=6):
    """Local mean in linear time, with replicated image boundaries."""
    k = 2*radius+1
    for _ in range(2):
        padded = np.pad(x, ((radius+1, radius), (0, 0)), mode="edge")
        integral = np.cumsum(padded, axis=0, dtype=np.float64)
        x = ((integral[k:] - integral[:-k])/k).astype("f4").T
    return x


def _refine(base, prob):
    # The segmentation is only 320 px high. Use a local linear fit to the
    # original luminance to line up the soft contour with hair and sleeves.
    size = (base.width//2, base.height//2)
    guide = np.asarray(base.convert("L").resize(size), "f4")/255
    matte = np.asarray(Image.fromarray(prob).resize(size, Image.Resampling.BILINEAR))
    mu, mean = _box(guide), _box(matte)
    var = np.maximum(0., _box(guide*guide)-mu*mu)
    slope = (_box(guide*matte)-mu*mean)/(var+.0025)
    edge = _box(slope)*guide + _box(mean-slope*mu)
    alpha = np.clip((.8*edge+.2*matte-.12)/.60, 0., 1.)
    return Image.fromarray(np.rint(alpha*255).astype("uint8")).resize(base.size)


@lru_cache(maxsize=3)
def _plate(kind, predict):
    if kind == "desk":
        from presenter import separate
        base = separate()[0]
    else:
        path = {"front":"static/linh.png","hand":"assets/hand.png","body":"assets/body.png"}[kind]
        with Image.open(ROOT/path) as src:
            base = src.convert("RGB").resize((941, 1672))
    prob = np.asarray(predict("u2netp", base, (320, 320)), dtype="f4")
    if (prob.shape != (320, 320) or not np.isfinite(prob).all()
            or not .10 < (prob > .5).mean() < .85):
        return None
    return base, _refine(base, prob)


def _fill(image, mask):
    """Extend visible room colors into disocclusions, never sample actor pixels."""
    # A narrow safety margin keeps antialiasing and fine hairs out of the fill.
    known = mask.point([255 if a <= 3 else 0 for a in range(256)])
    known = known.filter(ImageFilter.MinFilter(5))
    rgb = image.copy()
    rgb.putalpha(known)
    # PIL resizes RGBA premultiplied. A hole contributes zero, not black.
    pyramid = [rgb]
    while min(rgb.size) > 2:
        size = ((rgb.width+1)//2, (rgb.height+1)//2)
        rgb = rgb.resize(size, Image.Resampling.BOX)
        pyramid.append(rgb)
    if not rgb.getchannel("A").getbbox():
        return None
    room = Image.new("RGB", rgb.size, tuple(round(x) for x in
                     np.average(np.asarray(rgb)[:, :, :3], axis=(0,1),
                                weights=np.asarray(rgb.getchannel("A")))))
    for rgb in reversed(pyramid):
        room = room.resize(rgb.size, Image.Resampling.BILINEAR)
        room.paste(rgb, mask=rgb.getchannel("A"))
    return room


def prepare(image, shot, predict):
    """Return a stationary RGB plate plus actor alpha, or None if uncalibrated."""
    kind = {1:"front", 12:"desk", 13:"hand", 14:"hand"}.get(shot.gesture)
    if shot.portrait == "body" and shot.coordinated_wear:
        kind = "body"
    if kind is None or (kind == "front" and shot.portrait):
        return None
    x, y, w = {"front":(497,561,104), "body":(474,248,44), "hand":(342,574,112), "desk":(268,366,51)}[kind]
    if shot.mouth[2] != w:
        return None
    plate = _plate(kind, predict)
    if plate is None:
        return None
    base, mask = plate
    left, top = int(x-shot.mouth[0]), int(y-shot.mouth[1])
    right, bottom = left + shot.image.width, top + shot.image.height
    if min(left, top) < 0 or right > base.width or bottom > base.height:
        return None
    box = (left, top, right, bottom)
    base, mask = base.crop(box), mask.crop(box)
    # Use the actual composited pixels. No class, color or expected product
    # rectangle is required, and holes in e.g. a handle remain holes.
    delta = ImageChops.difference(base, shot.image.convert("RGB"))
    r, g, b = delta.split()
    delta = ImageChops.lighter(ImageChops.lighter(r,g),b)
    changed = delta.point([min(255, max(0, (v-2)*26)) for v in range(256)])
    if changed.histogram()[255] > changed.width*changed.height*.65:
        return None
    # Close isolated sub-pixel holes where the prop meets a similarly coloured wall.
    changed = changed.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask = ImageChops.lighter(mask, changed.filter(ImageFilter.GaussianBlur(.6)))
    mask = ImageOps.fit(mask, image.size, Image.Resampling.BILINEAR)
    room = _fill(image, mask)
    if room is None:
        return None
    room.putalpha(mask)
    return room
