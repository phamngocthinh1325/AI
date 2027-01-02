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
    if kind in ("table", "floor"):
        from presentation import studio
        base = studio(kind == "floor")
    elif kind == "desk":
        from presenter import separate
        base = separate()[0]
    else:
        path = {"minh":"assets/minh.png","front":"static/linh.png","hand":"assets/hand.png","body":"assets/body.png"}[kind]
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


# Native plate coordinates, never inferred from an uploaded photograph.
_PLATES = {"front": (497,561,104), "body": (474,248,44), "hand": (342,574,112),
           "desk": (268,366,51), "table": (268,366,51), "floor": (144,261,30),
           "minh": (491,485,114)}


def registered(shot):
    kind = {1:"front", 2:"hand", 6:"front", 9:"table", 10:"floor",
            11:"minh", 12:"desk", 13:"hand", 14:"hand"}.get(shot.gesture)
    if shot.gesture == 1 and shot.portrait:
        kind = {"body":"body", "palm":"hand", "table":"table", "floor":"floor"}.get(shot.portrait)
    if (not kind or (kind == "front" and shot.portrait)
            or shot.surface or shot.mouth[2] != _PLATES[kind][2]):
        return None
    return kind


def _ramp(value):
    v = np.clip(value, 0., 1.)
    return v*v*(3.-2.*v)


def _fringe(base, mask, shot):
    """Recover high-contrast hairs at the edge of the low-resolution matte."""
    if shot.portrait == "minh":
        return mask
    x,y,w,_ = shot.mouth
    box = (max(0,int(x-2.35*w)), max(0,int(y-5.65*w)),
           min(base.width,int(x+2.35*w)), min(base.height,int(y+1.56*w)))
    if box[0] >= box[2] or box[1] >= box[3]:
        return mask
    crop = mask.crop(box)
    guide = base.crop(box).convert("L")
    blur = guide.filter(ImageFilter.GaussianBlur(max(1.,.032*w)))
    detail = ImageChops.difference(guide, blur)
    band = crop.filter(ImageFilter.GaussianBlur(.12*w))
    band = band.point([min(255, max(0, (a-2)*7)) for a in range(256)])
    recover = detail.point([min(255, max(0, (a-4)*16)) for a in range(256)])
    recover = ImageChops.multiply(band, recover)
    # Avoid picking up the flowers to the left of the palm studio and
    # leave the fine curls below the ears to their own moving layer.
    yy, xx = np.ogrid[:guide.height, :guide.width]
    fade = _ramp((y-box[1]-yy-.53*w)/(.57*w))
    if shot.portrait == "palm":
        fade = fade*_ramp(((xx+box[0]-x)/w+1.98)/.40)
    recover = Image.fromarray(np.rint(np.asarray(recover)*fade).astype("uint8"))
    updated = mask.copy()
    updated.paste(ImageChops.lighter(crop, recover), box)
    return updated


def _locks(image, mask, changed, shot, kind):
    """Separate loose hair from the curtain in two measured strips.

    Retain actual strand colours, including backlit edges. Estimate the hidden
    curtain with normalized convolution inside the strips, excluding skin,
    earrings, clothing and any new pixels from the product. Work on a small
    crop in plate coordinates so reframing doesn't change the extraction.
    """
    if kind == "minh":
        return image, mask, None
    x, y, w, _ = shot.mouth
    box = (max(0,int(x-2.12*w)), max(0,int(y-.94*w)),
           min(image.width,int(x+2.12*w)), min(image.height,int(y+1.65*w)))
    if box[0] >= box[2] or box[1] >= box[3]:
        return image, mask, None
    src = image.crop(box)
    # Inside and outside limits follow the jaw, neck and line of the collar.
    yy, xx = np.indices((src.height, src.width), dtype="f4")
    u, v = (xx+box[0]+.5-x)/w, (yy+box[1]+.5-y)/w
    palm = kind == "hand"
    rows = [-.94, -.48, -.1, .16, .40, .74, 1.08, 1.42, 1.65]
    left = [1.53,1.41,1.46,1.14,1.,.92,1.02,1.48,1.85] if not palm else [
            1.48,1.41,1.39,1.09,.95,.97,1.21,1.74,1.88]
    right = [1.55,1.46,1.44,1.14,.94,.88,.93,1.09,1.42] if not palm else [
             1.42,1.32,1.28,.99,.82,.72,.74,.93,1.22]
    inner = np.where(u<0, np.interp(v, rows, left), np.interp(v, rows, right))
    outer = np.where(u<0, (1.77 if palm else 2.08)-.42*np.clip(v+.15,0,1),
                     (1.92 if palm else 2.10)-.36*_ramp((v+.24)/.66))
    gate = _ramp((abs(u)-inner)/.10)*_ramp((outer-abs(u))/.16)
    gate *= _ramp((v+.88)/.55)*_ramp((1.50-v)/.44)
    if palm:
        gate *= np.where(u<0, _ramp((1.58-.28*np.clip(v+.34,0,1)-abs(u))/.13), 1.)
    protected = changed.crop(box).filter(ImageFilter.MaxFilter(5))
    gate *= (np.asarray(protected) == 0)
    if not gate.any():
        return image, mask, None
    weight = np.rint(gate*255).astype("uint8")
    rgba = src.convert("RGBA")
    rgba.putalpha(Image.fromarray(weight))
    # Blur premultiplied data so skin/prop colours cannot bleed into the fill.
    low = rgba.convert("RGBa").filter(ImageFilter.GaussianBlur(max(1.,.057*w))).convert("RGBA")
    pixels = np.asarray(src, "f4")
    residual = pixels - np.asarray(low, "f4")[:,:,:3]
    contrast = np.max(abs(residual), axis=2)
    amount = gate*_ramp((contrast-4.)/10.)
    amount[amount*contrast < 1.] = 0.
    clean = np.rint(pixels-residual*amount[:,:,None]).clip(0,255)
    alpha = np.minimum(1., contrast/64.)*amount
    # Recover an unassociated foreground that recomposes to the source.
    for limit in (np.max((pixels-clean)/np.maximum(255.-clean,1.), axis=2),
                  np.max((clean-pixels)/np.maximum(clean,1.), axis=2)):
        alpha = np.maximum(alpha, limit)
    alpha = np.ceil(255*alpha).clip(0,255).astype("uint8")
    if alpha.max() < 12:
        return image, mask, None
    colour = clean + (pixels-clean)*(255./np.maximum(1,alpha)[:,:,None])
    layer = Image.fromarray(np.rint(colour).clip(0,255).astype("uint8"))
    layer.putalpha(Image.fromarray(alpha))
    image = image.copy()
    image.paste(Image.fromarray(clean.astype("uint8")), box)
    mask = mask.copy()
    mask.paste(0, box, Image.fromarray(weight).filter(ImageFilter.GaussianBlur(.018*w)))
    # Store just the cropped premultiplied layer for bilinear GPU sampling.
    bounds = ((box[0]-x)/w, (box[1]-y)/w, src.width/w, src.height/w)
    return image, mask, (bounds, src.size, layer.convert("RGBa").tobytes())


def prepare(image, shot, predict, *, layers=False):
    """Return room RGB + actor alpha, or None if uncalibrated.

    With layers=True also return the source without loose hair and its
    optional RGBA ribbon texture. Never mutate the cached studio plate.
    """
    kind = registered(shot)
    if not kind:
        return None
    x, y, _ = _PLATES[kind]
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
    locks = None
    if layers:
        mask = _fringe(base, mask, shot)
        fill_mask = mask
        clean, mask, locks = _locks(shot.image.convert("RGB"), mask, changed, shot, kind)
        if locks:
            image = ImageOps.fit(clean, image.size, Image.Resampling.LANCZOS)
    mask = ImageOps.fit(mask, image.size, Image.Resampling.BILINEAR)
    if layers:
        # Never bake the old strands into the stationary plate, even where
        # the segmenter classified them as background.
        fill_mask = ImageOps.fit(fill_mask, image.size, Image.Resampling.BILINEAR)
    room = _fill(image, fill_mask if layers else mask)
    if room is None:
        return None
    if layers:
        # Smooth only the newly revealed curtain. Preserve original detail
        # elsewhere and avoid block boundaries from the fill pyramid.
        radius = max(1., shot.landmarks(shot.mouth)[2]*image.width/720*.085)
        halo = fill_mask.point([min(255, a*16) for a in range(256)])
        halo = halo.filter(ImageFilter.GaussianBlur(radius)).point([min(255,a*4) for a in range(256)])
        room.paste(room.filter(ImageFilter.GaussianBlur(radius)), mask=halo)
    room.putalpha(mask)
    return (image, room, locks) if layers else room
