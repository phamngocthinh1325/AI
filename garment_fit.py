"""Front short-sleeve plate for the supplied Linh portrait, in native pixels."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# Polygon follows the actual edge, preserving foreground arms, ears and denim.
EDGE=[(368,705),(377,717),(399,734),(428,747),(472,759),(505,762),
(544,760),(578,755),(603,746),(617,735),(621,721),(650,736),(651,739),
(679,751),(714,758),(757,761),(787,765),(813,778),(836,794),(852,813),
(864,841),(872,875),(875,917),(874,968),(879,997),(883,1028),
(844,1043),(799,1058),(754,1068),(750,1098),(740,1120),(722,1152),(710,1190),
(698,1215),(701,1240),(695,1254),(688,1261),(685,1281),(691,1304),
(688,1316),(679,1326),(680,1341),(693,1348),(697,1358),(695,1367),
(686,1376),(687,1392),(681,1397),(632,1413),(580,1426),(535,1433),
(471,1437),(410,1432),(352,1423),(295,1410),(269,1401),(262,1392),
(263,1382),(269,1372),(275,1367),(274,1357),(281,1347),(279,1330),
(268,1322),(265,1310),(271,1291),(266,1271),(258,1265),(257,1251),
(249,1241),(251,1218),(242,1193),(234,1148),(229,1104),(223,1051),
(190,1046),(147,1034),(104,1020),(86,1010),(93,975),(93,904),(101,845),
(110,809),(125,780),(147,758),(180,742),(196,736),(250,736),(296,733),
(325,727),(355,716)]

# Torso center and half width measured at shoulder, chest, waist and hem.
SEAMS = np.array([(705,493,284), (950,491,270), (1070,489,266), (1170,478,245),
                  (1250,473,219), (1330,480,211), (1437,476,207)])


@lru_cache(maxsize=1)
def _panel():
    mask = Image.new("L", (941*3, 1672*3))
    ImageDraw.Draw(mask).polygon([(3*x, 3*y) for x,y in EDGE], fill=255)
    mask = mask.resize((941, 1672), Image.Resampling.LANCZOS)
    mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1.22))
    box = mask.getbbox()
    return box, mask.crop(box)


def _outline(piece):
    """Require a continuous torso with a shorter sleeve on each side."""
    if piece is None or piece.mode != "RGBA":
        return None
    w, h = piece.size
    if min(w, h) < 64 or not .60 < w/h < 1.45:
        return None
    solid = np.asarray(piece.getchannel("A")) > 190
    left = solid.argmax(1)
    right = w-1-solid[:, ::-1].argmax(1)
    chest = slice(round(.57*h), round(.82*h))
    a, b = int(np.median(left[chest])), int(np.median(right[chest]))
    if not .40*w < b-a < .91*w or abs(a+b-w) > .16*w:
        return None
    sleeve = slice(int(.1*h), int(.5*h))
    overhang = np.minimum(a-left[sleeve], right[sleeve]-b)
    if (overhang > .055*(b-a)).sum() < .06*h:
        return None
    lower = slice(int(.57*h), int(.95*h))
    if np.max((right-left)[lower]) > 1.20*(b-a):
        return None
    body = slice(int(.19*h), int(.979*h)+2)
    if (solid[body, a:b].mean(1) < .92).any():
        return None
    if ((right-left+1-solid.sum(1))[body] > .045*w).any():
        return None
    return left, right, a, b


def fit(base, piece):
    """Preserve central print scale and shade with existing fabric folds."""
    if base.size != (941, 1672) or base.mode != "RGB":
        return None
    outline = _outline(piece)
    if outline is None:
        return None
    left, right, a, b = outline
    (x0, y0, x1, y1), matte = _panel()
    pixels = np.asarray(piece)
    h = piece.height
    scale = (1437-706)/(h-1)
    center = (a+b)/2
    xs = np.arange(x0, x1, dtype="f4")
    texture = np.empty((y1-y0, x1-x0, 3), dtype="f4")
    ys, centers, widths = SEAMS.T
    for i, y in enumerate(range(y0, y1)):
        # Do not project a back label onto the neck. Use cloth below it.
        v = np.clip((y-706)/scale, .19*h, .979*h)
        row = int(v)
        delta = xs - np.interp(y, ys, centers)
        radius = np.interp(y, ys, widths)
        limit = min(radius*.84, (b-a)*scale*.41)
        lo = max(a, left[row], left[row+1])+2
        hi = min(b, right[row], right[row+1])-2
        if lo > center-limit/scale or hi < center+limit/scale:
            return None
        # One uniform central scale. Only ease the margins towards side seams.
        u = np.interp(delta, [-radius-142, -radius, -limit, limit, radius, radius+142],
                      [min(lo, max(left[row], left[row+1])+3), lo, center-limit/scale,
                       center+limit/scale, hi, max(hi, min(right[row], right[row+1])-3)])
        ix = u.astype("i4")
        q = (u-ix)[:, None]
        upper = (1-q)*pixels[row, ix, :3] + q*pixels[row, ix+1, :3]
        lower = (1-q)*pixels[row+1, ix, :3] + q*pixels[row+1, ix+1, :3]
        texture[i] = upper + (v-row)*(lower-upper)
    gray = base.crop((x0, y0, x1, y1)).convert("L")
    light = np.asarray(gray, "f4")
    diffuse = np.asarray(gray.filter(ImageFilter.GaussianBlur(12)), "f4")
    gain = np.clip((light/211)**1.12+(light-diffuse)*.0045, .57, 1.23)
    texture *= gain[..., None]
    texture += .23*np.maximum(0, light-210)[..., None]
    out = base.copy()
    out.paste(Image.fromarray(texture.clip(0, 255).astype("uint8")), (x0, y0), matte)
    return out
