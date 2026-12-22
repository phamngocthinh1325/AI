"""Choose layouts from the item and keep product coordinates independent of Linh's rig."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from motion import Shot

SIZE = (720, 1280)
PLACEMENTS = {"auto", "table", "floor", "palm", "photo", "minh", "flow", "demo"}


def placement(group, name, requested="auto"):
    if requested != "auto":
        return requested
    name = name.casefold()
    if group in ("top", "bottom", "outfit", "headphones"):
        return "wear"
    if group == "accessory" and re.search(r"\b(kính|mũ|nón|sunglasses|glasses|hat|cap)\b", name):
        return "wear"
    if group == "furniture" or re.search(
            r"\b(tủ lạnh|máy giặt|máy rửa bát|máy lọc (nước|không khí)|máy hút bụi|robot hút bụi|"
            r"xe đạp|máy chạy bộ|lều cắm trại|xe đẩy|đàn piano|piano|va li|vali|tivi|ti vi|"
            r"máy sấy quần áo|quạt đứng|sofa|washing machine|refrigerator|treadmill|bicycle)\b", name):
        return "floor"
    if group == "other" or (group == "decor" and re.search(r"treo tường|rèm|thảm", name)):
        return "photo"
    if (group == "beauty" and "dầu gội" not in name) or (group == "accessory" and not re.search("khăn|thắt lưng|tất", name)):
        return "palm"
    if group in ("bag", "tech", "stationery") and re.search(
            r"\b(ví|tai nghe nhét tai|điện thoại|smartphone|iphone|chuột máy tính|đồng hồ|"
            r"bộ sạc|pin sạc|usb|bút|earbuds)\b", name):
        return "palm"
    return "table"


def matte_for(image, predict):
    """Trust an explicit alpha channel. Reject ambiguous or clipped inferred masks."""
    if "product_alpha" in image.info:
        return image.info["product_alpha"]
    small = np.asarray(image.resize((320, 320)), "f4")
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    bg = np.median(border, axis=0)
    delta = np.max(np.abs(small - bg), axis=2)
    spread = np.quantile(np.max(np.abs(border - bg), axis=1), .90)
    if spread > 62 or delta.max() < 12:
        return None
    alpha = predict("u2netp", image, (320, 320))
    solid = alpha > .5
    if not .012 < solid.mean() < .94 or np.mean((alpha > .2) & (alpha < .8)) > .24:
        return None
    edges = np.array([solid[0], solid[-1], solid[:, 0], solid[:, -1]])
    if edges.mean() > .15:
        return None
    mask = Image.fromarray((255*np.clip((alpha-.18)/.63, 0, 1)).astype("uint8"))
    if spread < 10:
        # On studio backgrounds the network can select just the picture on
        # the package. Reconstruct the enclosing silhouette, keeping white labels.
        contrast = delta > 48
        missed = contrast & (alpha < .2)
        if missed.mean() > .026 and missed.sum() > .16*contrast.sum():
            outline = Image.fromarray((contrast*255).astype("uint8"))
            outline = outline.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
            padded = ImageOps.expand(outline, 1)
            ImageDraw.floodfill(padded, (0, 0), 100)
            support = np.asarray(padded)[1:-1, 1:-1] != 100
            if support.mean() > .90 or (solid & support).sum() < .8*solid.sum():
                return None
            mask = Image.fromarray((255*support).astype("uint8")).filter(ImageFilter.GaussianBlur(.65))
    return mask.resize(image.size, Image.Resampling.LANCZOS)


def isolate(image, predict):
    alpha = matte_for(image, predict)
    if alpha is None:
        return None
    box = alpha.point(lambda v: 255 if v > 40 else 0).getbbox()
    if not box or min(box[2]-box[0], box[3]-box[1]) < 8:
        return None
    piece = image.crop(box).convert("RGBA")
    alpha = alpha.crop(box)
    if "product_alpha" in image.info:
        # read_image composites on white for CLIP. Undo that matte at the edge.
        rgb = np.asarray(piece, "f4")[:, :, :3]
        a = np.asarray(alpha, "f4")[:, :, None]
        piece = Image.fromarray(np.clip(255+(rgb-255)*255/np.maximum(1, a), 0, 255).round().astype("uint8"))
    piece.putalpha(alpha)
    piece.info["source_box"] = box
    return piece


@lru_cache(maxsize=2)
def studio(floor):
    with Image.open(Path(__file__).with_name("assets") / "studio-sets.png") as sheet:
        w, h = sheet.width//2, sheet.height
        return sheet.crop((w if floor else 0, 0, w*2 if floor else w, h)).convert("RGB")


def grounded(piece, center, base, bounds, size=SIZE):
    scale = size[0]/720
    bounds = tuple(round(v*scale) for v in bounds)
    center, base = round(center*scale), round(base*scale)
    item = ImageOps.contain(piece, bounds, Image.Resampling.LANCZOS)
    w, h = item.size
    left = center-w//2
    shade = Image.new("L", size)
    # Project contact shadows separately under each support, including chair legs.
    opacity = np.asarray(item.getchannel("A")) > 96
    y = h-np.argmax(opacity[::-1], axis=0)
    keep = opacity.any(axis=0) & (y > .8*h)
    depth = max(7, min(25, h//12))
    draw = ImageDraw.Draw(shade)
    for col in np.flatnonzero(keep):
        x = int(left+col)
        bottom = int(base-h+y[col])
        draw.line((x, bottom-depth//2, x, bottom+depth//2), fill=140)
    layer = Image.new("RGBA", size, (62, 36, 27))
    layer.putalpha(shade.filter(ImageFilter.GaussianBlur(6*scale)))
    layer.alpha_composite(item, (left, base-h))
    return layer


def with_host(piece, mode, size=SIZE):
    if mode == "floor":
        layer = grounded(piece, 482, 1100, (348, 806), size)
        return Shot(studio(True), (144,261,30,-.04), (140,225,39,-.04), 10, overlay=layer, portrait="floor")
    if mode == "photo":
        piece = ImageOps.expand(piece.convert("RGBA"), 8, "white")
    layer = grounded(piece, 297, 942, (410, 436), size)
    return Shot(studio(False), (268,366,51,-.03), (261,302,66,-.04), 9, overlay=layer, portrait="table")


# Targets in normalized product coordinates. A segment must stay on the
# actual silhouette, even on gaps between handles or individual supports.
ROUTES = {
    "bottom": (.29, .09, .56, .09),
    "outfit": (.31, .75, .50, .79),
    "accessory": (.32, .58, .51, .60),
    "shoes": (.28, .71, .65, .74),
    "bag": (.28, .49, .34, .29),
    "tech": (.24, .73, .5, .72),
    "appliance": (.24, .38, .25, .61),
    "kitchen": (.33, .20, .52, .22),
    "food": (.20, .40, .23, .61),
    "furniture": (.27, .25, .29, .52),
    "stationery": (.29, .34, .30, .61),
    "tools": (.30, .58, .54, .53),
    "sports": (.25, .45, .37, .28),
    "toys": (.32, .34, .47, .42),
    "decor": (.32, .43, .43, .30),
    "beauty": (.37, .32, .37, .57),
}


def detail_path(piece, group):
    mask = np.asarray(piece.getchannel("A").resize((160, 160))) > 140
    y, x = np.nonzero(mask)
    if not len(x):
        return ()
    u, v, end_u, end_v = ROUTES.get(group, (.29, .50, .47, .48))
    def nearest(a, b):
        idx = ((x-159*a)**2+(y-159*b)**2).argmin()
        return np.array((x[idx], y[idx]))
    start, stop = nearest(u, v), nearest(end_u, end_v)
    path = np.linspace(start, stop, 81).round().astype(int)
    valid = mask[path[:, 1], path[:, 0]]
    end = path[np.logical_and.accumulate(valid).sum()-1]
    return tuple(tuple((point+.5)/160) for point in (start, end))


def insert(piece, group, size=SIZE):
    scale = size[0]/720
    canvas = ImageOps.fit(studio(False).crop((0,884,627,1254)),size).filter(ImageFilter.GaussianBlur(24*scale))
    canvas = Image.blend(canvas,Image.new("RGB",size,"#fff9f1"),.57)
    bounds = (590,694)
    w,h = ImageOps.contain(piece,bounds,Image.Resampling.LANCZOS).size
    base = 479+h//2
    layer = grounded(piece,360,base,bounds,size)
    canvas.paste(layer,mask=layer.getchannel("A"))
    route = detail_path(piece,group)
    if not route:
        return Shot(canvas)
    path = tuple((360-w//2+u*w,base-h+v*h) for u,v in route)
    return Shot(canvas,interaction="point",contact=path[0],trace=path)


DETAIL_WIDTH = {"cardigan":.57,"headphones":.69}


def studio_backdrop(photo, alpha, size, x, y):
    """Keep an RGBA product's original foreground on a soft neutral field."""
    from PIL import ImageChops
    # Do not replicate dark border pixels of a tightly cropped item into
    # vertical stripes. Render the light falloff at low spatial frequency.
    v,u=np.mgrid[0:128,0:72]
    radius=((u-26)/62.)**2+((v-42)/100.)**2
    weight=Image.fromarray(np.uint8(255*np.exp(-radius))).resize(size,Image.Resampling.BICUBIC)
    canvas=Image.composite(Image.new("RGB",size,(255,253,248)),
                           Image.new("RGB",size,(196,181,167)),weight)
    scale=size[0]/720
    alpha=alpha.resize(photo.size,Image.Resampling.LANCZOS)
    shadow=Image.new("L",size)
    shadow.paste(alpha,(x+round(10*scale),y+round(20*scale)))
    canvas.paste((54,39,31),(0,0,*size),shadow.filter(ImageFilter.GaussianBlur(25*scale)).point(lambda a:a*.24))
    # read_image already composited once over white. Substitute just that
    # background contribution to avoid a second alpha blend at thin edges.
    bg=canvas.crop((x,y,x+photo.width,y+photo.height))
    white=ImageChops.multiply(ImageOps.invert(bg),ImageOps.invert(alpha).convert("RGB"))
    canvas.paste(ImageChops.subtract(photo,white),(x,y))
    return canvas


def original(image, close=False, size=SIZE, detail=None):
    scale = size[0]/720
    # Compose from the actual uploaded pixels at the requested render size.
    bounds = (600,720) if close else (588,700)
    if detail:
        # Macro insert from the supplied photograph, never a generated angle.
        w,h = image.size
        ratio = DETAIL_WIDTH[detail]
        margin = round((1-ratio)*w/2)
        image = image.crop((margin,0,w-margin,h))
        photo = image.resize((size[0],round(size[0]*h/image.width)),Image.Resampling.LANCZOS)
    else:
        photo = ImageOps.contain(image,tuple(round(v*scale) for v in bounds),Image.Resampling.LANCZOS)
    x = (size[0]-photo.width)//2
    y = min(round(555*scale),round(854*scale)-photo.height//2)-photo.height//2
    if detail:
        y = round(size[1]*.5-(.5+85/588)*photo.height)
        if y<0:
            photo = photo.crop((0,-y,photo.width,min(photo.height,size[1]-y)))
            y = 0
    alpha=image.info.get("product_alpha")
    if not detail and alpha is not None and alpha.size==image.size and alpha.getextrema()[0]<128:
        canvas=studio_backdrop(photo,alpha,size,x,y)
    else:
        # Full photographs keep their background and original pixels.
        pad = ((y,size[1]-y-photo.height),(x,size[0]-x-photo.width),(0,0))
        edges = Image.fromarray(np.pad(np.asarray(photo.convert("RGB")),pad,mode="edge"))
        canvas = edges.filter(ImageFilter.GaussianBlur(32*scale))
        canvas.paste(photo,(x,y))
    if close:
        u = {"cardigan":.50,"headphones":.24}.get(detail,.33)
        if detail:
            path = ((u*720,385.),(u*720,635.))
        else:
            path = tuple(((x+u*photo.width)/scale,(y+v*photo.height)/scale) for v in (.37,.62))
        return Shot(canvas,interaction="point",contact=path[0],trace=path)
    return Shot(canvas)
