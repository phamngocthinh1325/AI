"""Guarded front-view fits on Linh's two calibrated portraits.

Each result is a single RGB actor plate. No floating product layer or
extrapolation of missing legs, a second shoe, straps or unseen surfaces.
"""
from hashlib import sha256
import re
import unicodedata

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from motion import wearer
from prepare_models import ROOT


PLATES = {
    "body": ("assets/body.png", "0dc9e56f46beecdffc16b9e85e1acb55027f8fb90089c506f848dbb65c68c146"),
    "front": ("static/linh.png", "94dca19b612b54f2bfebd50de946cbacdebcd1abcf675123043605f527bc32c6"),
}
HINTS = {
    "pants": "Cần ảnh quần dài ống đứng chính diện, thấy rõ cạp và hai ống tách nhau tới gấu.",
    "skirt": "Chỉ dùng chân váy dài tới mắt cá, chính diện, cạp rõ, gấu liền và xòe nhẹ.",
    "shoes": "Cần hai giày thể thao cổ thấp nhìn chính diện, dựng thẳng cạnh nhau, có khoảng cách giữa hai chiếc.",
    "necklace": "Cần ảnh dây chuyền dạng chữ U mở cân đối, nhìn rõ hai đầu dây trên nền trơn.",
    "watch": "Cần ảnh đồng hồ đeo tay chính diện, dây mở thẳng dọc, mặt đồng hồ nằm giữa và rộng hơn dây.",
    "hat": "Cần mũ chính diện có chóp tròn và vành cân đối, chụp trọn viền trên nền trơn.",
    "unsupported": "Chưa có khuôn mặc hoặc đeo phù hợp cho loại này. Chọn sản phẩm được hỗ trợ hoặc đổi chế độ trình bày.",
}


def hint(family):
    return HINTS.get(family, HINTS["unsupported"])


def kind(group, title):
    """Disambiguate the existing visual catalog by product title."""
    name = unicodedata.normalize("NFC", title or "").casefold()
    def has(pattern):
        return re.search(r"\b(?:" + pattern + r")\b", name) is not None
    if group == "bottom":
        if has("chân váy|váy|skirt"):
            return "skirt" if has("dài|long|maxi") and not has("ngắn|mini|midi") else "unsupported"
        if has("ngắn|shorts?|lửng|ống rộng|ống loe|legging[s]?|quần ôm|quần đùi"):
            return "unsupported"
        return "pants" if has("quần|jeans|trousers|pants") else "unsupported"
    if group == "outfit":
        return "unsupported"
    if group == "shoes":
        return "shoes" if has("giày thể thao|sneakers?|giày") and not has(
            "bốt|boots?|cao gót|dép|giày tây|cao cổ|cổ cao|heels?|sandals?|slippers?|xăng đan") else "unsupported"
    if group in ("tech", "accessory") and has("đồng hồ|smartwatch|wristwatch|watch"):
        if has("để bàn|treo tường|báo thức|wall clock|dây đồng hồ|watch band|sạc|ốp"):
            return "unsupported" if group == "accessory" else ""
        return "watch"
    if group == "accessory":
        if has("kính|glasses|sunglasses"):
            return ""
        if has("vòng cổ|dây chuyền|necklace"):
            return "necklace"
        if has("mũ|nón|cap|hat") and not has("bảo hiểm|len|helmet|beanie"):
            return "hat"
        return "unsupported"
    return ""


def _tight(image):
    bbox = image.getchannel("A").point(lambda a: 255 if a > 175 else 0).getbbox()
    return image.crop(bbox) if bbox else None


def _span(alpha):
    """First and last foreground columns for every row."""
    return alpha.argmax(1), alpha.shape[1]-1-alpha[:, ::-1].argmax(1)


def _sample(image, u, row_index, left, right):
    """Bilinear in panel coordinates. Never interpolate across the cutout boundary."""
    source = np.asarray(image)
    u = np.clip(u,0.,1.)

    def scan(index):
        col = left[index] + u*(right[index]-left[index])
        x0 = col.astype(int)
        x1 = np.minimum(x0+1, right[index])
        delta = (col-x0)[...,None]
        return source[index,x0]*(1.-delta) + source[index,x1]*delta

    y0 = row_index.astype(int)
    y1 = np.minimum(y0+1,len(left)-1)
    delta = (row_index-y0)[...,None]
    return scan(y0)*(1.-delta) + scan(y1)*delta


def _panel(base, image, edges, rows, waist=False, skirt=False):
    """Map one continuous source panel, using both inside and outside seams."""
    y, left, right = np.array(edges).T
    x0, x1 = int(left.min())-1, int(right.max())+2
    top, bottom = int(y[0]), int(y[-1])
    yy, xx = np.mgrid[top:bottom+1, x0:x1]
    u = (xx-np.interp(yy,y,left)) / np.interp(yy,y,right-left)
    v = yy.astype(float)
    if waist:
        # A tucked top covers the curved waistband. Preserve the real hands.
        center = np.maximum(0.,1.-((xx-468.)/91.)**2)
        v -= 10.*center*np.maximum(0.,1.-(v-top)/140.)
    sy, a, b = rows
    sampled = _sample(image,u,np.interp(v,sy,np.arange(len(sy))),a,b)
    coverage = np.minimum.reduce((u*(right.max()-left.min()),(1.-u)*(right.max()-left.min()),
                                  v-top+.6,bottom-v+.6))
    active = coverage > 0.
    if np.any(sampled[active,3] < 160):
        return False
    region = (x0,top,x1,bottom+1)
    # Keep broad shadow gradients. Fine buttons and seams from the original
    # material must not appear on the new product.
    gray = base.crop(region).convert("L")
    broad = np.asarray(gray.filter(ImageFilter.GaussianBlur(6)),float)
    slow = np.asarray(gray.filter(ImageFilter.GaussianBlur(21)),float)
    relief = np.clip((broad-slow)/330.,-.085,.075)
    if skirt:
        # The area under a flared skirt includes background, not seams.
        # Keep the original lighting just where the waist actually sits.
        relief *= np.clip((775.-yy)/115.,0.,1.)
    light = 1. + relief - .085*(2.*u-1.)**2
    cloth = Image.fromarray(np.clip(sampled[:,:,:3]*light[:,:,None],0,255).round().astype("uint8"))
    mask = Image.fromarray(np.uint8(np.clip(coverage*1.4,0.,1.)*255))
    base.paste(cloth,region,mask)
    return True


# Waist, hip, crotch, knees and cuffs, in pixels on assets/body.png.
_LEGS = [
    (605,374,468,468,562),(640,362,468,468,574),(679,346,468,468,590),
    (728,330,468,468,606),(774,322,468,468,614),(805,320,468,468,615),
    (812,320,464,472,615),(847,322,464,472,611),(920,336,460,477,596),
    (1015,359,458,477,574),(1050,363,457,477,569),(1100,364,454,478,568),
    (1142,360,448,483,570),(1175,354,449,483,576),(1231,354,450,482,578),
    (1305,361,446,485,569),(1360,367,442,490,562),(1428,375,443,488,555),
    (1468,381,442,487,550),(1487,381,445,487,550),
]


def _bottom(base, piece, family):
    w,h = piece.size
    solid = np.asarray(piece)[:,:,3]>175
    if not 1.56<h/w<3.6 or not solid.any(1).all():
        return False
    a,b = _span(solid)
    gaps = b-a+1-solid.sum(1)
    if family == "skirt":
        if (gaps.max()>0 or not 1.62<h/w<2.58 or not .43<np.median(b[:h//10]-a[:h//10])/w<.78
                or np.median(b[-h//8:]-a[-h//8:])<.89*w
                or np.max(abs(a+b-w+1))>.15*w):
            return False
        edges = [(605,374,562),(651,354,582),(712,334,602),(790,318,618),
                 (926,316,620),(1100,285,651),(1492,234,702)]
        return _panel(base,piece,edges,(np.linspace(605,1492,h),a,b),waist=True,skirt=True)
    # Split at the first stable opening of the inseam.
    opening = np.flatnonzero(gaps>=max(2,.013*w))
    if not len(opening) or not .13<opening[0]/h<.38:
        return False
    split = int(opening[0])
    l,r = solid[:,:w//2],solid[:,w//2:]
    if not l.any(1).all() or not r.any(1).all():
        return False
    a1,b1 = _span(l)
    a2,b2 = _span(r)
    a2+=w//2
    b2+=w//2
    if ((b1-a1+1!=l.sum(1)).any() or (b2-a2+1!=r.sum(1)).any()
            or np.min(a2[split:]-b1[split:])<2 or np.median(a2[h//2:]-b1[h//2:])<.055*w
            or np.min(np.minimum(b1-a1,b2-a2)[h//2:])<.145*w
            or abs(b1-a1-b2+a2)[split:].max()>.18*w
            or abs(a+b-w+1).max()>.2*w):
        return False
    rows = np.interp(np.arange(h),[0,split,h-1],[605,805,1487])
    y,la,lb,ra,rb = np.array(_LEGS).T
    for first,last,start,stop in ((la,lb+1,a1,b1),(ra-1,rb,a2,b2)):
        if not _panel(base,piece,list(zip(y,first,last)),(rows,start,stop),True):
            return False
    return True

def _shoes(base, piece):
    # Each half has to be a complete, independently supplied shoe.
    w, h = piece.size
    mask = np.asarray(piece)[:, :, 3] > 175
    space = np.flatnonzero(~mask.any(0))
    if (not .01*w < len(space) < .24*w or np.ptp(space) != len(space)-1
            or abs(space.mean()-w*.5) > .06*w):
        return False
    cut = int(space.mean())
    edges = [(1499,402,433),(1502,397,438),(1510,391,443),(1527,383,448),
             (1550,381,450),(1578,373,453),(1598,371,454),(1611,371,454),
             (1618,377,449),(1621,394,434)]
    for i, (x, end) in enumerate(((0,cut), (cut,w))):
        shoe = _tight(piece.crop((x,0,end,h)))
        if not shoe or not 1.1 < shoe.height/shoe.width < 1.92 or shoe.height < .92*h:
            return False
        alpha = np.asarray(shoe)[:, :, 3] > 175
        a,b = _span(alpha)
        width = (b-a+1)/shoe.width
        high, low = np.split(width[:2*(shoe.height//2)],2)
        if (not alpha.any(1).all() or np.any(alpha.sum(1) != b-a+1)
                or not .40 < np.median(high) < .91 or np.median(low) < .80
                or np.max(abs(a+b+1-shoe.width)) > .42*shoe.width):
            return False
        # Linh's feet turn out by different amounts.
        target = [(1499,501,531),(1502,496,535),(1510,490,539),(1514,488,542),
                  (1527,483,549),(1550,483,555),(1578,483,564),(1598,481,566),
                  (1611,481,566),(1618,486,561),(1621,500,545)] if i else edges
        if not _panel(base,shoe,target,(np.linspace(1499,1621,shoe.height),a,b)):
            return False
    return True


def _contact(base, piece, xy, radius=2., shade=.24):
    x,y = xy
    alpha = piece.getchannel("A")
    shadow = ImageOps.expand(alpha,10).filter(ImageFilter.GaussianBlur(radius))
    base.paste((18,12,8), (x-10,y-8,x+piece.width+10,y+piece.height+12),
               shadow.point(lambda a: a*shade))
    base.paste(piece, xy, alpha)


def _watch(base, piece):
    # Only the case and the part of the band visible across the wrist.
    # The buckle and loose strap would wrap around behind the forearm.
    w,h = piece.size
    if not 2.2 < h/w < 6.5:
        return False
    mask = np.asarray(piece)[:,:,3] > 175
    a,b = _span(mask)
    width = b-a+1
    center = np.flatnonzero(width > .78*w)
    if (not len(center) or not .41*h < center.mean() < .59*h
            or not .40*w < np.ptp(center) < 1.4*w
            or not mask.any(1).all() or abs(a+b+1-w)[h//6:-(h//6)].max()>.24*w):
        return False
    mid = int(center.mean())
    margin = round(.75*w)
    visible = slice(mid-margin,mid+margin)
    band = width[visible]
    if (not .20*w < np.median(band[:w//8]) < .74*w
            or not .20*w < np.median(band[-(w//8):]) < .74*w
            or np.min(mask[visible].sum(1)/band)<.74):
        return False
    arc = piece.crop((0,mid-margin,w,mid+margin)).resize((24,32),Image.Resampling.LANCZOS)
    arc = arc.rotate(80,Image.Resampling.BICUBIC,expand=True)
    _contact(base,arc,(292-arc.width//2,753-arc.height//2),1.3,.35)
    return True


def _hat(base, piece):
    w,h = piece.size
    if not .48 < h/w < .73:
        return False
    mask = np.asarray(piece)[:,:,3]>175
    a,b = _span(mask)
    widths = (b-a+1)/w
    if (not mask.any(1).all() or np.max(abs(a+b+1-w))>.18*w
            or not .51<np.median(widths[h//3:h//2])<.92
            or np.max(widths[2*h//3:])<.98 or np.median(widths[:h//8])>.65):
        return False
    # Keep the existing hairline below the brim but hide the entire high bun
    # and the original flower. Reject brims that would cover the eyebrows.
    width = round(342*w/h)
    hat = piece.resize((width,342),Image.Resampling.LANCZOS)
    hat = hat.rotate(2.8,Image.Resampling.BICUBIC,expand=True)
    at = (482-hat.width//2,174-hat.height//2)
    mat = Image.new("L",base.size)
    mat.paste(hat.getchannel("A"),at)
    if any(mat.crop(box).getextrema()[0]<200 for box in (
            (430,32,525,75),(411,72,552,108),(383,107,597,159),
            (368,154,658,206),(315,202,630,243))):
        return False
    _contact(base,hat,at,5,.36)
    return True


def _necklace(base, piece):
    # An open, symmetric U-shaped necklace. Closed loops need a separate
    # occlusion solution for the portion of the chain behind the neck.
    w,h = piece.size
    if not .54 < h/w < 1.23:
        return False
    mask = np.asarray(piece)[:,:,3]>175
    if not mask.any(1).all() or not .018<mask.mean()<.29:
        return False
    a,b = _span(mask)
    if (np.max(abs(a+b+1-w))>.15*w or np.median(b[:h//8]-a[:h//8])<.84*w
            or np.min(b[:h//2]-a[:h//2])<.45*w
            or np.any(mask[:h//2, w//3:2*w//3]) or np.median(b[-h//8:]-a[-h//8:])>.38*w
            or not mask[:,w//2].any()):
        return False
    chain = piece.resize((183,round(183*h/w)),Image.Resampling.LANCZOS)
    _contact(base,chain,(405,636),1.5,.32)
    return True


def fit(piece, family):
    """Return the fitted master Shot, or None on unverified geometry."""
    if family not in HINTS or family == "unsupported" or piece is None or piece.mode != "RGBA":
        return None
    piece = _tight(piece)
    if not piece or min(piece.size)<64:
        return None
    full = family in ("pants","skirt","watch","shoes")
    path, digest = PLATES["body" if full else "front"]
    with Image.open(ROOT / path) as original:
        base = original.convert("RGB")
    if base.size != (941,1672) or sha256(base.tobytes()).hexdigest() != digest:
        return None
    if family in ("pants","skirt"):
        ok = _bottom(base,piece,family)
    else:
        ok = {"shoes":_shoes,"watch":_watch,"hat":_hat,"necklace":_necklace}[family](base,piece)
    if not ok:
        return None
    return wearer(base,"bottom","") if full else wearer(base,"top","")