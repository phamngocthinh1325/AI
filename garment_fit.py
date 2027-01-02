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


def _emblem(rgb, a, b):
    """Detect a localized, contrasting print; never redraw or classify it."""
    h = len(rgb)
    width = b-a
    border = round(.09*width)
    body = rgb[round(.19*h):round(.945*h), a+border:b-border]
    rail = max(2,round(.08*width))
    shade = np.median(np.concatenate((body[:,:rail], body[:,-rail:]), axis=1),axis=1)
    patch = abs(body.astype("f4")-shade[:,None]).max(axis=2)>43
    rows = np.where(patch.sum(axis=1)>=max(2,round(.018*width)))[0]
    if (len(rows)<.03*h or np.ptp(rows)>.52*h or patch.mean()>.46
            or not .12*width<np.count_nonzero(patch.any(axis=0))<.80*width):
        return None
    return rows[0]+round(.19*h), rows[-1]+round(.19*h)


def _collar(rgb, a, b):
    """Conservative frontal check for both collar leaves and a central placket."""
    h = len(rgb)
    span = b-a
    center = (a+b)//2
    def patch(y0,y1,x0,x1):
        return rgb[round(y0*h):round(y1*h),center+round(x0*span):center+round(x1*span)]
    ref = np.median(patch(.22,.42,-.37,-.15),axis=(0,1))
    for x in (-.26,.07):
        flap = patch(.065,.21,x,x+.19)
        if (np.abs(flap-ref).max(axis=2)>32).mean()<.075:
            return False
    band = patch(.185,.40,-.065,.065)
    return (np.abs(band-ref).max(axis=2)>30).any(axis=1).mean()>.37


def _project(rgb, u, v):
    ix = np.clip(u.astype("i4"),0,rgb.shape[1]-2)
    iy = np.clip(v.astype("i4"),0,rgb.shape[0]-2)
    p = np.clip(u-ix,0.,1.)[...,None]
    q = np.clip(v-iy,0.,1.)[...,None]
    upper = (1.-p)*rgb[iy,ix]+p*rgb[iy,ix+1]
    lower = (1.-p)*rgb[iy+1,ix]+p*rgb[iy+1,ix+1]
    return upper+q*(lower-upper)


def _sleeve(rgb, solid, x, y, a, b, side, texture):
    """Map the actual outer shoulder and cuff into each short sleeve."""
    # Measured shoulder-to-armpit seam, outside contour, cuff inside and tip.
    if side<0:
        seam = np.interp(y,[737,805,900,978,1051],[191,209,223,225,223])
        outside = np.interp(y,[737,750,780,815,871,960,1010],[190,162,124,109,97,93,86])
        top, bottom, corner = 737,1051,1010
        inner = a-2
    else:
        seam = np.interp(y,[764,825,958,1000,1068],[785,774,760,753,754])
        outside = np.interp(y,[764,774,792,826,872,966,1028],[786,807,834,859,872,875,883])
        top, bottom, corner = 764,1068,1028
        inner = b+2
    d = side*(x-seam)
    ix = np.flatnonzero((d>-2.) & (y<bottom+6))
    if not ix.size:
        return
    r = (d[ix]/max(1.,side*(outside-seam))).clip(0.,1.)
    t = ((y-top)/(bottom-top+(corner-bottom)*r)).clip(0.,1.)
    # A sleeve runs diagonally in a catalogue photo. Ease from the shoulder
    # towards the full visible spread at the cuff, using the source alpha.
    edge = (rgb.shape[1]-3) if side>0 else 2
    u = inner+(edge-inner)*r*(.24+.76*t)
    cols = u.astype(int)
    start,stop = solid
    lo = np.maximum(start[cols],start[cols+1])+1
    hi = np.minimum(stop[cols],stop[cols+1])-1
    v = lo+np.maximum(0,hi-lo)*t
    mix = ((d[ix]+2.)*.25).clip(0.,1.)[:,None]
    texture[ix] += mix*(_project(rgb,u,v)-texture[ix])


def fit_collared(base, piece):
    """Only short sleeves, front closed, contrasting collar and placket."""
    return _fit(base,piece,True)


def fit(base, piece):
    """Fit a frontal short-sleeved crew neck on the calibrated portrait."""
    return _fit(base,piece,False)


def _fit(base, piece, collared):
    if base.size != (941, 1672) or base.mode != "RGB":
        return None
    outline = _outline(piece)
    if outline is None:
        return None
    left,right,a,b = outline
    (x0,y0,x1,y1),matte = _panel()
    rgba = np.asarray(piece)
    h,w = rgba.shape[:2]
    rgb = rgba[:,:,:3]
    if collared and not _collar(rgb,a,b):
        return None
    alpha = rgba[:,:,3]>190
    # Reject damaged/absent outer sleeve columns instead of reading a matte.
    start = alpha.argmax(axis=0)
    stop = h-1-alpha[::-1].argmax(axis=0)
    active = np.flatnonzero(alpha.any(axis=0))
    if not len(active) or active[0]>2 or active[-1]<w-3:
        return None
    start = np.interp(np.arange(w),active,start[active])
    stop = np.interp(np.arange(w),active,stop[active])
    torso = (a+b)*.5
    xs = np.arange(x0,x1,dtype="f4")
    texture = np.empty((y1-y0,x1-x0,3),dtype="f4")
    ys,centers,widths = SEAMS.T
    # Scale a localized chest graphic by torso width. The top and waist
    # absorb the remaining difference in garment length outside that area.
    emblem = None if collared else _emblem(rgb,a,b)
    scale = 516./(b-a+1)
    if emblem:
        mid = sum(emblem)*.5
        cy = 706.+731.*mid/(h-1)
        r = .5*(emblem[1]-emblem[0])+2.
        scale = min(scale,(cy-792.)/r,(1386.-cy)/r)
        if scale<=0 or mid-r<=.19*h or mid+r>=.97*h:
            emblem=None
    if emblem:
        knots = [786.,cy-r*scale,cy+r*scale,1437.]
        rows = [.19*h,mid-r,mid+r,.989*h]
        fixed = np.interp(cy,ys,centers)
    else:
        scale = (1437-706)/(h-1)
        knots = [706.,1437.]
        rows = [0.,h-1.]
    for i,y in enumerate(range(y0,y1)):
        v = np.clip(np.interp(y,knots,rows),.19*h,.989*h)
        row = int(v)
        lo = max(a,left[row],left[row+1])+2
        hi = min(b,right[row],right[row+1])-2
        radius = np.interp(y,ys,widths)
        center = np.interp(y,ys,centers)
        if emblem:
            weight = np.clip(1.-max(0.,abs(y-cy)-r*scale)/95.,0.,1.)
            center += weight*(fixed-center)
        limit = min(radius*.84,(b-a)*scale*.41)
        if lo>torso-limit/scale or hi<torso+limit/scale:
            return None
        # The edges track Linh's waist; the print keeps a uniform scale.
        u = np.interp(xs-center,[-radius,-limit,limit,radius],
                      [lo,torso-limit/scale,torso+limit/scale,hi])
        if y<866:
            # Sample real shoulder fabric instead of extending one row of
            # pixels to the neck. Keep the unseen rear label outside the fit.
            d = abs(xs-center)
            opening = np.interp(d,[0,72,122,155,300],[762,755,720,736,742])
            t = np.clip((y-opening)/(866.-opening),0.,1.)
            edge = start[u.astype(int)]+2
            if collared:
                first = np.interp(d,[0,50,120,175],[.14,.10,.035,.07])*h
            else:
                first = np.interp(d,[0,98,155,250],[.19,.19,.10,.07])*h
            first = np.maximum(first,edge)
            v = first+(np.interp(866.,knots,rows)-first)*t
        texture[i] = _project(rgb,u,v)
        if y<1075:
            for side in (-1,1):
                _sleeve(rgb,(start,stop),xs,y,a,b,side,texture[i])

    # Use only lighting, folds and seam shadows from the old garment. Its
    # rib pattern must not be transferred to a smooth new print.
    crop=base.crop((x0,y0,x1,y1))
    gray=crop.convert("L")
    soft=np.asarray(gray.filter(ImageFilter.GaussianBlur(3.1)),"f4")
    broad=np.asarray(gray.filter(ImageFilter.GaussianBlur(15)),"f4")
    gain=np.clip((soft/197.)**.86+(soft-broad)*.0022,.60,1.22)
    if emblem:
        y=np.arange(y0,y1)[:,None]
        inside=np.clip(1.-np.maximum(0.,abs(y-cy)-r*scale)/42.,0.,1.)
        center=np.clip(1.-np.maximum(0.,abs(xs-fixed)-174.)/42.,0.,1.)
        gain += (1.-gain)*inside*center*.48
    if collared:
        neck = (np.arange(y0,y1)[:,None]<816)&(abs(xs-496.)<151.)
        gain = np.where(neck, np.clip(broad/197.,.84,1.09), gain)
    texture *= gain[...,None]
    texture += .12*np.maximum(0,soft-210)[...,None]
    # Retain only fine foreground strands crossing the upper shoulders.
    y = np.arange(y0,y1)[:,None]
    strands = (((xs>298)&(xs<373)&(y<887))|((xs>583)&(xs<685)&(y<798)))
    opacity = np.clip((soft-np.asarray(gray,"f4")-8.)/53.,0.,.9)*strands
    texture += opacity[...,None]*(np.asarray(crop,"f4")-texture)
    out=base.copy()
    out.paste(Image.fromarray(texture.clip(0,255).astype("uint8")),(x0,y0),matte)
    return out
