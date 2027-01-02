"""Plan angles around the spoken words. Keep all images on the same voice clock."""
from dataclasses import replace
from functools import lru_cache
import math
import gesture_timing
import re

import numpy as np
from PIL import Image,ImageFilter

from motion import Shot,wearer,ease
from presentation import original,insert,isolate,placement,with_host
from prepare_models import ROOT
import presenter


def project_cans(piece):
    # Accept an open headband with two visible sides. A solid box, earbuds
    # or an unsegmented background must never be forced onto the face.
    if not .49 < piece.width/piece.height < 1.38:
        return None
    data=np.asarray(piece.resize((360,460),Image.Resampling.LANCZOS))
    alpha=data[:,:,3]>120
    sides=[]
    for row in range(103,197):
        xs=np.flatnonzero(alpha[row])
        if len(xs)<18: continue
        k=np.argmax(np.diff(xs))
        a,b=xs[k],xs[k+1]
        if b-a>58 and a-xs[0]>6 and xs[-1]-b>6:
            sides.append((xs[0],a,b,xs[-1]))
    if len(sides)<51 or alpha[240:394].mean()<.30 or alpha[:90].mean()<.1:
        return None
    # Sample the band between its measured inner and outer contours along
    # rays from the middle of its opening. Reproject onto a curved headband.
    left,u,v,right=np.median(sides,axis=0)
    middle=(u+v)/2
    radius=np.linspace(2,344,320)
    angles=np.linspace(-math.pi+.04,-.04,360)
    x=np.clip(middle+np.cos(angles[:,None])*radius,0,359).astype(int)
    y=np.clip(193+np.sin(angles[:,None])*radius,0,459).astype(int)
    ok=alpha[y,x]
    a=np.argmax(ok,1)
    b=ok.shape[1]-1-np.argmax(ok[:,::-1],1)
    # Stop at the first outer edge, even when a ray later enters the cup.
    edges=(~ok)&(np.arange(len(radius))>a[:,None])
    b=np.where(edges.any(1),edges.argmax(1)-1,b)
    good=(b-a>5)&(b-a<138)
    if good.sum()<210:return None
    def interpolate(z):
        return np.interp(np.arange(len(z)),np.flatnonzero(good),z[good])
    a,b=interpolate(a),interpolate(b)
    plate=Image.open(ROOT/"assets/hand.png").convert("RGB").resize((941,1672),Image.Resampling.LANCZOS)
    yy,xx=np.mgrid[:615,:631]
    dx,dy=(xx-326)/166.,(yy-413+.044*(xx-326))/234.
    angle=np.arctan2(dy,dx)
    rr=np.sqrt(dx*dx+dy*dy)
    row=np.clip(np.rint((angle+np.pi)*359/np.pi),0,359).astype(int)
    width=.060+.042*abs(dx)
    f=np.clip(.5+(rr-1)/(2*width),.04,.96)
    col=np.rint(a[row]+f*(b[row]-a[row])).astype(int)
    band=data[y[row,col],x[row,col]].copy()
    # Smooth quantized contour steps in the narrow band, leaving the
    # original pads and the printed graphics at full texture resolution.
    band=np.array(Image.fromarray(band).filter(ImageFilter.GaussianBlur(1.15)))
    band[:,:,3]=np.where((abs(rr-1)<width)&(dy<.003),255,0)
    layer=Image.fromarray(band)
    # The same uploaded cup pixels supply both visible outer surfaces.
    # Narrow the far cup in perspective. Keep lettering on the near cup
    # only and use a small strip of the original cushion for the far side.
    tilted=left>27
    for near in (False,True):
        cx,cy,rw,rh=(493,467,58,100) if near else (163,488,44,96)
        px=(xx-cx)/rw
        py=(yy-cy)/rh
        px=px+(.085 if near else -.09)*py
        if near:
            sx=(240+px*117 if tilted else 249+px*109)
            sy=(343+py*119 if tilted else 345+py*114)
        else:
            sx=(165-px*42 if tilted else 184-px*39)
            sy=(344+py*98 if tilted else 345+py*88)
        patch=data[np.clip(sy,0,459).astype(int),np.clip(sx,0,359).astype(int)].copy()
        r=np.sqrt(px*px+py*py)
        mask=np.clip((1.-r)*30.,0.,1.)
        if np.mean(patch[r<.79,3]>90)<.84:return None
        if not near:
            patch[:,:,:3]=(patch[:,:,:3]*np.clip(.98-.13*px,.70,1.03)[:,:,None]).clip(0,255)
        patch[:,:,3]=(patch[:,:,3]*mask).astype("uint8")
        layer.alpha_composite(Image.fromarray(patch))
    mask=layer.getchannel("A")
    plate.paste((37,25,26),(4,8,635,623),mask.filter(ImageFilter.GaussianBlur(8)).point(lambda q:q*.36))
    plate.paste(layer,(0,0),mask.filter(ImageFilter.GaussianBlur(.75)))
    return replace(wearer(plate,"palm",""),gesture=13)



def side_view(piece):
    """Side insert. Preserve the occluding fingertip and sample the near cup."""
    from PIL import ImageDraw
    with Image.open(ROOT/"assets/headphones.png") as sheet:
        still=sheet.crop((0,768,512,1536)).convert("RGB").resize((1000,1500),Image.Resampling.LANCZOS)
    # Contours are calibrated in a 500 x 750 projection. The crop omits
    # the mouth so narration can continue over a listening insert.
    def coverage(points):
        mask=Image.new("L",still.size)
        ImageDraw.Draw(mask).polygon([(2*x,2*y) for x,y in points],fill=255)
        return np.asarray(mask.filter(ImageFilter.GaussianBlur(1.55)),dtype="f4")/255
    arc=coverage([(197,16),(225,4),(265,0),(291,2),(314,11),(338,31),(360,60),
        (377,93),(394,134),(406,173),(408,192),(401,204),(400,236),
        (408,249),(365,264),(355,219),(349,193),(339,168),(320,113),
        (303,82),(287,56),(263,31),(244,21),(222,17)])
    cup=coverage([(262,329),(270,301),(280,278),(293,258),(309,241),(329,230),
        (347,224),(367,222),(396,238),(420,252),(435,269),(445,294),(449,327),
        (445,356),(436,382),(422,409),(402,427),(382,440),(360,447),(326,444),
        (300,438),(280,426),(268,403),(261,378),(259,351)])
    finger=coverage([(309,466),(330,417),(348,385),(356,375),(365,369),
        (373,370),(379,376),(377,392),(369,412),(354,449),(340,480)])
    original=np.asarray(still,dtype="f4")
    data=np.asarray(piece.resize((360,460),Image.Resampling.LANCZOS))
    y,x=np.mgrid[0:750:.5,0:500:.5].astype("f4")
    # Retain illumination on the band, using only its measured material.
    samples=data[4:47]
    valid=samples[samples[:,:,3]>222,:3]
    if len(valid)<45:return None
    rgb=np.median(valid,axis=0)
    light=np.clip(original.mean(2)/222,.49,1.09)
    pixels=original+(rgb*light[:,:,None]-original)*arc[:,:,None]
    slant=np.argmax(data[133,:,3]>120)>27
    dx=(x-355+.115*(y-337))/94.
    dy=(y-336)/113.
    sx=240+dx*114 if slant else 253+dx*104
    sy=343+dy*115 if slant else 349+dy*108
    patch=data[np.clip(sy,0,459).astype(int),np.clip(sx,0,359).astype(int)]
    if (patch[cup>.99,3]>130).mean()<.86:return None
    opacity=patch[:,:,3:4].astype("f4")/255
    background=rgb*light[:,:,None]
    ink=opacity*patch[:,:,:3]+(1.-opacity)*background
    shade=np.asarray(Image.fromarray((finger*255).astype("uint8")).filter(ImageFilter.GaussianBlur(12)),dtype='f4')/255
    pixels+=(ink*(1.-shade[:,:,None]*.33)-pixels)*cup[:,:,None]
    pixels+=(original-pixels)*finger[:,:,None]
    photo=Image.fromarray(np.clip(pixels,0,255).astype("uint8"))
    return Shot(photo.crop((312,52,996,1268)),gesture=15)


def close(actor,kind):
    # Camera centres are calibrated in the original palm portrait.
    left,top,width={"listen":(26,8,646),"adjust":(35,30,566),
                    "portrait":(74,144,532)}[kind]
    # Specify the lens window without cropping the source mesh. This keeps
    # the hair and earcups mobile even where they leave the camera view.
    zoom=941./width
    offset=((941.-2*left-width)/width,(top*2.+width*16./9.-1672)/(width*16./9.))
    target=actor.landmarks((161,496,1,0))[:2]
    return replace(actor,interaction="ear" if kind=="adjust" else "",contact=target,
                   detail_view=(zoom,*offset))


def boundaries(speech):
    duration=speech.duration
    if duration<3.55: return [0.,duration]
    if 2<=len(speech.cuts) and 1.85<=min(np.diff([*speech.cuts,duration])) and max(np.diff([*speech.cuts,duration]))<4.65:
        return [*speech.cuts,duration]
    count=max(2,round(duration/3.35))
    marks=[(t,0.) for t in speech.cuts[1:]]
    marks += [(a,.10) for a,b,w in speech.captions if a>0.]
    marks += [(a,.47) for a,b,w in speech.words]
    cuts=[0.]
    for i in range(1,count):
        aim=i*duration/count
        valid=[(abs(t-aim)+cost,t) for t,cost in marks
               if abs(t-aim)<.92 and cuts[-1]+1.65<t<duration-1.55*(count-i)]
        cuts.append(min(valid,default=(0.,aim))[1])
    return [*cuts,duration]



def _wear_views(piece, group, title, options, warnings):
    """Only apply calibrated plates when the policy allows a worn view."""
    from scenes import on_body
    if options and options["interaction"] not in ("auto", "demonstrate"):
        return None
    glasses = group == "accessory" and re.search(r"\b(kính|glasses|sunglasses)\b", title, re.I)
    if not options or (group != "top" and not glasses):
        return on_body(piece, group, title, group)

    from hashlib import sha256
    # A same-size replacement portrait can move the eyes, arms or neckline.
    with Image.open(ROOT/"static/linh.png") as source:
        base = source.convert("RGB")
    calibrated = "94dca19b612b54f2bfebd50de946cbacdebcd1abcf675123043605f527bc32c6"
    if base.size != (941, 1672) or sha256(base.tobytes()).hexdigest() != calibrated:
        warnings.append("Ảnh nhân vật đã thay đổi. Bỏ cảnh mặc hoặc đeo để tránh sai vị trí.")
        return None

    if glasses:
        from eyewear_fit import fit
        hint = "Cần ảnh kính chính diện, thấy hai tròng và cầu kính."
    else:
        from garment_fit import fit
        hint = "Cần ảnh áo thun tay ngắn chính diện, thấy rõ thân áo và hai tay áo."
        if re.search(r"\b(tay dài|dài tay|áo khoác|sơ mi|hoodie|cardigan|long sleeve|jacket)\b", title, re.I):
            warnings.append(hint)
            return None
    fitted = fit(base, piece)
    if fitted is None:
        warnings.append(hint)
        return None
    return on_body(piece, group, title, group, fitted=fitted)


def arrange(images,group,title,speech,size,options=None):
    from scenes import predict,presented
    from pickup import category, shot_for
    import phone_grip
    grasp=None
    event=None
    piece=isolate(images[0],predict)
    if options:
        from pickup import grasp_family
        kind=grasp_family(group,title,piece)
        # A missing matte on the cover shot should not discard a valid
        # second view. Use the title to decide whether to look for it.
        if piece is None and len(images)>1 and grasp_family(group,title,images[0])=="phone":
            kind="phone"
    else:
        kind=category(group,title)
    layout=placement(group,title)
    floor=piece is not None and layout=="floor"
    if floor:
        desk,masked=with_host(piece,"floor",size),True
    else:
        desk,masked=presenter.from_piece(images[0],piece,size)
    # The primary photo is already used on the presenter. Show user-supplied
    # alternate views before returning to the original front view.
    photos=[original(p,size=size) for p in [*images[1:],images[0]]]
    picks={"table":desk,"photo":photos[0]}
    warnings=[]
    usable=None
    if masked:
        picks["detail"]=insert(piece,group,size)
        if group=="headphones":
            worn=project_cans(piece)
            if worn:
                for view in ("listen","adjust","portrait"):
                    if view=="adjust" and pad_track() is None:
                        warnings.append("Thiếu dữ liệu chuyển động. Bỏ cảnh chạm đệm tai.")
                        continue
                    picks[view]=close(worn,view)
                profile=side_view(piece)
                if profile:
                    picks["side"]=profile
                usable="headphones"
        elif layout=="wear":
            views=_wear_views(piece,group,title,options,warnings)
            if views:
                first,detail=views
                picks.update(listen=first,adjust=detail,portrait=first)
                usable="clothing"
        if group=="headphones" or layout=="palm":
            bounds={"phone":(180,310),"watch":(146,264),"case":(211,245),
                    "beauty":(182,286)}.get(kind,(315,436))
            palm=wearer(presented(piece,"palm","",palm_bounds=bounds),"palm","")
            picks["palm"]=replace(palm,gesture=14)
            if not usable: usable="palm"
    if not masked:
        warnings.append("Khó tách nền. Giữ ảnh gốc và bỏ động tác đeo, cầm.")
    elif floor:
        warnings.append("Linh đứng cạnh sản phẩm. Kích thước so với người chỉ mang tính minh họa.")
    elif usable=="palm":
        warnings.append("Sản phẩm được giới thiệu trên lòng bàn tay. Tỷ lệ chỉ mang tính minh họa.")
    elif usable:
        warnings.append("Cảnh đeo hoặc mặc thử là minh họa. Hãy đối chiếu hình dáng, viền và logo với ảnh gốc.")
    elif not options or options["interaction"] in ("auto","demonstrate"):
        warnings.append("Dùng cảnh bàn và cận sản phẩm vì ảnh chưa đủ thông tin để mô phỏng cách dùng.")
    picks.setdefault("detail",original(images[0],True,size))
    cuts=boundaries(speech)
    slot=-1
    chosen=piece
    wearing=False
    if options:
        import direction
        meta,chosen,grasp=direction.casting(options,piece,kind,images,speech,picks,warnings)
        # The desk portrait has the default outfit. Keep the fitted plate
        # through the return shot, interleaving only real product views.
        wearing=usable=="clothing" and "listen" in picks
        if wearing:
            picks.pop("table",None)
        # Do not make a phone the size of the host's torso in table mode.
        if masked and kind in ("phone","watch","case","beauty","bottle","compact") and not floor:
            from presentation import grounded
            extent=(195,264) if kind in ("phone","compact","bottle") else (188,208)
            picks["table"]=replace(desk,overlay=grounded(piece,288,919,extent,size))
        # A tall, narrow object cannot balance upright on an open palm.
        # Keep it supported on the desk between validated close-ups.
        if masked and "palm" in picks and piece.height > 1.28*piece.width and usable!="headphones":
            picks.pop("palm",None)
            warnings=[w for w in warnings if not w.startswith("Sản phẩm được")]
        cuts=direction.cadence(cuts,speech,options["style"])
    if (options and grasp) or (not options and kind and masked):
        try:
            take=shot_for(chosen,kind,grasp)
            if phone_grip.is_wrap(grasp):
                host=phone_grip.host_plate(desk.image)
            if options and take is not None:
                neutral={k:v for k,v in grasp.items() if k!="event"}
                meta["visibility_preview"]=direction.check_lift(take,neutral)
        except (ValueError,OSError,KeyError):
            take=None
        if take is None:
            if options:
                meta["decision"]="Điểm cầm hoặc mô hình tay chưa đạt yêu cầu. Chuyển sang cảnh bàn."
                picks.pop("palm",None)
            warnings.append("Chưa xác định được vùng kẹp an toàn hoặc thiếu mô hình tay. Bỏ cảnh nhấc vật.")
        elif speech.duration<7.6:
            warnings.append("Lời đọc ngắn. Bỏ thao tác nhấc và đặt vật để tránh chuyển động quá nhanh.")
        else:
            # Reserve enough time for contact, transfer and release without
            # shifting any cue, including when the source is a recording.
            length=min(4.78,speech.duration-3.5)
            triggers=[a for a,b,w in speech.words if w.casefold().strip('.,!?') in
                      ('cầm','xoay','nâng','quai','gần','tay','thử','mặt')]
            aim=min(triggers,key=lambda a:abs(a-speech.duration*.41),default=speech.duration*.41)
            left=np.clip(aim-length*.38,1.7,speech.duration-length-1.7)
            if options and gesture_timing.enabled() and not phone_grip.is_wrap(grasp):
                from action_plan import focus
                left=focus(speech.words or speech.captions,left,length,speech.duration,grasp["phases"])
            start=min([a for a in cuts if abs(a-left)<.48 and 1.55<a<speech.duration-length-1.5],
                      key=lambda a:abs(a-left),default=float(left))
            marks=sorted(set([*cuts,*[a for a,b,line in speech.captions]]))
            end=min([a for a in marks if abs(a-start-length)<.39 and
                     start+3.95<a<speech.duration-1.5],
                    key=lambda a:abs(a-start-length),default=start+length)
            if phone_grip.is_wrap(grasp) and grasp.get("event"):
                import phone_actions
                event=grasp["event"]
                a,b=phone_actions.window(event,speech.duration,start,end)
                trial=dict(grasp)
                phone_grip.time_grip(trial,speech.words,a,b,speech)
                try:
                    meta["visibility_preview"]=direction.check_lift(take,trial)
                except (ValueError,OSError,KeyError) as exc:
                    warnings.append(f"Bỏ thao tác điện thoại, giữ tư thế cầm. {exc}")
                    grasp.pop("event")
                    event=None
                else:
                    start,end=a,b
                    meta["phone_action"]=event
                    meta["decision"]=grasp["reason"]+" "+phone_actions.LABEL[event["action"]]
            if options and gesture_timing.enabled() and not phone_grip.is_wrap(grasp):
                from action_plan import schedule
                candidate=schedule(grasp,speech.words or speech.captions,start,end)
                if candidate!=grasp:
                    try:
                        meta["visibility_preview"]=direction.check_lift(take,candidate)
                    except (ValueError,OSError,KeyError):
                        warnings.append("Nhịp theo lời nói không đạt kiểm tra tiếp xúc. Giữ nhịp đã kiểm tra.")
                    else:
                        grasp=candidate
            prefix=[a for a in cuts if a<start-1.45]
            suffix=[a for a in cuts if a>end+1.45]
            # Preserve a legible, unobstructed insert before returning to
            # the presenter. Prefer a real caption onset to a mid-word cut.
            if len(suffix)==1 and suffix[0]-end>=3.32:
                onsets=[a for a in marks if end+1.45<a<suffix[0]-1.55]
                if onsets:
                    suffix.insert(0,min(onsets,key=lambda a:abs(a-end-1.87)))
            if event:
                if not prefix:
                    prefix=[0.]
                if not suffix:
                    suffix=[speech.duration]
                if event.get("host")=="before":
                    prefix=[a for a in prefix if a==0. or a<event["anchor"]-1.25]
                if event.get("host")=="after":
                    suffix=[a for a in suffix if a==speech.duration or a>event["anchor"]+3.]
            slot=len(prefix)
            cuts=[*prefix,start,end,*suffix]
            picks["pickup"]=take
            if phone_grip.is_wrap(grasp):
                phone_grip.time_grip(grasp,speech.words,start,end,speech)
                picks.pop("palm",None)
                picks["table"]=replace(desk,image=host,overlay=chosen,grasp=grasp)
                warnings=[w for w in warnings if not w.startswith("Khó tách nền.")]
            warnings=[w for w in warnings if not w.startswith(("Dùng cảnh bàn","Sản phẩm được"))]
            warnings.append("Cận cảnh dùng lưới tay mẫu và góc xoay giới hạn từ ảnh gốc. Kiểm tra ngón tay, tỷ lệ và viền.")
    sequence=[]
    labels=[]
    count=len(cuts)-1
    nphoto=0
    for i,(start,end) in enumerate(zip(cuts,cuts[1:])):
        text=" ".join(w for a,b,w in speech.words if start<=(a+b)/2<end).casefold()
        fit=bool(re.search(r"\b(đệm|ôm|chạm|điều chỉnh|cổ áo|kính|cúc|quai)\b",text))
        hearing=bool(re.search(r"\b(nghe|âm|đeo|dùng|trải nghiệm|phối|mặc|thử)\b",text))
        detail=bool(re.search(r"\b(chi tiết|gần|viền|vòm|màu|thiết kế|chất liệu)\b",text))
        preferred=[]
        if i==0:preferred=["listen","palm","table"]
        elif i==count-1 and count>2:preferred=["portrait","listen","palm","table"]
        elif fit:preferred=["adjust","detail","palm"]
        elif i==1:preferred=["palm","table","photo"]
        elif hearing:preferred=["listen","adjust","palm"]
        elif detail:preferred=["detail","photo","table"]
        else:preferred=[("table","palm","photo","adjust","detail","portrait")[i%6]]
        if count>=3 and i==count-2 and "photo" not in labels and "detail" not in labels:
            preferred=["photo"]
        if "side" in picks and i>0 and i<count-1 and "side" not in labels and (
                "vòm" in text or "chất âm" in text or (labels[-1]=="adjust" and detail)):
            preferred=["side"]
        elif labels and labels[-1]=="adjust" and preferred[0]=="detail":preferred=["photo"]
        if "photo" not in labels and len(photos)==1 and i==count-2 and count>=5:
            preferred=["photo"]
        if "adjust" in labels and not fit and preferred[0]=="listen" and "listen" in labels[-2:]:
            preferred=["table","palm"]
        if (i>=2 and preferred[0] not in ("photo","side")
                and all(k in ("listen","adjust","portrait") for k in labels[-2:])):
            preferred=["detail" if detail else "photo"]
        if nphoto<len(photos) and len(photos)>1 and 0<i<count-1:
            # Keep semantically timed contacts and place alternate photos
            # in between. If slots run short, prioritize real additional views.
            remaining=len(photos)-1-nphoto
            if remaining>=count-1-i or (i%2 and preferred[0] not in ("adjust","side")):
                preferred=["photo"]
        elif count==2 and i==1 and len(photos)>1:
            preferred=["photo"]
        if options:
            preferred=direction.shot_order(preferred,meta,picks,text,i,count,labels[-1] if labels else None)
        if options and options.get("director"):
            from directed import wanted
            request = wanted(options["director"], i+1)
            local = options["director"].get("scene_actions", {}).get(str(i+1), [])
            if "closeup" in request and ("closeup" in local or i == max(1, count-2)):
                preferred = ["detail", "photo"]
        if wearing and count>=3:
            # Reserve the original medium view for the close. Otherwise a
            # previous 'listen' shot would force a cut to the packshot.
            if i==count-1:
                preferred=["portrait"]
            elif i==count-2:
                if nphoto<len(photos)-1:
                    preferred=["photo"]
                elif labels[-1]=="photo":
                    preferred=["adjust","detail"] if fit or hearing else ["detail","adjust"]
                elif preferred[0] not in ("adjust","photo","detail"):
                    preferred=["photo","detail"]
            elif 0<i and (fit or hearing) and preferred[0] in ("palm","table"):
                preferred=["adjust","photo"]
        if event and event["action"]=="ear" and start<=event["anchor"]<end:
            # The gesture needs the continuous live portrait, even when
            # the adjacent slot would normally force a still product photo.
            picks["table"]=replace(picks["table"])
        if i==slot:
            preferred=["pickup"]
        elif event and event["action"]=="ear" and start<=event["anchor"]<end:
            preferred=["table"]
        elif slot>=0 and i==slot+1 and i<count-1:
            preferred=["photo"]
        if options and options.get("director") and phone_grip.is_wrap(grasp) and slot >= 0 and i != slot:
            # Keep both the phone view and the supporting hand across inserts.
            # The same grip clock is also shared by the outgoing and incoming hand.
            preferred = ["table"]
            picks["table"] = replace(picks["table"])
        picks["photo"]=photos[nphoto%len(photos)]
        if gesture_timing.enabled() and "adjust" in preferred:
            from action_plan import cue, forbidden
            entries=speech.words or speech.captions
            if (end-start<1.35 or forbidden(entries,("touch","wear"),start,end)
                    or ("adjust" in labels and cue(entries,("touch",),start,end) is None)):
                preferred=[k for k in preferred if k!="adjust"]+["listen"]
        order=preferred+["table","photo","listen","palm","detail"]
        key=next(k for k in order if k in picks and (not sequence or picks[k] is not sequence[-1]))
        item=picks[key]
        if key=="table" and event and event["action"]=="transfer" and i>slot:
            item=replace(item,image=desk.image,source_id=id(host),grasp=dict(grasp,left=True))
        if key=="photo":
            nphoto+=1
        sequence.append(item)
        if key=="table" and phone_grip.is_wrap(item.grasp):
            key="handheld"
        labels.append("floor" if key=="table" and floor else key)
    if nphoto<len(photos)-1:
        warnings.append("Lời thoại ngắn nên chưa dùng hết góc chụp tải lên.")
    if options:
        sequence=direction.annotate(sequence,labels,meta,grasp)
    return (sequence,cuts),labels,warnings

@lru_cache(maxsize=1)
def pad_track():
    # Use the rounded-object reach as a timing prior only. The contact
    # anchor stays on the measured ear pad in the head's projection.
    from reach_model import trajectory
    try:
        return trajectory("cup")
    except (OSError,ValueError,KeyError):
        return None


def pad_motion(action,t):
    from reach_model import POINTS
    # The pad adapter was trained through the quintic clock with 55 ms lag.
    # Do not apply the point-to-point wrist weights a second time.
    if gesture_timing.enabled():
        reach=action.hold(t,0.,action.lift,action.lower)
        follow=action.hold(t,-.055,action.lift,action.lower)
    else:
        reach=action.hold(t)
        follow=action.hold(t,-.055)
    track=pad_track()
    if track is None:
        return reach,follow
    if gesture_timing.enabled():
        from reach_timing import adapt
        track=adapt("cup",track)
    hand=np.interp(reach,POINTS,track[:,0])
    wrist=np.interp(follow,POINTS,track[:,1])
    aperture=np.interp(follow,POINTS,track[:,2])
    # Keep a bounded delay at the wrist, with a soft release. Aperture
    # must not move the fingertip once the pad has been reached.
    return (.45*reach+.55*hand,
            float(np.clip(.5*(follow+wrist)-.1*aperture*follow*(1-follow),0.,1.)))


def lens_at(default,options,t):
    """A single absolute-time optical path even across a cut or resume."""
    for start,stop,a,b in options.get("lens_moves",()):
        if start<=t<=stop:
            u=ease((t-start)/(stop-start))
            # Constant perceived scale increments around the middle.
            zoom=a[0]*math.exp(math.log(b[0]/a[0])*u)
            weight=(zoom-a[0])/(b[0]-a[0]) if abs(b[0]-a[0])>1.e-8 else u
            return zoom,a[1]+weight*(b[1]-a[1]),a[2]+weight*(b[2]-a[2])
    return default


def guide(camera,t,phase,action):
    # Reuse the common body track at cuts. Only the camera and use case
    # introduce angle-dependent offsets. No changes to speech or lip weights.
    p=camera.follow.sample(t)
    hand=p.pop("hand")
    if camera.wearing:
        # drive() has already timed the fingertip and set its pressure. Keep
        # that exact contact clock, but let the neck, hair, clavicles and the
        # arm's contact projection all see the same speech-conditioned pose.
        p.pop("beat")
        if camera.direction.get("wardrobe"):
            p["framing"]=lens_at(camera.lens,camera.direction,t)
            p["camera"]=(0.,0.,.022)
        else:
            p["camera"]=(0., 0., .025 + .012*ease(phase))
        for name,value in p.items():
            camera.program[name]=value
            if camera.arm and name in camera.arm.prog:
                camera.arm.prog[name]=value
        return
    if camera.direction and camera.gesture in (13,14):
        # The enhanced track has already included eye lead and head motion
        # before inferring neck and clavicle rotations. Do not apply them twice.
        if camera.gesture==13:
            p["framing"]=lens_at(camera.lens,camera.direction,t)
            if camera.arm:
                p["beat"],wrist=pad_motion(action,t)
                camera.arm.prog["follow"]=wrist
        else:
            from choreography import support_ik
            p["supportMove"]=support_ik(*hand)
        travel=ease(phase)
        depth={"casual":.042,"studio":.023,"demonstration":.031,"natural":.035}[camera.direction["style"]]
        if camera.direction.get("closing"):
            travel=1.-travel
        p["camera"]=((0.,0.,depth) if camera.direction.get("wardrobe")
                     else (.004*(1.-2.*travel),0.,depth+.015*travel))
        for name,value in p.items():
            camera.program[name]=value
            if camera.arm and name in camera.arm.prog:
                camera.arm.prog[name]=value
        return
    wearing=camera.gesture==13
    if camera.gesture==15:
        camera.program["camera"]=(.072-.146*ease(phase),-.026+.047*ease(phase),.105+.052*ease(phase))
        camera.program["turn"]=p["turn"]
        camera.program["chest"]=p["chest"]
        camera.program["cervical"]=p["cervical"]
        camera.program["lag"]=p["lag"]
        return
    lift=action.hold(t)
    look=action.hold(t,.17,.31,.45)
    pan=ease(phase)
    pitch,yaw,roll=p["turn"]
    if wearing:
        p["framing"]=camera.lens
        if camera.arm:
            lift,wrist=pad_motion(action,t)
            camera.arm.prog["follow"]=wrist
        contact=lift if camera.arm else 0.
        yaw+=(-.078 if camera.arm else .065)+.029*contact
        roll+=.038*contact
        pitch+=.024*contact
        p["gaze"]=(-.6*yaw+.38*p["gaze"][0],.17*p["gaze"][1]-.42*p["attention"])
        p["beat"]=lift
    else:
        yaw+=.098*look
        pitch-=.048*look
        p["gaze"]=(3.12*look-.56*yaw,2.94*look-.25*p["attention"])
        p["beat"]=.72*lift+.25*hand[0]
    p["turn"]=(pitch,yaw,roll)
    p["camera"]=((.035 if wearing else -.038)*(1.-1.55*pan),.008*math.sin(math.pi*phase),
                 (.043+.028*pan) if wearing else .018+.018*pan)
    for name,value in p.items():
        camera.program[name]=value
        if camera.arm and name in camera.arm.prog:
            camera.arm.prog[name]=value
