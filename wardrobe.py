"""One fitted actor per recording, re-used at all focal lengths and on resume."""
from dataclasses import replace
from hashlib import sha256
import re

from PIL import Image

import filming
from action_plan import cue, forbidden
from direction import cadence
from motion import wearer
from prepare_models import ROOT
from presentation import isolate


TOPS = {"top", "collared"}
HINTS = {
    "top": "Cần ảnh áo thun tay ngắn chính diện, thấy trọn cổ, gấu và hai tay áo, nền trơn.",
    "collared": "Cần áo polo hoặc sơ mi tay ngắn, đóng cúc, hai lá cổ và nẹp tương phản rõ.",
    "glasses": "Cần ảnh chính diện, thấy trọn hai tròng kính và cầu kính.",
    "headphones": "Cần tai nghe chụp đầu chính diện, thấy đủ quai và cả hai đệm.",
}
CALIBRATED = "94dca19b612b54f2bfebd50de946cbacdebcd1abcf675123043605f527bc32c6"


def family(group, title):
    if group == "top":
        if re.search(r"\b(tay dài|dài tay|khoác|hoodie|cardigan|long sleeve|jacket|"
                     r"ba lỗ|hai dây|không tay|len|áo dài|áo nỉ|áo có mũ|croptop|hở vai|cổ lọ)\b",title,re.I):
            return "unsupported"
        return "collared" if re.search(r"\b(polo|sơ mi|áo có cổ|button up)\b", title, re.I) else "top"
    if group == "headphones":
        return group
    if group == "accessory" and re.search(r"\b(kính|glasses|sunglasses)\b",title,re.I):
        return "glasses"
    import wear_catalog
    return wear_catalog.kind(group,title)


def fitted_actor(images, kind):
    from scenes import predict
    if kind in TOPS or kind == "glasses":
        with Image.open(ROOT/"static/linh.png") as source:
            base = source.convert("RGB")
        if base.size != (941,1672) or sha256(base.tobytes()).hexdigest() != CALIBRATED:
            raise ValueError("Chân dung Linh đã thay đổi. Khôi phục static/linh.png trước khi mặc thử.")
        if kind == "glasses":
            from eyewear_fit import fit
        elif kind == "collared":
            from garment_fit import fit_collared as fit
        else:
            from garment_fit import fit
    elif kind != "headphones":
        import wear_catalog
    for index, image in enumerate(images, 1):
        if kind == "unsupported":
            break
        piece = isolate(image, predict)
        if piece is None:
            continue
        if kind == "headphones":
            actor = filming.project_cans(piece)
        elif kind in TOPS or kind == "glasses":
            plate = fit(base,piece)
            actor = None if plate is None else wearer(plate, "top" if kind in TOPS else "accessory", "kính")
        else:
            actor = wear_catalog.fit(piece, kind)
        if actor is not None:
            return actor, index
    hint = HINTS.get(kind) or wear_catalog.hint(kind)
    raise ValueError("Chưa thể mặc thử. " + hint + " Bạn cũng có thể tắt Mặc thử để dùng cách dựng cũ.")


def _lens(kind, label):
    # Full plate UV, never crop or re-estimate face, depth or garment at cuts.
    focus = {"shoes":(.50,.79,2.12), "pants":(.50,.62,1.52), "skirt":(.50,.60,1.52),
             "watch":(.38,.46,2.04), "hat":(.51,.30,1.62), "necklace":(.52,.46,1.76),
             "glasses":(.52,.30,1.80)}
    x,y,z = focus.get(kind,(.52,.59,1.68))
    if label=="listen":
        return (1.,0.,0.)
    if label=="portrait":
        x,y,z = (.51,.50,1.18) if kind in TOPS else (.50,.36,1.36)
    elif label in ("adjust","showcase"):
        if kind in TOPS:
            # Keep the resting forearm outside the frame throughout the
            # collar reach. Otherwise it reads as an extra limb at the edge.
            x,y,z = (.532,.586,1.87) if label=="adjust" else (.514,.55,1.42)
        else:
            z = 1. + .57*(z-1.)
    # Leave a safety margin for the inverse projection of the room texture.
    x = max(.504/z,min(1.-.504/z,x))
    y = max(.504/z,min(1.-.504/z,y))
    return z, (1.-2*x)*z, (2*y-1.)*z


def _gesture_slot(kind, cuts, speech):
    if kind not in TOPS | {"headphones"} or len(cuts)<4:
        return None
    if kind=="headphones" and filming.pad_track() is None:
        return None
    entries = speech.words or speech.captions
    ranked = []
    for i in range(1,len(cuts)-2):
        start,end = cuts[i:i+2]
        if end-start < 2.15 or forbidden(entries,("touch","wear"),start,end):
            continue
        words = " ".join(text for a,b,text in entries if start<=a<end)
        explicit = cue(entries,("touch",),start,end) is not None
        collar = kind in TOPS and re.search(r"\bcổ\b",words,re.I)
        if not (explicit or collar or kind=="headphones"):
            continue
        ranked.append((0 if explicit else 1, i))
    return min(ranked,default=(0,None))[1]


def connect_views(shots,cuts):
    """Only interpolate compatible full-plate views. Do not mix subjects."""
    from math import log
    views=[[] for _ in shots]
    for i,(left,right) in enumerate(zip(shots,shots[1:])):
        if (left.image is not right.image or left.gesture!=right.gesture or
                not left.detail_view or not right.detail_view or left.detail_view==right.detail_view):
            continue
        at=cuts[i+1]
        # No lens motion during a collar pinch. Use the neighbouring hold
        # for reframing, leaving the hand time to clear the border first.
        a,b=left.detail_view,right.detail_view
        length=min(1.64,max(.74,.57+1.75*abs(log(b[0]/a[0]))))
        lead=.0 if left.interaction else length*.54
        tail=.0 if right.interaction else length*.46
        if left.interaction:
            tail=length
        elif right.interaction:
            lead=length
        # A short opening / closing shot has no competing move on its
        # outer side. Borrow that time when the usual half would produce
        # a fast zoom. Peak derivative of the quintic ease is 1.875.
        minimum=1.875*abs(log(b[0]/a[0]))/(30.*.029)
        def budget(span,outer):
            return max(.47*span,min(.90*span,minimum)) if outer else .47*span
        lead=min(lead,budget(at-cuts[i],i==0))
        tail=min(tail,budget(cuts[i+2]-at,i+2==len(shots)))
        if lead+tail<=0.:
            continue
        move=(at-lead,at+tail,a,b)
        views[i].append(move)
        views[i+1].append(move)
    return [replace(shot,direction=dict(shot.direction,lens_moves=moves)) if moves else shot
            for shot,moves in zip(shots,views)]


def arrange(images,kind,speech,options,fixed=False):
    actor,index = fitted_actor(images,kind)
    cuts = [0.,speech.duration] if fixed else cadence(filming.boundaries(speech),speech,options["style"])
    count = len(cuts)-1
    slot = _gesture_slot(kind,cuts,speech)
    director = options.get("director")
    if director and (kind in TOPS or kind=="headphones" and filming.pad_track() is not None):
        from directed import adjust_slot, wanted
        slot = adjust_slot(director, cuts, speech, slot)
    notes = []
    if len(images)>1:
        notes.append(f"Dùng ảnh số {index} làm mẫu chung cho toàn bộ video.")
    labels, shots = [], []
    digest = sha256(actor.image.tobytes()).hexdigest()
    for i in range(count):
        if i==0:
            label = "listen"
        elif i==slot:
            label = "adjust"
        elif i==count-1 and count>2:
            label = "portrait"
        elif count>3 and i==1 and kind in TOPS and slot != 2:
            label = "showcase"
        else:
            label = "showcase" if labels[-1]=="worn_detail" else "worn_detail"
        if director and i != slot and "closeup" in wanted(director, i+1):
            explicit = director.get("scene_actions", {}).get(str(i+1), ())
            if "closeup" in explicit or i == max(1, count-2):
                label = "worn_detail"
        if kind=="headphones":
            lens = label if label in ("listen","portrait","adjust") else "portrait"
            if labels and labels[-1]==lens:
                lens = "listen"
            shot = filming.close(actor,lens)
            label = lens
        else:
            action = ("neckline" if kind in TOPS else "ear") if label=="adjust" else ""
            shot = replace(actor,interaction=action,detail_view=_lens(kind,label))
        meta = dict(options,angle=label,closing=i==count-1 and i>0,wardrobe=kind,
                    plate=digest,view=index,fixed=fixed)
        labels.append(label)
        shots.append(replace(shot,direction=meta))
    if not fixed:
        shots=connect_views(shots,cuts)
    return (shots,cuts),labels,notes


def validate(shots,kind):
    """Fail before encoding, including a partially restored or mixed plan."""
    image = shots[0].image
    digest = sha256(image.tobytes()).hexdigest()
    for shot in shots:
        opt = shot.direction or {}
        if (opt.get("wardrobe")!=kind or opt.get("plate")!=digest or shot.image is not image
                or not shot.mouth[2] or shot.overlay is not None or shot.pickup
                or not (shot.coordinated_wear or kind=="headphones" and shot.gesture==13)):
            raise ValueError("Trang phục hoặc nhân vật thay đổi giữa các cảnh. Hãy tạo lại video.")
    return dict(kind=kind,source=shots[0].direction["view"],plate=digest,shots=len(shots))
