"""Opt-in direction for local review shots. Standard keeps its original scheduler."""
from dataclasses import replace
import re



STYLES = {"natural", "demonstration", "studio", "casual"}
INTENSITIES = {"low": .62, "natural": 1., "expressive": 1.19}
POLICIES = {"auto", "hold", "demonstrate", "table", "none"}
MANIPULATE = re.compile(r"\b(cầm|nhấc|quai|xoay|nghiêng|nâng|đưa gần|mở nắp|trên tay)\b", re.I)
DESCRIBE = re.compile(r"\b(camera|nút|viền|mặt lưng|chi tiết|đường may|logo|cổng|màn hình)\b", re.I)


def parse(form, presentation):
    mode=form.get("motion_quality","standard")
    if mode=="cinematic":
        raise ValueError("Cinematic AI chưa khả dụng trên cấu hình này. Hãy chọn Nâng cao.")
    if mode not in ("standard","enhanced"):
        raise ValueError("Chất lượng chuyển động không hợp lệ.")
    style=form.get("review_style","natural")
    intensity=form.get("movement_intensity","natural")
    interaction=form.get("product_interaction","auto")
    if style not in STYLES or intensity not in INTENSITIES or interaction not in POLICIES:
        raise ValueError("Kiểu review, mức chuyển động hoặc thao tác với sản phẩm không hợp lệ.")
    if mode=="standard":
        if (style,intensity,interaction)!=("natural","natural","auto"):
            raise ValueError("Hãy chọn Nâng cao để thay đổi phong cách và cách tương tác.")
        return None
    if presentation!="demo":
        raise ValueError("Chuyển động nâng cao chỉ dùng trong Nhiều góc · Dùng thử.")
    return dict(mode=mode,style=style,intensity=intensity,interaction=interaction)


def forbidden_by_speech(speech):
    from action_plan import forbidden
    return any(forbidden(speech.words or speech.captions,(k,),0.,speech.duration)
               for k in ("grip","lift","contact"))


def casting(options, piece, kind, images, speech, picks, warnings):
    """Reject ambiguous silhouettes before building any lift or palm shot."""
    from pickup import plan_grasp
    from phone_grip import fit, is_wrap
    from presentation import isolate
    from scenes import predict
    from gesture_timing import enabled as actions
    policy=options["interaction"]
    def choose(view):
        if kind=="phone":
            return fit(view,options["intensity"])
        return plan_grasp(view,kind,options["intensity"])
    plan=choose(piece)
    selected=piece
    candidates=[(piece,plan)]
    # Only substitute a second view if the first has an unreliable silhouette.
    # Keep its actual colours and orientation. Never extrapolate the back.
    views=[plan["confidence"]]
    if kind and policy not in ("table","none"):
        for image in images[1:]:
            other=isolate(image,predict)
            proposal=choose(other)
            candidates.append((other,proposal))
            views.append(proposal["confidence"])
            if not plan["accepted"] and proposal["accepted"]:
                selected,plan=other,proposal
    meta=dict(options,confidence=plan["confidence"],kind=kind or "other",
              view_scores=views,source_views=len(images),decision="")
    text=" ".join(w for _,_,w in speech.words)
    wants=policy in ("hold","demonstrate") or (
        policy=="auto" and (is_wrap(plan) or options["style"]=="demonstration" or
                            bool(MANIPULATE.search(text))))
    if actions() and policy not in ("none","table"):
        from action_plan import forbidden, cue
        entries=speech.words or speech.captions
        def veto(*kinds):
            return forbidden(entries,kinds,0.,speech.duration)
        if "listen" in picks and (veto("wear") or veto("contact")):
            for key in ("listen","adjust","side","portrait"):
                picks.pop(key,None)
            warnings.append("Bỏ cảnh đeo hoặc mặc theo yêu cầu trong lời đọc.")
        if veto("grip") or veto("lift") or veto("contact"):
            picks.pop("palm",None)
            warnings.append("Lời thoại yêu cầu tránh cầm hoặc nhấc. Bỏ cảnh cầm sản phẩm.")
            wants=False
        elif policy=="auto" and not is_wrap(plan) and options["style"]!="demonstration":
            wants=cue(entries,("grip","lift","turn"),0.,speech.duration) is not None
        if veto("turn"):
            plan["no_rotate"]=True
        if veto("touch"):
            picks.pop("adjust",None)
    director = options.get("director")
    if director:
        from directed import wanted
        if "turn" in director.get("negative_constraints", ()):
            plan["no_rotate"] = True
        if "touch" in director.get("negative_constraints", ()):
            picks.pop("adjust",None)
        if wanted(director) & {"swipe","ear","point","touch","transfer","grip","lift","place"}:
            if not forbidden_by_speech(speech):
                wants = True
        meta.pop("director",None)
    enabled=plan["accepted"] and wants and policy not in ("none", "table") and speech.duration>=7.6
    if policy in ("none","table"):
        msg="Giới thiệu bên cạnh ảnh gốc." if policy=="none" else "Sản phẩm đứng trên bàn, xen kẽ cận cảnh."
        allowed={"photo","table"}
        for key in list(picks):
            if key not in allowed:
                del picks[key]
    elif not plan["accepted"] and (kind or policy=="hold"):
        msg=plan["reason"]+" Dùng cảnh bàn và ảnh gốc."
        warnings.append(msg)
        for key in list(picks):
            if key not in ("photo","table"):
                del picks[key]
    elif enabled:
        msg=plan["reason"]+" Nhấc và giữ trên tay." if policy=="hold" else plan["reason"]+" Nhấc, xoay nhẹ và đặt xuống."
        if plan.get("no_rotate"):
            msg=plan["reason"]+" Giữ thẳng sản phẩm theo lời đọc."
        if is_wrap(plan):
            msg=plan["reason"]+(" Giữ ổn định." if policy=="hold" else " Nâng và nghiêng nhẹ theo lời đọc.")
            if plan.get("no_rotate"):
                msg=plan["reason"]+" Giữ góc máy cố định theo lời đọc."
            elif policy!="hold":
                import phone_actions
                if director:
                    from directed import phone_request
                    pick=phone_actions.choose(candidates, speech, warnings,
                                              phone_request(director, speech, speech.cuts))
                else:
                    pick=phone_actions.choose(candidates,speech,warnings)
                if pick:
                    selected,plan=pick
                    meta["confidence"]=plan["confidence"]
        if len(images)==1:
            msg+=" Chỉ thấy một mặt, giới hạn góc xoay."
    elif "listen" in picks and policy!="hold":
        msg="Dùng cảnh đeo hoặc mặc minh họa theo ảnh đầu vào."
    else:
        msg="Giữ tư thế giới thiệu, chuyển góc theo câu nói."
        if wants:
            msg=("Đoạn đọc dưới 7,6 giây." if plan["accepted"] else plan["reason"])+" Bỏ cảnh nhấc vật."
            warnings.append(msg)
    if policy in ("none","table") or "palm" not in picks:
        warnings[:]=[x for x in warnings if not x.startswith("Sản phẩm được")]
    if "listen" not in picks:
        warnings[:]=[x for x in warnings if not x.startswith("Cảnh đeo hoặc mặc")]
    meta["decision"]=msg
    plan["hold_only"]=policy=="hold"
    return meta,selected,plan if enabled else None


def cadence(cuts,speech,style):
    # Snap to an actual utterance boundary, without splitting a short sentence.
    if style=="natural" or speech.duration<5:
        return cuts
    span={"demonstration":2.95,"casual":4.2,"studio":3.8}[style]
    n=max(2,round(speech.duration/span))
    marks=[(s,0.) for s in speech.cuts[1:]]+[(s,.18) for s,_,_ in speech.captions]
    result=[0.]
    for i in range(1,n):
        ideal=i*speech.duration/n
        points=[(abs(a-ideal)+cost,a) for a,cost in marks if
                result[-1]+1.85<=a<=speech.duration-1.72*(n-i) and abs(a-ideal)<.82]
        if points:
            result.append(float(min(points)[1]))
        elif ideal-result[-1]>=1.85:
            result.append(ideal)
    return [*result,speech.duration]


def shot_order(preferred,meta,picks,text,index,count,previous):
    if meta["interaction"] in ("table","none"):
        return ["table","photo"] if index in (0,count-1) or previous=="photo" else ["photo","table"]
    if not 0<index<count-1:
        return preferred
    if meta["interaction"]=="demonstrate" and "adjust" in picks and index==1:
        return ["adjust","listen"]
    if DESCRIBE.search(text) and "adjust" not in preferred:
        return ["photo","detail"]
    if meta["style"]=="casual" and index%2==0:
        return ["palm","listen","table"]
    if meta["style"]=="studio" and index%2==1:
        return ["photo","table"]
    return preferred


def check_lift(shot, plan):
    """Probe actual hand and depth textures before committing the shot list."""
    from scenes import Camera
    from pickup import Pickup
    from resources import check_ram
    check_ram()
    camera=Camera((720,1280))
    try:
        camera.load(shot)
        item=Pickup(camera,replace(shot,grasp=plan))
        lowest=1.
        from phone_grip import is_wrap
        probes=(.295,.35,.413,.449,.51,.56,.622,.711,.747)
        from gesture_timing import enabled
        if enabled() and not is_wrap(plan):
            p=plan["phases"]
            knots=[p[k] for k in ("grip","lift","present","rotate","return","release")]
            probes=tuple(sorted(set((*probes,*knots,*[(a+b)/2 for a,b in zip(knots,knots[1:])]))))
        if is_wrap(plan):
            event=plan.get("event",{})
            start,end=plan.get("cut",[0.,1.])
            for left in ([False,True] if event.get("action")=="transfer" else [False]):
                host=replace(shot,gesture=12,grasp=dict(plan,cut=[start,end],left=left))
                wide=Pickup(camera,host)
                times=[(end+.35,0.),(end+.65,1.)] if left else [(start-.5,0.),(start,1.)]
                if not event:
                    times.extend([(end,.35),(end+.6,0.)])
                elif event["action"]=="ear":
                    times.extend((event["anchor"]+dt,.4) for dt in (.28,.48,.72,1.1))
                for phase,beat in times:
                    if wide.draw(phase,beat)[3]<.85:
                        raise ValueError("Điện thoại bị che ở cảnh nhân vật.")
            if event and event["action"]!="ear":
                probes+=tuple((event["anchor"]+dt-start)/(end-start)
                              for dt in (-.32,.05,.28,.52,.77,1.13))
            probes=(0.,.12,*probes,.86,1.)
        for phase in probes:
            _,front,rear,visible,lift=item.draw(phase)
            lowest=min(visible,lowest)
            if lift>.01 and (min(front,rear)<3. or visible<.60):
                raise ValueError("Vùng tiếp xúc chưa chắc chắn hoặc vật bị che nhiều.")
        return round(lowest,4)
    finally:
        camera.close()


def annotate(shots,labels,meta,grasp):
    return [replace(s,direction=dict(meta,angle=label,closing=i==len(shots)-1 and i>0),
                    grasp=grasp if s.pickup else s.grasp)
            for i,(s,label) in enumerate(zip(shots,labels))]
