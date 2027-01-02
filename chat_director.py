"""Turn bilingual production directions into whitelisted Studio settings.

An intent classifier ranks meanings. Positive command evidence is separately
required to submit. Spoken dialogue never becomes executable instructions.
"""
import re
import unicodedata

from intent_model import classify
from products import named_item, sentences


def has(text, pattern):
    return bool(re.search(r"\b(?:"+pattern+r")\b",text,re.I))


CUES = {
    "wear": r"mặc|đeo|xỏ|wear(?:ing)?|put on|try on",
    "collar": r"(?:chạm|chỉnh|sờ|vuốt)(?: \w+){0,3} cổ áo|adjust (?:the )?collar",
    "ear": r"(?:lên|vào|sát|gần) (?:bên )?(?:mặt|tai)|nghe điện thoại|to (?:her |the )?(?:face|ear)",
    "transfer": r"đổi tay|chuyển (?:sang )?tay|switch hands|transfer",
    "swipe": r"vuốt(?!.*cổ áo)|swipe|lướt màn hình",
    "grip": r"cầm|nắm|trên tay|hold(?:ing)?|grasp|grip",
    "lift": r"nhấc|nâng lên|lift|pick up|cầm .{0,28}lên",
    "place": r"đặt .{0,30}(?:xuống|lên bàn)|đặt xuống|put (?:it )?down|set it down",
    "turn": r"xoay|nghiêng|turn(?! off| on)|rotate",
    "touch": r"chạm|sờ|touch|tap",
    "point": r"chỉ (?:tay|vào|lên)|point(?:ing)? (?:to|at)",
    "observe": r"quan sát|nhìn (?:vào )?(?:sản phẩm|điện thoại)|inspect|examine",
    "look_camera": r"nhìn (?:vào )?(?:camera|ống kính)|look at the camera",
    "closeup": r"cận(?: cảnh| mặt| sản phẩm)?|close[- ]?up|detail shot",
    "approach": r"đưa .{0,24}gần (?:máy|camera)|bring closer",
    "use": r"dùng thử|thao tác|demo the product|using the product",
}
VETO=r"không(?: được| cần| muốn)?|đừng|cấm|tránh|bỏ|never|without|avoid|do not|don't|don’t|no"
NEG_RENDER=r"(?:không(?: cần| được| muốn)?|chưa|đừng|dừng|hủy|chỉ hỏi|do not|don't|don’t|never|stop|cancel|no) (?:tự )?(?:tạo|làm|xuất|dựng|render|quay|create|generate|make|produce|video|clip)"
ASK=r"có thể|được không|phải không|được chứ|như thế nào|làm sao|làm thế nào|thế nào|cách (?:tạo|làm|dựng)|hướng dẫn|cho .*hỏi|vì sao|bao nhiêu|tại sao|biết cách|how|can|could|would|does|what|which|why|is it|do you|should|explain"
START=r"tạo(?: cho .*?)?|dựng|làm|sản xuất|quay|xuất|generate|make|film|create|render|produce|record"
CHANGE=r"thay|đổi|sửa|chỉnh sửa|chỉnh lại|thêm|tắt|bật|giữ nguyên|bỏ|làm lại|tự nhiên hơn|nhẹ nhàng hơn|edit|change|replace|update|remove|add|keep|softer|turn off"
SCRIPT = re.compile(r"(?:kịch bản|lời (?:thoại|đọc)|script|narration|dialogue|linh nói|minh nói)\s*[:：]\s*",re.I)
SCENE = re.compile(r"^(?:hãy |please )?(?:sửa|thay|đổi|chỉnh|edit|replace|change)\s+(?:cảnh|shot|scene) (?:số )?(\d+)\s*[:：]\s*(.+)",re.I|re.S)


def extract(text):
    allow, deny = [], []
    for part in re.split(r"[.,;!?\n]|\b(?:nhưng|rồi|sau đó|but|then)\b",text):
        for name,pattern in CUES.items():
            for m in re.finditer(r"\b(?:"+pattern+r")\b",part,re.I):
                prefix=part[:m.start()]
                target=deny if has(prefix,VETO) else allow
                if name not in target:
                    target.append(name)
    if has(text,r"chỉ (?:giới thiệu |nói )?bằng lời(?: nói)?|không tương tác|chỉ nói|speech only|no interaction|voice only"):
        allow=["none"]
        deny=list(CUES.keys()-{"look_camera","observe","closeup"})
    return [v for v in allow if v not in deny], sorted(set(deny))


def decision(text, previous, has_images, script, label, margin, editing):
    if has(text,NEG_RENDER) or has(text,r"đừng sửa|không chỉnh sửa|don't edit|chưa cần dựng|không muốn làm|không muốn tạo|don't make|do not start|chỉ hỏi|không gửi|không render|không cần video|đừng vội|không phải lệnh|không yêu cầu"):
        return "QUESTION"
    if has(text,r"tiến độ|trạng thái|xong chưa|đến đâu|tới đâu|bao giờ (?:mới )?xong|bao lâu nữa|is my clip ready|how much time is left|đang dựng|đang render|progress|status|is it done|rendering finished|how much longer|video ready"):
        return "STATUS"
    if has(text,r"lịch sử|thư viện|tìm lại|video đã tạo|clip đã dựng|xem lại|danh sách (?:video|phiên bản)|các video đã tạo|history|library|list (?:my |past )?videos|previous versions|show my videos"):
        return "HISTORY"
    if "?" in text or has(text,ASK+r"|được ko|được k|được hem|giúp gì|được hông|có cần|có biết|hỗ trợ|được à|chưa nhỉ|có những|có cách|có nên|là gì|cần gì|cần những gì|cách dùng|nếu tạo|nếu dựng|hướng dẫn|cho hỏi|tôi muốn hỏi|tôi muốn biết|có làm|can you|could you|tell me") or re.match(r"(?:ai |bạn có |có cần |khi nào |tôi có |liệu )",text):
        return "QUESTION"
    if editing:
        return "EDIT"
    if script:
        return "EDIT" if previous else "GENERATE"
    if has(text,r"tôi đang|tôi đã|tôi chưa|i was|i am learning|lỗi khi|có hỗ trợ|có những"):
        return "QUESTION"
    if has(text,r"tạo|dựng|sản xuất|xuất video|quay (?:clip|video)|generate|make|film|create|render|produce|record|làm (?:cho|video|clip|quảng cáo|một|phim|review)") or has(text,r"tôi muốn (?:một )?(?:video|clip)|hãy giới thiệu|review this|showcase|i want (?:a )?video"):
        return "GENERATE"
    if has(text,CHANGE) or (previous and (has(text,VETO) or has(text,"chỉ giới thiệu bằng lời|chỉ nói|voice only"))):
        return "EDIT"
    if previous.get("pending") and has_images and (not text or has(text,r"đây|ảnh|tiếp tục|here|ok|continue")):
        return "GENERATE"
    if has(text,"linh|minh|nhân vật|presenter") and (extract(text)[0] or has(text,"giới thiệu|review|present")):
        return "EDIT" if previous else "GENERATE"
    if label=="GENERATE" and margin>.15 and has(text,r"video|clip|quảng cáo|review") and has(text,r"xin|hãy|làm|please|tạo|dùng|use"):
        return "GENERATE"
    if label in ("HISTORY","STATUS") and margin>.14:
        return label
    if label=="EDIT" and margin>.16 and previous and has(text,"giọng|phụ đề|nhạc|cảnh|voice|captions|music|scene"):
        return "EDIT"
    return "QUESTION"


def identify(text):
    # Avoid treating camera or location instructions as object names.
    text=re.sub(r"\b(?:camera|máy quay|màn hình|(?:trên |lên |cạnh )?bàn|cổ áo|ống kính|ánh sáng|cửa sổ)\b"," ",text)
    text=text.replace("sản phẩm"," ")
    for pattern,name in [(r"áo khoác|jacket","áo khoác"),(r"áo sơ mi","áo sơ mi"),
                         (r"áo thun|t-?shirt|shirt","áo thun"),(r"phone|smartphone|điện thoại","điện thoại"),
                         (r"headphones|tai nghe chụp tai","tai nghe chụp tai"),
                         (r"watch","đồng hồ đeo tay"),(r"shoes","giày thể thao"),
                         (r"kính|glasses","kính mắt"),(r"handbag","túi xách")]:
        if has(text,pattern):
            return name
    item=named_item(text)
    return item.name if item and item.name!="sản phẩm" else ""


def interpret(message, previous, has_images, script=""):
    message=unicodedata.normalize("NFC", message).strip()
    match=SCRIPT.search(message)
    edit=SCENE.match(message)
    if match and not edit:
        if script:
            raise ValueError("Chỉ chọn một nguồn lời đọc.")
        script=message[match.end():].strip()
        message=message[:match.start()].strip()
        if not script:
            raise ValueError("Hãy nhập lời đọc sau tiêu đề kịch bản.")
    text="" if edit else message.casefold()
    label,margin=classify(text)
    if (not script and not edit and has_images and not has(text,START+"|"+CHANGE+"|"+ASK+"|"+VETO)
            and "?" not in text and len(text.split())>=8 and len(sentences(text))>=2
            and has(text,r"xin chào|chào các bạn|hôm nay|đây là|cùng xem|mẫu này|mình đang")):
        script, text=message,""
    intent=decision(text,previous,has_images,script,label,margin,edit)
    english=has(text,r"what|can|how|make|create|generate|change|please|the|show|render a|status|history|edit|don't|why|video ready")
    base=dict(intent=intent,language="en" if english else "vi",classifier=label,margin=margin,
              blocked=False,reply="",actions=[],negative_constraints=[],scene_actions={},form={})
    if intent in ("QUESTION","HISTORY","STATUS"):
        if has(text,NEG_RENDER):
            reply="No render was started." if english else "Mình chưa gửi lệnh dựng mới. Lượt đang chạy vẫn được giữ nguyên."
        elif has(text,"giá|phí|cost|price"):
            reply="The local renderer uses no paid API." if english else "Bộ dựng chạy trên máy và không gọi API tính phí."
        elif has(text,"srt|voice|giọng|phụ đề"):
            reply="Attach an SRT and optionally a matching voice recording for Linh." if english else "Linh hỗ trợ SRT tối đa 120 giây. Bạn có thể gửi kèm bản thu khớp lời. Nếu không, Linh đọc bằng giọng Piper tiếng Việt."
        else:
            reply=("I can make vertical Vietnamese reviews with Linh or Minh. Attach 1–5 images of one product and describe your video. For a fixed script, use “Script:”." if english else
                   "Mình có thể dựng video review dọc với Linh hoặc Minh, thử áo phù hợp, cầm điện thoại hoặc giới thiệu sản phẩm trên bàn. Gửi 1–5 ảnh cùng sản phẩm với lệnh tạo video. Để đọc nguyên lời, thêm “Kịch bản:” trước nội dung.")
        return dict(base,reply=reply)
    form=dict(previous.get("form",{}))
    minh=form.get("presentation")=="minh"
    if has(text,"linh"): minh=False
    elif has(text,"minh"): minh=True
    if edit:
        index=int(edit[1])-1
        rows=previous.get("scenes") or []
        if not rows or index<0 or index>=len(rows):
            raise ValueError("Cảnh này chưa có trong video. Hãy xem danh sách cảnh đã dựng.")
        parts=[s["dialogue"] for s in rows]
        parts[index]=edit[2].strip()
        script="\n".join(p for p in parts if p)
        text=""
    if script:
        form["script"]=script
    name=identify(text)
    if name and not (intent=="EDIT" and form.get("name")):
        form["name"]=name
    for pattern,tone,delivery in [
        ("nhẹ nhàng|êm dịu|soft|gentle","friendly","soft"),
        ("sang trọng|luxury|elegant","elegant","soft"),
        ("năng động|nhiệt tình|energetic","lively","clear"),
        ("thuyết phục|persuasive","lively","natural"),
        ("chuyên nghiệp|professional","elegant","clear"),
        ("kể chuyện|storytelling","elegant","natural"),
        ("thân thiện|friendly|giọng tự nhiên|natural voice","friendly","natural")]:
        if has(text,pattern):
            form.update(tone=tone,delivery=delivery)
            break
    for key,pattern in (("music","nhạc|music"),("captions","phụ đề|captions|subtitles"),("sfx","hiệu ứng âm thanh|sound effects|sfx")):
        if has(text,pattern):
            form[key]="0" if has(text,"(?:"+VETO+r"|tắt|remove|mute|turn off)(?: \w+){0,2} (?:"+pattern+")") else "1"
    for pattern,val in [("studio","studio"),("đời thường|casual|lifestyle","casual"),("minh họa|demonstration","demonstration")]:
        if has(text,pattern):
            form["review_style"]=val
    if has(text,"tay tự nhiên|mượt hơn|nhẹ hơn|less motion|subtle"):
        form["movement_intensity"]="low"
    elif has(text,"mạnh hơn|expressive"):
        form["movement_intensity"]="expressive"
    for val in ("15","30"):
        if re.search(r"\b"+val+r"\s*(?:giây|s|seconds?)\b",text):
            form["target_seconds"]=val
    positive,negative=extract(text)
    actions=list(previous.get("actions",[]))
    deny=set(previous.get("negative_constraints",[]))
    if "none" in positive:
        actions=[]
    elif positive:
        actions=[a for a in actions if a!="none"]
    deny.difference_update(positive)
    deny.update(negative)
    actions=list(dict.fromkeys(a for a in actions+positive if a not in deny))
    targeted=dict(previous.get("scene_actions",{}))
    for num,clause in re.findall(r"(?:cảnh|shot|scene)\s+(\d+)\s+([^.;\n]+)",text):
        ops,_=extract(clause)
        if ops: targeted[str(int(num))]=ops
    for key in list(targeted):
        targeted[key]=[k for k in targeted[key] if k in actions]
    policy="auto"
    if "none" in actions or ("wear" not in actions and deny & {"grip","lift","wear","touch"}):
        policy="none"
    elif set(actions)&{"grip","lift","place","swipe","ear","transfer","touch","point","turn","use"}:
        policy="demonstrate"
    form.update(presentation="minh" if minh else "demo",motion_quality="standard" if minh else "enhanced",
                product_interaction="auto" if minh else policy,try_on="0" if "wear" in deny or "none" in actions else "1")
    if minh:
        form.pop("movement_intensity",None)
        form.pop("review_style",None)
        form["captions"]="0"
    if has(text,"không cầm|đừng cầm|no holding") and "wear" not in deny and form.get("name"):
        item=named_item(form["name"])
        if item and item.group in ("top","outfit","bottom","shoes","headphones") and "none" not in actions:
            form["product_interaction"]="auto"
    if has(text,"cinematic|điện ảnh|đi bộ|bước vào|đi vài bước|walk|over.the.shoulder|tương tác với người|chạy bộ|360|xoay toàn thân"):
        base.update(blocked=True,reply="Chế độ tạo sinh, góc sau và đi lại chưa khả dụng. Hãy yêu cầu một góc có sẵn hoặc chuyển động nhỏ.")
    if not has_images and not base["blocked"]:
        base["reply"]="Attach 1–5 images of this product." if english else "Hãy gửi 1–5 ảnh cùng sản phẩm. Mình sẽ dùng lại chỉ dẫn vừa nhập."
    return dict(base,form=form,actions=actions,negative_constraints=sorted(deny),scene_actions=targeted)
