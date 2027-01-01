"""Vietnamese action cues and constrained timing for supported product shots."""
import re
import unicodedata

NEGATIVE={"tránh","đừng","chớ","không","chưa","khỏi","cấm","chẳng"}
COMMANDS={
    "point": r"nhìn|xem|chỉ (?:vào|tay|cho)|để ý|đây|chú ý",
    "grip": r"cầm(?! tay\b)|nắm(?! tay\b)|trên tay",
    "lift": r"nhấc|nâng(?! cấp\b)|đưa (?:lên|gần|lại gần)",
    "turn": r"xoay|nghiêng|quay (?:nhẹ|sang|chai|hộp)",
    "release": r"đặt (?:\w+ ){0,3}(?:xuống|lại|lên bàn)|để xuống|hạ (?:tay|xuống)",
    "contact": r"chạm|sờ",
    "touch": r"chạm|sờ|chỉnh(?! sửa\b)|vuốt|cổ áo|đệm tai|đường may|cúc áo",
    "wear": r"đeo|mặc|thử áo|xỏ",
}
PATTERNS={key:re.compile(r"\b(?:"+pattern+r")\b") for key,pattern in COMMANDS.items()}


def clauses(entries):
    words,times=[],[]
    last=None
    for a,b,line in entries:
        tokens=re.findall(r"\w+|[.,;:!?…]",unicodedata.normalize("NFC",line.casefold()))
        n=sum(s.isalnum() or "_" in s for s in tokens)
        i=0
        for token in tokens:
            stop=token in ".,;:!?…"
            if words and (stop or (last is not None and a-last>.55) or token in ("nhưng","còn")):
                yield words,times
                words,times=[],[]
            last=b
            if not stop:
                times.append(float(a+(b-a)*(i+.5)/n))
                words.append(token)
                i+=1
    if words:
        yield words,times


def events(entries):
    for words,times in clauses(entries):
        text=" ".join(words)
        for kind,rule in PATTERNS.items():
            for match in rule.finditer(text):
                i=text.count(" ",0,match.start())
                prefix=words[max(0,i-5):i]
                negative=bool(NEGATIVE.intersection(prefix))
                yield times[i],kind,negative


def cue(entries,kinds,start,end):
    return min((at for at,k,neg in events(entries)
                if k in kinds and start<=at<end and not neg),default=None)


def forbidden(entries,kinds,start,end):
    neg=[v for at,k,v in events(entries) if k in kinds and start<=at<end]
    return bool(neg) and all(neg)


def focus(entries,left,length,duration,phases):
    """Prefer an explicit action over an unrelated noun in a distant shot."""
    keys={"grip":phases["contact"],"turn":phases["rotate"]+.03,
          "lift":phases["lift"],"release":phases["release"]}
    choices=[(at,kind) for at,kind,neg in events(entries) if kind in keys and not neg]
    if not choices:
        return left
    first=next(k for k in ("grip","lift","turn","release") if any(v==k for _,v in choices))
    mark=min((at for at,k in choices if k==first),key=lambda t:abs(t-left-length*keys[first]))
    target=mark-length*keys[first]
    if abs(target-left)<.22*length:
        return left
    return max(1.7,min(duration-length-1.7,target))


def schedule(grasp,entries,start,end):
    """Shift contact groups together. Preserve preload and return clearances."""
    p=dict(grasp["phases"])
    times=[((at-start)/(end-start),k) for at,k,neg in events(entries)
           if start<=at<end and not neg]
    def shift(keys,low,high):
        delta=min((at-keys[k] for at,k in times if k in keys),key=abs,default=0.)
        return min(high,max(low,delta))
    # A late grip must not force a faster lift. Leave the preload intact,
    # propagate the offset through the presentation and protect withdrawal.
    early=shift({"grip":p["contact"],"lift":p["lift"]},-.012,.016)
    mid=shift({"turn":p["rotate"]+.03},early,.028)
    late=shift({"release":p["release"]},max(-.021,mid-.018),.014)
    for delta,group in ((early,("contact","grip","lift")),(mid,("present","rotate")),
                        (late,("return","release"))):
        for k in group:
            p[k]=round(p[k]+delta,7)
    # A loaded wrist needs more time to accelerate and brake than the
    # unloaded reach. Spend part of the still hold, never the preload.
    p["present"]=round(p["present"]+.008,7)
    p["return"]=round(max(p["rotate"]+.098,p["return"]-.004),7)
    p["release"]=round(min(.789,p["release"]+.008),7)
    return dict(grasp,phases=p,seconds=float(end-start))
