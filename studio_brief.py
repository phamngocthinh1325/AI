"""JSON contract at the chat / scheduling / delivery boundaries."""
import math
import re

from chat_director import CUES
from quality import PROFILES

ACTIONS = frozenset(CUES) | {"none"}
TEXT_FIELDS = ("actor","dialogue","facial_expression","body_pose","product_interaction",
               "camera_angle","camera_motion","lighting","sound_cue","transition")


def validate(b, *, final=False):
    def require(ok):
        if not ok:
            raise ValueError("Kế hoạch video thiếu dữ liệu hoặc sai mốc thời gian.")
    def number(x):
        return type(x) in (int,float) and math.isfinite(x) and x>=0
    require(isinstance(b,dict))
    for k in ("project_id","product_id"):
        require(isinstance(b.get(k),str) and re.fullmatch("[a-f0-9]{32}",b[k]))
    for k in ("language","character_id","script","visual_style","camera_style","lighting",
              "voice_id","speech_style","product_name"):
        require(isinstance(b.get(k),str))
    require(b["character_id"] in ("linh","minh") and b["language"]=="vi")
    require(b.get("resolution") in [list(v[0]) for v in PROFILES.values()] and
            b.get("fps")==30 and b.get("aspect_ratio")=="9:16")
    for k in ("background_music","sound_effects","subtitles"):
        require(type(b.get(k)) is bool)
    for k in ("actions","negative_constraints","transitions","continuity_constraints"):
        require(isinstance(b.get(k),list) and all(isinstance(a,str) for a in b[k]))
    require(set(b["actions"]+b["negative_constraints"])<=ACTIONS)
    deny=set(b["negative_constraints"])
    require(not set(b["actions"]) & deny)
    require(isinstance(b.get("scenes"),list) and number(b.get("duration")))
    if final:
        require(b["scenes"] and b["script"].strip() and b["duration"]>0)
    prev=0.
    for i,s in enumerate(b["scenes"],1):
        require(isinstance(s,dict) and s.get("scene_id")==i and s.get("actor")==b["character_id"])
        require(all(isinstance(s.get(k),str) for k in TEXT_FIELDS))
        require(s.get("product_id")==b["product_id"])
        require(number(s.get("start_time")) and number(s.get("end_time")))
        start,end=s["start_time"],s["end_time"]
        require(end>start and abs(start-prev)<.001)
        require(isinstance(s.get("hand_actions"),list) and all(isinstance(a,str) for a in s["hand_actions"]))
        require(not (set(s["hand_actions"]+[s["product_interaction"]]) & deny))
        if final:
            for t in s.get("action_times",{}).values():
                require(number(t) and start-.001<=t<=end+.001)
        prev=end
    if b["scenes"]:
        require(abs(prev-b["duration"])<.05)
    return b


def brief(project_id,product_id,d,settings):
    f=d["form"]
    actor="minh" if settings["presentation"]=="minh" else "linh"
    timeline=settings.get("timeline")
    script="\n".join(row[2] for row in timeline.cues) if timeline else settings["script"]
    duration=timeline.cues[-1][1] if timeline else settings["seconds"]
    voice="recording" if timeline and timeline.audio else "piper-"+actor
    return validate(dict(project_id=project_id,product_id=product_id,character_id=actor,
        product_name=settings["name"],script=script,language="vi",duration=duration,
        resolution=list(PROFILES[settings["quality"]][0]),fps=30,aspect_ratio="9:16",
        visual_style=f.get("review_style","natural"),camera_style=settings["presentation"],
        lighting="source",voice_id=voice,speech_style=settings["tone"]+"/"+settings["delivery"],
        background_music=settings["music"],sound_effects=f.get("sfx","1")!="0",
        subtitles=settings["captions"],scenes=[],actions=d["actions"],transitions=[],
        continuity_constraints=["actor","voice","source_light","product_id","outfit","contact"],
        negative_constraints=d["negative_constraints"],phase="requested"))


def finish(b, title, script, duration, checks):
    rows=checks.get("storyboard",[])
    if (not rows or checks.get("av_ms",999)>50 or not checks.get("frames")
            or [checks.get("width"),checks.get("height")]!=b["resolution"]
            or checks.get("fps")!=b["fps"]):
        raise ValueError("Thiếu phân cảnh hoặc video chưa đạt tiêu chí xuất. Kiểm tra lại lượt dựng.")
    if "wear" in b["actions"] and (not checks.get("try_on") or
            any(s["product_interaction"]!="wear" for s in rows)):
        raise ValueError("Không giữ được trang phục yêu cầu xuyên suốt video.")
    return validate(dict(b,product_name=title,script=script,duration=duration,scenes=rows,
                         transitions=[s["transition"] for s in rows],phase="rendered"),final=True)
