"""Compile structured chat directives onto the renderer's actual speech clock.

Directives never become spoken words. Only the existing renderer may establish
contact, and only its accepted plan is eligible for the final storyboard.
"""
from dataclasses import replace

from action_plan import cue, forbidden


def wanted(director, scene=None):
    """One-based targeted actions take precedence over untimed requests."""
    by_scene = director.get("scene_actions", {})
    actions = set(director.get("actions", ()))
    for group in by_scene.values():
        if scene is None:
            actions.update(group)
        else:
            actions.difference_update(group)
    if scene is not None:
        actions.update(by_scene.get(str(scene), ()))
    return actions - set(director.get("negative_constraints", ()))


def configure(options, group, title, try_on):
    from presentation import placement
    from wardrobe import family
    d = options["director"]
    request = wanted(d)
    deny = set(d.get("negative_constraints", ()))
    explicit = bool(request & {"wear", "collar"})
    none = "none" in request
    wear = family(group, title)
    if "wear" in deny or none:
        try_on = False
    if explicit and (not wear or not try_on or options.get("mode") != "enhanced"):
        raise ValueError("Yêu cầu mặc thử cần Linh và ảnh trang phục đúng nhóm. Không thể thay bằng cảnh bàn.")
    mode = options.get("interaction", "auto")
    if wear and try_on and (explicit or mode in ("auto", "demonstrate")):
        mode = "auto"
    elif (none or placement(group, title) == "floor" or deny & {"grip", "lift", "wear", "place"}
          or (deny & {"touch"} and not request & {"grip", "lift"})):
        mode = "none"
    elif request & {"swipe", "ear", "transfer", "point", "touch", "grip", "lift", "place"} and mode in ("auto", "hold") and not (mode=="hold" and request=={"grip"}):
        mode = "demonstrate"
    return dict(options, interaction=mode), try_on


def phone_request(d, speech, cuts):
    """Pick one supported operation. Time it to a word or a directed shot."""
    from phone_cues import request
    name, at = request(speech)
    commands = ("swipe", "transfer", "ear", "touch", "point")
    explicit = next((op for op in commands if op in wanted(d)), "")
    if explicit:
        if name != explicit:
            # The screen may be discussed without speaking the instruction.
            at = cue(speech.words or speech.captions, ("point",), 2.14, speech.duration-2.65)
            if at is None:
                at = speech.duration*.48
        name = explicit
        cuts = list(cuts) + [speech.duration]
        for i, (a, b) in enumerate(zip(cuts, cuts[1:]), 1):
            if name in d.get("scene_actions", {}).get(str(i), []):
                at = (a+b)*.5
                break
        lo, reserve = (.55, 2.65) if name == "ear" else (2.15, 2.66)
        at = min(speech.duration-reserve, max(lo, at))
    denied = set(d.get("negative_constraints", ()))
    if name in denied or ("touch" in denied and name in {"swipe","point"}):
        return "", 0.
    return name, float(at or 0.)


def adjust_slot(d, cuts, speech, fallback):
    if "none" in wanted(d) or set(d.get("negative_constraints", ())) & {"touch", "collar"}:
        return None
    targets = {"collar", "touch"}
    if not targets & wanted(d):
        return fallback
    slots = []
    for i in range(1, len(cuts)-2):
        start, end = cuts[i:i+2]
        if (end-start >= 2.15 and wanted(d, i+1) & targets
                and not forbidden(speech.words or speech.captions, ("touch","wear"), start, end)):
            slots.append(i)
    return fallback if fallback in slots else next(iter(slots), None)


def tag(shot, i, d):
    """Preserve small controls in the same character checkpoint as the shot."""
    meta = dict(shot.direction or {})
    meta.pop("director", None)
    return replace(shot, direction=dict(meta, requested=sorted(wanted(d, i+1)),
        denied=d.get("negative_constraints", []), product_id=d["product_id"]))


def minh_reach(shot, reach, start, end, index):
    from everyday import Reach
    opt = shot.direction or {}
    if "requested" not in opt:
        return reach
    if "point" in opt["denied"] or "none" in opt["requested"] or end-start < 1.45:
        return Reach(0., 1., False)
    if "point" in opt["requested"] and index == 0 and not reach.intent:
        span = min(2.94, .83*(end-start))
        return Reach(.5*(end-start-span), span, True)
    return reach


def storyboard(plan, speech, tone, male, d, cues, notices):
    """Validate visual constraints before encoding and expose accepted actions."""
    import everyday
    from motion import scheduled_action
    from movie import _dissolve
    from phone_grip import is_wrap

    shots, cuts = plan
    rows = []
    achieved = set()
    events = getattr(cues, "events", ())
    support = "right"
    deny = set(d.get("negative_constraints", ()))
    for i, (shot, start, end) in enumerate(zip(shots, cuts, cuts[1:])):
        acts = []
        times = {}
        opt = shot.direction or {}
        angle = opt.get("angle", "medium" if shot.mouth[2] else "detail")
        item = shot.grasp or {}
        host = bool(shot.mouth[2])
        worn = bool(opt.get("wardrobe"))
        interaction = "wear" if worn else "display"
        cue_name = ""
        cue_at = None
        if opt.get("product_id") != d["product_id"]:
            raise ValueError("Sản phẩm trong cảnh không khớp bản chỉ dẫn.")
        if worn:
            achieved.add("wear")
            if shot.interaction:
                action = scheduled_action(shot,start,end,speech,tone)
                if start <= action.contact < end:
                    acts.append("collar" if shot.interaction=="neckline" else "touch")
                    times[acts[0]] = action.contact
                    achieved.add("touch")
        elif is_wrap(item):
            interaction = "grip"
            acts.append("grip")
            if host and bool(item.get("left")) != (support=="left"):
                raise ValueError("Điện thoại đổi tay ngoài thời điểm chuyển máy.")
            command = item.get("event", {})
            at = command.get("anchor")
            if at is not None and start<=at<end:
                op = command["action"]
                if (op=="ear") != host:
                    raise ValueError("Sai góc quay cho thao tác điện thoại.")
                acts.append(op)
                times[op] = at
                if op=="transfer":
                    support = "left"
                elif op in ("point", "touch", "swipe"):
                    cue_name, cue_at = "screen_touch", at+.08
            if shot.pickup:
                achieved.add("closeup")
                if "lift" in wanted(d):
                    acts.append("lift")
                    times["lift"] = start + (end-start)*item["phases"]["lift"]
                if not item.get("no_rotate") and not command:
                    acts.append("turn")
        elif shot.pickup:
            interaction = "pickup"
            phases = item["phases"]
            steps = [("grip", "contact"), ("lift", "lift"), ("place", "release")]
            if not item.get("no_rotate"):
                steps.insert(2, ("turn", "rotate"))
            for name, key in steps:
                acts.append(name)
                times[name] = start+(end-start)*phases[key]
            # The object settles just before the grip opens.
            cue_name, cue_at = "set_down", times["place"]-.008*(end-start)
            achieved.add("closeup")
        elif shot.gesture == 14:
            interaction = "palm"
            acts.append("grip")
        elif shot.portrait=="minh":
            reach = everyday.Reach.for_speech(speech.words,start,end,captions=speech.captions)
            reach = minh_reach(shot,reach,start,end,i)
            if reach.take(i, cuts[1]) == "photo":
                acts.append("point")
                times["point"] = start+reach.start+.395*reach.span
        body = "present" if host else "insert"
        for event in events:
            at = event.get("at", event.get("start", -1))
            if not start<=at<end:
                continue
            if event["intent"] == "show_shirt":
                body = "turn"
                achieved.add("turn")
            if event["intent"] in ("observe","look_camera"):
                times[event["intent"]] = at
                achieved.add(event["intent"])
        if angle in ("worn_detail","detail","photo"):
            achieved.add("closeup")
        achieved.update(acts)
        if "turn" in deny and body=="turn":
            raise ValueError("Chưa thể khóa góc xoay theo yêu cầu.")
        first = i==0
        motion = "reframe" if opt.get("lens_moves") else "fixed" if shot.pickup else "studio"
        transition = ("start" if first else "continuous" if worn else
                      "dissolve" if _dissolve(shots[i-1],shot) else "cut")
        words = " ".join(word for a,b,word in speech.words or speech.captions if start<=(a+b)/2<end)
        audible = bool(d.get("sound_effects") and cue_at is not None and start<=cue_at<end)
        row = dict(scene_id=i+1, start_time=round(float(start),4), end_time=round(float(end),4),
                   actor="minh" if male else "linh", dialogue=words,
                   facial_expression=tone if host else "offscreen", body_pose=body,
                   hand_actions=acts, product_interaction=interaction, camera_angle=angle,
                   camera_motion=motion, lighting="source", sound_cue=cue_name if audible else "",
                   transition=transition, product_id=d["product_id"],
                   action_times={k:round(float(t),4) for k,t in times.items()})
        if is_wrap(item):
            row["support_after"] = support
        if audible:
            row["sound_time"] = round(float(cue_at),4)
        rows.append(row)
    if achieved & deny or ("none" in wanted(d) and achieved & {"wear","grip","touch","point"}):
        raise ValueError("Kế hoạch có thao tác bị cấm. Hãy đổi chỉ dẫn hoặc chọn chế độ không tương tác.")
    if "wear" in wanted(d) and not all(r["product_interaction"]=="wear" for r in rows):
        raise ValueError("Không tạo được cảnh mặc thử từ ảnh đã cung cấp.")
    missing = wanted(d) - achieved - {"none"}
    if missing:
        notices.append("Bộ dựng chưa thực hiện được các yêu cầu " + ", ".join(sorted(missing)) +
                       ". Kiểm tra ảnh, góc chụp và thời lượng lời đọc.")
    for key, actions in d.get("scene_actions", {}).items():
        index = int(key)-1
        if not 0<=index<len(rows):
            notices.append(f"Thời lượng thực tế không có cảnh {key}.")
            continue
        row = rows[index]
        actual = set(row["hand_actions"]) | set(row["action_times"]) | {row["body_pose"], row["product_interaction"]}
        if row["camera_angle"] in ("worn_detail","photo","detail","pickup"):
            actual.add("closeup")
        if set(actions)-actual:
            notices.append(f"Cảnh {key} chưa đáp ứng đủ yêu cầu. Xem lại các thao tác và góc quay đã chọn.")
    return rows

def gaze(shots, cuts, time, bearing, focus, target, down, events, hold):
    """Eyes acquire a visible subject first. Delay the head and release to rest."""
    used = set()
    for shot, start, end in zip(shots, cuts, cuts[1:]):
        if shot.pickup or not shot.mouth[2] or end-start < 1.12:
            continue
        opt = shot.direction
        grip = shot.grasp or {}
        if grip.get("event", {}).get("action") == "ear" or shot.interaction:
            continue
        for action in ("observe", "look_camera"):
            if action in used or action not in opt["requested"]:
                continue
            if action == "observe":
                # No synthetic glance at an invisible patch behind the face.
                if opt.get("wardrobe") and opt["wardrobe"] not in ("top", "collared"):
                    continue
                side = (.56 if grip.get("left") else -.46) if grip else .07
                vertical = .45 if grip else .82
            else:
                side = vertical = 0.
            at = start + min(.85, (end-start)*.38)
            until = min(end-.48, at+.53)
            eye = hold(time, at-.30, at-.14, until, until+.30)
            head = hold(time, at-.18, at+.10, until+.12, until+.48)
            bearing[:] += (side-bearing)*eye
            focus[:] += (vertical-focus)*eye
            target[:] += (side*.70-target)*head
            down[:] += (vertical*.69-down)*head
            events.append(dict(intent=action, at=round(at,3)))
            used.add(action)
            break


def add_contacts(path, speech, rows):
    """Mix only verified impacts into mono PCM, leaving alignment data intact.

    The voice has already been normalized and mixed. These very short noise
    transients are made from a fixed seed so resumed audio is sample-identical.
    """
    import wave
    import numpy as np
    cues = [row for row in rows if row.get("sound_cue")]
    if not cues:
        return
    with wave.open(str(path), "rb") as stream:
        params = stream.getparams()
        if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, speech.rate):
            raise ValueError("Bản trộn không khớp giọng đọc.")
        pcm = np.frombuffer(stream.readframes(params.nframes), dtype="<i2").copy()
    for row in cues:
        screen = row["sound_cue"] == "screen_touch"
        start = round(speech.rate*row["sound_time"])
        stop = min(len(pcm), round(speech.rate*row["end_time"]),
                   start+round(speech.rate*(.038 if screen else .11)))
        if not 0 <= start < stop:
            raise ValueError("Mốc âm thanh vượt ngoài động tác.")
        noise = np.random.default_rng(row["scene_id"]).normal(size=stop-start)
        t = np.arange(len(noise))/speech.rate
        width = min(len(noise), max(1, int(speech.rate*(.00023 if screen else .0025))))
        burst = np.convolve(noise, np.ones(width), mode="same")
        burst *= np.minimum(t/.0015, 1.)*np.exp(-t*(173. if screen else 62.))
        voice = speech.samples[start:stop].astype(float)
        duck = 1./(1.+32.*np.sqrt(np.mean(voice*voice)))
        sound = burst*(.04 if screen else .07)*duck/max(1e-6, abs(burst).max())
        pcm[start:stop] = np.clip(pcm[start:stop]+sound*32767, -32000, 32000)
    with wave.open(str(path), "wb") as stream:
        stream.setparams(params)
        stream.writeframes(pcm.tobytes())
