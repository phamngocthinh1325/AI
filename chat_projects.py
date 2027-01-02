"""Local chat projects share Studio's upload guard, queue, journal and publication."""
import copy
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import threading
from uuid import uuid4

from flask import abort, jsonify, request, render_template, send_file
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

import timed
from checkpoints import atomic, checksum, read, write
from chat_director import interpret
from chat_providers import assist, provider
from resources import check_ram
from studio_brief import brief


def now():
    return datetime.now().isoformat(timespec="microseconds")


def digest(raw):
    return sha256(raw).hexdigest()


def put(root, data, suffix):
    filename=digest(data)+suffix
    path=root/filename
    if not path.exists():
        atomic(path,lambda f:f.write(data))
    return filename


def asset(root, name):
    if not re.fullmatch(r"[0-9a-f]{64}\.(?:png|audio)",name):
        raise ValueError("Mã tệp dự án không hợp lệ.")
    path=root/name
    if not path.is_file() or checksum(path)!=path.stem:
        raise ValueError("Tệp dự án bị hỏng hoặc thiếu. Hãy gửi lại.")
    return path


def store_image(root, image):
    stream=BytesIO()
    if "product_alpha" in image.info:
        image=image.copy()
        image.putalpha(image.info.pop("product_alpha"))
    image.save(stream,"PNG",compress_level=2)
    return put(root,stream.getvalue(),".png")


def job_state(studio, key):
    if not key or not re.fullmatch("[a-f0-9]{32}",key):
        return None
    with studio.lock:
        state=dict(studio.jobs.get(key,{}))
    if state and state.get("state")!="done":
        return dict(state,id=key)
    path=studio.OUTPUT/(key+".json")
    if path.is_file() and path.with_suffix(".mp4").is_file():
        record=read(path)
        record.pop("_request",None)
        return dict(record,state="done",progress=100,message="Đã tạo xong video")
    for item in studio.paused_jobs():
        if item["id"]==key:
            return dict(item,state="paused",recoverable=True,message=item["error"] or "Lượt dựng đã tạm dừng.")
    return dict(id=key,state="error",message="Không tìm thấy lượt dựng hoặc tệp đầu ra.")


def current(studio,p):
    return job_state(studio,p["versions"][-1]) if p["versions"] else None


def public(studio,p):
    data={k:p[k] for k in ("id","title","updated","messages","versions","quality","pending")}
    for field in ("images","references"):
        data[field]=[f"/api/chat/projects/{p['id']}/assets/{key}" for key in p[field]]
    job=current(studio,p)
    return dict(data,job=job,brief=(job or {}).get("brief") or p.get("brief"),
                provider="Ngoại tuyến" if provider()=="offline" else "LLM cục bộ")


def attachments(studio,root,p,files):
    if set(files)-{"images","references","voice","srt","script"}:
        raise ValueError("Loại tệp đính kèm không hợp lệ.")
    for k in ("script","srt","voice"):
        if len(files.getlist(k))>1:
            raise ValueError("Chỉ đính kèm một tệp cho mỗi loại lời đọc.")
    if "script" in files and ("srt" in files or "voice" in files):
        raise ValueError("Chọn kịch bản TXT hoặc SRT kèm giọng đọc.")
    script=""
    if "script" in files:
        f=files["script"]
        if Path(f.filename).suffix.lower()!=".txt":
            raise ValueError("Kịch bản cần là tệp TXT.")
        try:
            script=f.read(2500).decode("utf-8-sig").strip()
        except UnicodeError:
            raise ValueError("Hãy lưu kịch bản theo UTF-8.") from None
        if not script or "\0" in script or len(script)>600 or f.read(1):
            raise ValueError("Kịch bản TXT cần từ 1 đến 600 ký tự.")
    timeline=timed.inputs(files)
    if timeline:
        p["timeline"]=dict(cues=timeline.cues,suffix=timeline.suffix,
            audio=put(root,timeline.audio,".audio") if timeline.audio else "")
        script="\n".join(c[2] for c in timeline.cues)
    for k,maximum in (("images",5),("references",3)):
        if k in files:
            if len(files.getlist(k))>maximum:
                raise ValueError(f"Chỉ dùng tối đa {maximum} ảnh cho mục này.")
            p[k]=[store_image(root,img) for img in studio.load_photos(files.getlist(k))]
    return script


def recall(studio,p):
    previous=copy.deepcopy(p.get("direction",{}))
    last=current(studio,p)
    if previous:
        previous["pending"]=p["pending"]
        if last and last["state"]=="done" and not p["pending"] and p.get("brief",{}).get("product_id")==last["brief"]["product_id"]:
            previous["form"]["script"]=last["script"]
            previous["scenes"]=last["brief"]["scenes"]
            if not previous["form"].get("name"):
                previous["form"]["name"]=last["title"]
    return previous,last


def prepare(studio,p,root,d):
    f=d["form"]
    f["quality"]=p["quality"]
    saved=p.get("timeline")
    if saved and f.get("script")!="\n".join(c[2] for c in saved["cues"]):
        raise ValueError("Lời đọc đã đổi. Hãy gửi SRT mới hoặc dùng kịch bản TXT thay bản thu.")
    cfg=studio.options(dict(f,script="" if saved else f.get("script","")))
    if saved:
        if cfg["presentation"]=="minh":
            raise ValueError("SRT và bản thu chỉ dùng được với Linh.")
        voice=asset(root,saved["audio"]).read_bytes() if saved["audio"] else None
        cfg["timeline"]=timed.Timeline(tuple(saved["cues"]),voice,saved["suffix"])
        if voice and f.get("delivery") in ("soft","clear"):
            raise ValueError("Đang dùng bản thu gốc. Để đổi giọng Piper, hãy gửi lại SRT không kèm bản thu.")
        if voice and "music" not in f:
            cfg["music"]=False
    product=digest("".join(p["images"]).encode())[:32]
    b=brief(p["id"],product,d,cfg)
    motion=cfg["motion"] or dict(mode="standard",style="natural",intensity="natural",interaction="auto")
    motion["director"]=dict(actions=b["actions"],negative_constraints=b["negative_constraints"],
                            scene_actions=d["scene_actions"],product_id=product,sound_effects=b["sound_effects"])
    cfg.update(brief=b,motion=motion)
    return cfg


def register(studio):
    app=studio.app
    # Bound lock count independently of project count. No lock during rendering.
    locks=[threading.Lock() for _ in range(64)]

    def folder(pid):
        if not re.fullmatch("[a-f0-9]{32}",pid):
            abort(404)
        return studio.OUTPUT/".chat"/pid

    def project(pid):
        path=folder(pid)/"project.json"
        if not path.is_file():
            abort(404)
        return read(path)

    def save(p):
        p["updated"]=now()
        write(folder(p["id"])/"project.json",p)

    def authorized():
        return request.headers.get("X-Linh-Studio")=="1"

    @app.get("/chat")
    def chat_page():
        return render_template("chat.html")

    @app.route("/api/chat/projects",methods=["GET","POST"])
    def chat_projects():
        if request.method=="GET":
            rows=[]
            for path in (studio.OUTPUT/".chat").glob("*/project.json"):
                try:
                    p=read(path)
                    rows.append({k:p[k] for k in ("id","title","updated")})
                except (KeyError,ValueError,OSError):
                    continue
            return jsonify(projects=sorted(rows,key=lambda p:p["updated"],reverse=True))
        if not authorized():
            abort(403)
        title=request.form.get("title","").strip()
        if len(title)>60:
            return jsonify(error="Tên dự án tối đa 60 ký tự."),400
        pid=uuid4().hex
        p=dict(id=pid,title=title or "Dự án mới",messages=[],versions=[],images=[],references=[],
               quality="standard",requests={},pending=False)
        folder(pid).mkdir(parents=True,exist_ok=False)
        save(p)
        return jsonify(public(studio,p)),201

    @app.get("/api/chat/projects/<pid>")
    def chat_project(pid):
        return jsonify(public(studio,project(pid)))

    @app.get("/api/chat/projects/<pid>/assets/<name>")
    def chat_asset(pid,name):
        p=project(pid)
        if name not in p["images"]+p["references"] or not name.endswith(".png"):
            abort(404)
        return send_file(asset(folder(pid),name),mimetype="image/png",conditional=True)

    @app.post("/api/chat/projects/<pid>/messages")
    def chat_message(pid):
        if not authorized():
            return jsonify(error="Hãy mở Linh Studio trên máy."),403
        root=folder(pid)
        token=request.headers.get("Idempotency-Key","")
        if not re.fullmatch("[A-Za-z0-9_-]{8,96}",token):
            return jsonify(error="Mã lượt gửi không hợp lệ."),400
        guard=locks[int(pid[:8],16)%len(locks)]
        if not guard.acquire(timeout=3):
            return jsonify(error="Đang xử lý tin nhắn khác. Thử gửi lại sau."),429
        try:
            p=project(pid)
            signature=studio.upload_digest()
            token="chat_"+digest((pid+":"+token).encode())
            if token in p["requests"]:
                if p["requests"][token]!=signature.hex():
                    return jsonify(error="Mã gửi đã được dùng với nội dung khác."),409
                return jsonify(public(studio,p))
            form=request.form
            msg=form.get("message","").strip()
            if len(msg)>4000 or "\0" in msg or (not msg and not request.files):
                raise ValueError("Nhập yêu cầu tối đa 4.000 ký tự hoặc đính kèm tệp.")
            if form.get("quality",p["quality"]) not in studio.PROFILES:
                raise ValueError("Chất lượng xuất không hợp lệ.")
            previous,last=recall(studio,p)
            original_images=p["images"]
            script=""
            if request.files:
                if not studio.upload_slot.acquire(timeout=3):
                    return jsonify(error="Đang xử lý ảnh khác, hãy thử lại."),429
                try:
                    check_ram()
                    script=attachments(studio,root,p,request.files)
                finally:
                    studio.upload_slot.release()
            if original_images and original_images!=p["images"]:
                # Never carry claims or motions over to an unrelated product.
                previous={}
                if "srt" not in request.files:
                    p.pop("timeline",None)
                p.pop("direction",None)
                p["pending"]=False
            if "script" in request.files:
                p.pop("timeline",None)
            if "name" in form and form["name"].strip():
                p["name"]=form["name"].strip()
            elif p["images"]!=original_images and original_images:
                p.pop("name",None)
            d=interpret(msg,previous,bool(p["images"]),script)
            if d["intent"]=="EDIT" and last and last["state"] in ("working","queued"):
                return jsonify(error="Hãy chờ phiên bản hiện tại dựng xong để chỉnh đúng lời và phân cảnh."),409
            intent=d["intent"]
            if p.get("name"):
                d["form"]["name"]=p["name"]
            assist(d,msg)
            answer=d["reply"]
            cfg=None
            if intent=="STATUS":
                answer=(f'{last.get("progress",0)}% · {last.get("message",last["state"])}' if last
                        else "Chưa có lượt dựng trong dự án này.")
            if intent=="HISTORY":
                answer=f'Dự án có {len(p["versions"])} lượt dựng. Chọn một phiên bản trong mục Video.'
            if intent in ("GENERATE","EDIT") and not d["blocked"]:
                p["quality"]=form.get("quality",p["quality"])
                p["pending"]=not bool(p["images"])
                if p["images"]:
                    cfg=prepare(studio,p,root,d)
                    p["brief"]=cfg["brief"]
                    answer=("Đã gửi phiên bản mới vào hàng đợi." if last else "Đã gửi video vào hàng đợi.")+" "+answer
                d.pop("scenes",None)
                p["direction"]=d
            if p["title"]=="Dự án mới":
                topic=p.get("name") or d["form"].get("name") or msg or "Video sản phẩm"
                p["title"]=topic if len(topic)<=48 else topic[:48].rsplit(" ",1)[0]+"…"
            p["messages"].extend([dict(role="user",text=msg or "Đã đính kèm tệp."),
                                  dict(role="assistant",text=answer.strip(),intent=intent)])
            p["requests"][token]=signature.hex()
            if cfg:
                if not studio.upload_slot.acquire(timeout=3):
                    return jsonify(error="Máy đang xử lý ảnh. Hãy thử lại."),429
                try:
                    # A crash between submit and save is resolved from the app's
                    # checkpoint-backed token index on retry.
                    with studio.lock:
                        existing=studio.requests_by_token.get(digest(token.encode()))
                    if existing:
                        if existing[0]!=signature:
                            return jsonify(error="Trùng mã lượt gửi."),409
                        key=existing[1]
                    else:
                        check_ram()
                        images=[studio.read_image(asset(root,name).read_bytes()) for name in p["images"]]
                        response,code=studio.enqueue_job(cfg,images,token,signature)
                        if code!=202:
                            return response,code
                        key=response.get_json()["id"]
                    p["versions"].append(key)
                finally:
                    studio.upload_slot.release()
            save(p)
            return jsonify(public(studio,p)),202 if cfg else 200
        except RequestEntityTooLarge:
            raise
        except (BadRequest,ValueError) as exc:
            return jsonify(error=str(exc)),400
        except (OSError,MemoryError,RuntimeError) as exc:
            return jsonify(error=studio.job_error(exc)),503
        finally:
            guard.release()
