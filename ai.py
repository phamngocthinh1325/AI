"""Linh Studio: local Vietnamese 3D product review generator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import hashlib
import logging
from logging.handlers import RotatingFileHandler
import subprocess
import time
from runtime_support import retry_io
from checkpoints import Journal, read
from blind_review import register as register_blind
from resources import memory, check_ram
import os
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from pathlib import Path
import re
import sys
import threading
from uuid import uuid4
import webbrowser
import timed
import chat_projects
from chat_providers import load_config, select_video
from studio_brief import finish

from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from werkzeug.serving import make_server

from prepare_models import ROOT, check_local as prepare
from products import CATALOG, clean, make_review, read_image
from movie import render
from quality import PROFILES
from presentation import PLACEMENTS


load_config(ROOT / ".env")
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=116*1024*1024, MAX_FORM_PARTS=26,
                  TRUSTED_HOSTS=["127.0.0.1", "localhost"])
app.json.ensure_ascii = False
OUTPUT = ROOT / "output"
register_blind(app,lambda: OUTPUT)
SAMPLES = {"headphones", "cardigan"}
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")
def job_limit():
    raw = os.environ.get("LINH_MAX_JOBS", "3")
    if raw not in ("1", "2", "3"):
        raise ValueError("LINH_MAX_JOBS cần bằng 1, 2 hoặc 3.")
    return int(raw)


capacity = threading.BoundedSemaphore(job_limit())
# Bound image decompression independently of the single render worker.
upload_slot = threading.BoundedSemaphore(1)
requests_by_token = {}
jobs = {}
lock = threading.Lock()


def load_photos(files):
    if not 1 <= len(files) <= 5:
        raise ValueError("Hãy chọn từ 1 đến 5 ảnh của cùng một sản phẩm.")
    images = []
    for index, stream in enumerate(files, 1):
        data = stream.read(10*1024*1024+1)
        if len(data) > 10*1024*1024:
            if hasattr(stream, "mimetype"):
                raise RequestEntityTooLarge(description=f"Ảnh {index} vượt giới hạn 10 MB.")
            raise ValueError(f"Ảnh {index} vượt giới hạn 10 MB.")
        if not data:
            raise ValueError(f"Ảnh {index} trống. Hãy chọn lại ảnh.")
        try:
            images.append(read_image(data, getattr(stream, "mimetype", None)))
        except ValueError as exc:
            raise ValueError(f"Ảnh {index}. {exc}") from exc
    return images


def options(form):
    quality = form.get("quality","standard")
    if quality not in PROFILES:
        raise ValueError("Cấu hình xuất video không hợp lệ.")
    tone = form.get("tone", "friendly")
    engine = form.get("engine", "local")
    group = form.get("group", "auto")
    presentation = form.get("presentation", "auto")
    if presentation not in PLACEMENTS:
        raise ValueError("Cách giới thiệu không hợp lệ.")
    if group != "auto" and group not in CATALOG:
        raise ValueError("Nhóm sản phẩm không hợp lệ.")
    if engine != "local":
        raise ValueError("Linh Studio chỉ dựng video bằng mô hình trên máy.")
    delivery = form.get("delivery", "natural")
    if delivery not in ("natural", "soft", "clear"):
        raise ValueError("Kiểu nói không hợp lệ.")
    if tone not in {"friendly", "elegant", "lively"}:
        raise ValueError("Phong cách không hợp lệ.")
    for key, limit in [("name", 50), ("notes", 240), ("script", 600)]:
        if len(form.get(key, "")) > limit:
            raise ValueError(f"Nội dung quá dài. Giới hạn là {limit} ký tự.")
    script = form.get("script", "").strip()
    if any(len(token) > 27 for token in (script + " " + form.get("notes", "") + " " + form.get("name", "")).split()):
        raise ValueError("Hãy tách các từ quá dài hoặc bỏ đường dẫn trong lời đọc.")
    sample = form.get("sample")
    if sample is not None and sample not in SAMPLES:
        raise ValueError("Ảnh mẫu không hợp lệ.")
    price = str(form.get("price", "")).strip()
    if price and not re.fullmatch(r"[1-9][0-9]{0,11}", price):
        raise ValueError("Giá cần từ 1 đến 12 chữ số, tính theo đồng, không dùng dấu phân cách.")
    target = form.get("target_seconds", "")
    if target not in ("", "15", "30"):
        raise ValueError("Hãy chọn độ dài tự động, 15 hoặc 30 giây.")
    from direction import parse
    motion=parse(form,presentation)
    try_on = (form.get("try_on","1") != "0" and not sample and presentation in ("auto","demo","flow")
              and (not motion or motion["interaction"] in ("auto","demonstrate")))
    return dict(try_on=try_on,motion=motion,price=price, seconds=int(target or 0), quality=quality,highlight=form.get("highlight")!="0",faithful=form.get("faithful")!="0",
                presentation=presentation, name=clean(form.get("name", ""), 50), notes=clean(form.get("notes", ""), 240),
                delivery=delivery, group=group, sample=sample,
                tone=tone, script=script, captions=form.get("captions") != "0",
                music=form.get("music") != "0")


def update_job(key, **changes):
    with lock:
        jobs[key] = {**jobs.get(key, {}), **changes}
        if len(jobs) > 64:
            for old in list(jobs):
                if jobs[old]["state"] in ("done", "error"):
                    del jobs[old]
                    if app.config.get("DURABLE"):
                        break
                    for token, (_, saved) in list(requests_by_token.items()):
                        if saved == old:
                            del requests_by_token[token]
                    break


def publish(path, record):
    # History readers see only complete JSON after all deliverables exist.
    if not record.get("checks", {}).get("frames") or not all(
            path.with_suffix(ext).is_file() and path.with_suffix(ext).stat().st_size
            for ext in (".mp4", ".jpg", ".srt")):
        raise RuntimeError("Thiếu video, ảnh bìa, phụ đề hoặc kết quả kiểm tra đầu ra.")
    partial = path.with_suffix(".json.part")
    try:
        partial.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        retry_io(lambda: partial.replace(path.with_suffix(".json")))
    finally:
        partial.unlink(missing_ok=True)


def job_error(exc):
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        return "Không đủ bộ nhớ. Hãy giảm số ảnh, rút ngắn lời đọc hoặc chọn Bản nháp."
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return "Quá thời gian xử lý. Hãy thử bản nháp hoặc chia ngắn lời thoại."
    if isinstance(exc, PermissionError):
        return "Không thể ghi video. Kiểm tra quyền ghi thư mục output và đóng tệp đang mở."
    if isinstance(exc, OSError):
        return "Không đọc hoặc ghi được tệp. Kiểm tra dung lượng đĩa, mô hình và FFmpeg."
    if isinstance(exc, (RuntimeError, ValueError)):
        return str(exc)
    return "Không thể dựng video. Hãy kiểm tra nhật ký trong thư mục output."


def produce(key, images, settings):
    path = OUTPUT / f"{key}.mp4"
    cp = lease = None
    published = False
    started = last_step = time.monotonic()
    previous = 0

    def progress(percent, message):
        nonlocal previous, last_step
        now = time.monotonic()
        # Cooperative limits at stage boundaries. Native calls cannot safely
        # be interrupted on a Python thread in the middle of GPU work.
        if previous and now - last_step > (300 if previous < 30 else 240):
            raise TimeoutError("stage deadline")
        if percent != previous and (percent < 30 or percent >= 93 or percent % 10 == 0):
            app.logger.info("Job %s %s%% %s", key, percent, message)
        previous, last_step = percent, now
        update_job(key, state="working", progress=percent, message=message)

    try:
        if app.config.get("DURABLE"):
            cp = Journal(OUTPUT,key)
            if not cp.state.exists() and images:
                cp.begin(images,settings)
            lease=cp.claim()
            images,settings=cp.open()
        progress(5, "Nhận diện sản phẩm và viết lời giới thiệu")
        timeline = settings.get("timeline")
        def script_stage():
            title, lines, group = make_review(images,settings["name"],settings["notes"],
                                              settings["tone"],settings["script"],
                                              settings["group"],settings["sample"],
                                              price="" if timeline else settings["price"],
                                              seconds=0 if timeline else settings["seconds"],
                                              try_on=settings.get("try_on",False))
            if timeline:
                lines=[c[2] for c in timeline.cues]
            return title,lines,group
        title,lines,group=cp.script(script_stage) if cp else script_stage()
        script = "\n".join(lines)
        update_job(key, title=title, script=script)
        stage = {}
        def record_mode(mode):
            stage["presentation"] = mode
            update_job(key, presentation=mode)

        if settings.get("brief"):
            update_job(key, brief=dict(settings["brief"],script=script,product_name=title))
        def preview(rows, length):
            from studio_brief import validate
            current=validate(dict(settings["brief"],product_name=title,script=script,scenes=rows,
                                  duration=length,transitions=[s["transition"] for s in rows],phase="planned"))
            update_job(key,brief=current,message="Đã căn lời thoại và chia cảnh")

        def audit_result(results):
            # movie invokes the audit before copying artifacts out of the journal.
            if settings.get("brief"):
                finish(settings["brief"],title,script,results["frames"]/results["fps"],results)
            stage.update(checks=results)

        engine = select_video(render)
        duration = engine.generate(images, title, lines, path, settings["tone"],
                          settings["captions"], settings["music"], progress,
                          group=group, sample=settings["sample"], delivery=settings["delivery"],
                          presentation=settings["presentation"], report=record_mode,
                          quality=settings["quality"],highlight=settings["highlight"],faithful=settings["faithful"],
                          try_on=settings.get("try_on",False), timeline=timeline, journal=cp, motion_options=settings.get("motion"), audit=audit_result,
                          **({'preview':preview} if settings.get('brief') else {}))
        stage["quality"] = settings["quality"]
        if cp:
            stage["checkpoint"]=cp.report()
            stage["product_id"]=cp.meta["product_id"]
        if not settings["name"] and not settings["sample"] and title == "Sản phẩm" and "checks" in stage:
            stage["checks"]["warnings"].append(
                "Chưa nhận diện chắc chắn. Hãy điền tên và chọn nhóm sản phẩm để lời đọc cụ thể hơn.")
        record = dict(**stage, id=key, title=title, script=script, duration=duration,
                      engine="local", delivery=settings["delivery"], group=group, sample=settings["sample"],
                      created=datetime.now().isoformat(timespec="seconds"))
        if settings.get("brief"):
            record["brief"]=finish(settings["brief"],title,script,duration,stage["checks"])
            record["product_id"]=record["brief"]["product_id"]
        stored = record
        if cp and cp.meta.get("token_hash"):
            stored = dict(record, _request=[cp.meta["token_hash"], cp.meta["digest"]])
        publish(path, stored)
        published = True
        app.logger.info("Completed %s in %.1fs", key, time.monotonic()-started)
        update_job(key, **record, state="done", progress=100, message="Đã tạo xong video")
    except Exception as exc:
        app.logger.exception("Render failed for %s", key)
        recoverable=bool(cp and lease and cp.state.exists() and cp.meta)
        if recoverable:
            try:
                cp.save(state="paused",error=job_error(exc))
            except OSError:
                app.logger.exception("Could not record pause %s", key)
        update_job(key, state="error", recoverable=recoverable, message=job_error(exc))
    finally:
        if lease:
            lease.close()
        capacity.release()
        if published and cp:
            try:
                cp.clear()
            except OSError:
                app.logger.warning("Checkpoint cleanup pending %s",key)


@app.after_request
def local_headers(response):
    # Windows may map .js to text/plain through the registry. Keep nosniff on.
    if request.path in ("/static/app.js","/static/chat.js"):
        response.content_type = "text/javascript; charset=utf-8"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    if request.path.startswith("/api/") or request.path in ("/", "/static/app.js", "/static/app.css","/chat","/static/chat.js","/static/chat.css"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def too_large(exc):
    text = exc.description if exc.description.startswith("Ảnh ") else "Tệp quá lớn. Mỗi ảnh tối đa 10 MB, bản thu tối đa 64 MB."
    return jsonify(error=text), 413


@app.get("/")
def index():
    return render_template("index.html", recovery=paused_jobs())


def upload_digest():
    # Multipart boundaries vary on retries. Compare fields and file bytes instead.
    digest = hashlib.sha256()
    def field(value):
        digest.update(json.dumps(value, ensure_ascii=True).encode() + b"\n")

    field(sorted(request.form.items(multi=True)))
    for name in sorted(request.files):
        for part in request.files.getlist(name):
            content = hashlib.sha256()
            for chunk in iter(lambda: part.stream.read(262144), b""):
                content.update(chunk)
            part.stream.seek(0)
            field((name, part.filename, part.mimetype, content.hexdigest()))
    return digest.digest()


def enqueue_job(settings, images, token, digest):
    # create() serializes the lookup and reservation, including during pool.submit.
    if memory().get("available_mb",2000)<1100:
        with lock:
            if any(j["state"] in ("queued","working") for j in jobs.values()):
                return jsonify(error="Đang thiếu RAM. Hãy chờ video hiện tại hoàn tất."), 429
    if not capacity.acquire(blocking=False):
        return jsonify(error="Hàng đợi đã đầy. Hãy thử lại sau khi một video hoàn tất."), 429
    key = uuid4().hex
    cp=None
    image_count=len(images)
    try:
        if app.config.get("DURABLE"):
            cp=Journal(OUTPUT,key)
            cp.begin(images,settings,token,digest)
            images=settings=None
        update_job(key, state="queued", progress=1, message="Đã nhận ảnh, đang chờ dựng video")
        if token:
            with lock:
                requests_by_token[hashlib.sha256(token.encode()).hexdigest()] = digest, key
        pool.submit(produce, key, images, settings)
    except Exception:
        with lock:
            jobs.pop(key, None)
            requests_by_token.pop(hashlib.sha256(token.encode()).hexdigest(), None)
        capacity.release()
        if cp:
            cp.clear()
        app.logger.exception("Could not enqueue %s", key)
        return jsonify(error="Không thể đưa video vào hàng đợi. Hãy thử lại."), 503
    app.logger.info("Queued %s (%d images)", key, image_count)
    return jsonify(id=key), 202


@app.post("/api/create")
def create():
    if request.headers.get("X-Linh-Studio") != "1":
        return jsonify(error="Hãy mở lại trang Linh Studio trên máy để tải ảnh."), 403
    token = request.headers.get("Idempotency-Key", "")
    if token and not re.fullmatch(r"[A-Za-z0-9_-]{8,96}", token):
        return jsonify(error="Mã lượt gửi không hợp lệ."), 400
    if request.mimetype not in ("multipart/form-data", "application/x-www-form-urlencoded", ""):
        return jsonify(error="Dùng multipart/form-data với trường ảnh images."), 415
    if not upload_slot.acquire(timeout=3):
        return jsonify(error="Máy đang xử lý ảnh khác. Hãy thử lại sau vài giây."), 429
    try:
        check_ram()
        settings = options(request.form)
        files = request.files
        if set(files) - {"images", "srt", "voice"}:
            raise ValueError("Hãy gửi ảnh ở trường images, phụ đề ở srt và bản thu ở voice.")
        if any(len(files.getlist(k)) > 1 for k in ("srt", "voice")):
            raise ValueError("Chỉ dùng một tệp SRT và một bản thu cho mỗi video.")
        sample = settings["sample"]
        if sample and "images" in files:
            raise ValueError("Hãy chọn ảnh tải lên hoặc ảnh mẫu cho một lượt dựng.")
        digest = upload_digest() if token else None
        if token:
            with lock:
                previous = requests_by_token.get(hashlib.sha256(token.encode()).hexdigest())
            if previous:
                if previous[0] != digest:
                    return jsonify(error="Mã lượt gửi đã dùng cho nội dung khác. Hãy tạo lượt mới."), 409
                return jsonify(id=previous[1]), 202
        timeline = timed.inputs(files)
        if timeline:
            if settings["presentation"] == "minh":
                raise ValueError("Tệp SRT dùng với Linh ở chế độ nhiều góc hoặc quay liền cảnh.")
            mode = "demo" if settings["presentation"] == "demo" else "flow"
            settings.update(timeline=timeline, presentation=mode, script="")
            if timeline.audio and "music" not in request.form:
                settings["music"] = False
        if sample:
            with (ROOT / "static" / f"{sample}.png").open("rb") as stream:
                images = load_photos([stream])
        else:
            images = load_photos(files.getlist("images"))
        if settings["presentation"] == "flow" and len(images) != 1:
            raise ValueError("Quay liền cảnh cần đúng một ảnh sản phẩm.")
        return enqueue_job(settings, images, token, digest)
    except RequestEntityTooLarge as exc:
        return too_large(exc)
    except BadRequest:
        return jsonify(error="Tải lên chưa hoàn tất. Hãy chọn lại tệp và thử lại."), 400
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except MemoryError:
        return jsonify(error="Không đủ bộ nhớ để đọc ảnh. Hãy giảm kích thước hoặc số ảnh."), 507
    except OSError:
        app.logger.exception("Upload storage failure")
        return jsonify(error="Không đọc được tệp. Kiểm tra dung lượng ổ đĩa và quyền thư mục tạm."), 500
    except Exception:
        app.logger.exception("Upload processing failed")
        return jsonify(error="Lỗi xử lý ảnh trên máy. Hãy thử lại hoặc đổi ảnh."), 500
    finally:
        upload_slot.release()


def paused_jobs():
    result=[]
    for state in (OUTPUT/".resume").glob("*/job.json"):
        key=state.parent.name
        if not re.fullmatch("[0-9a-f]{32}",key):
            continue
        with lock:
            if jobs.get(key,{}).get("state") in ("queued","working","done"):
                continue
        try:
            item=read(state)
            if item["id"]!=key or (OUTPUT/f"{key}.json").exists():
                continue
            result.append(dict(id=key,started=item["started"],progress=item["progress"],
                               frames=sum(b["frames"] for b in item["blocks"]),
                               error=item.get("error",""),product_id=item["product_id"]))
        except (OSError,ValueError,TypeError,KeyError):
            app.logger.warning("Invalid recovery record %s",key)
    return result


def restore_queue():
    app.config["DURABLE"]=True
    # Restore the request fingerprint even across a successful publish and
    # restart, without returning private deduplication data via history/status.
    for path in OUTPUT.glob("*.json"):
        if not re.fullmatch("[0-9a-f]{32}",path.stem):
            continue
        try:
            record=read(path)
            if record["id"]!=path.stem or not all(
                    path.with_suffix(ext).is_file() for ext in (".mp4",".jpg",".srt")):
                continue
            if "_request" in record:
                token,digest=record["_request"]
                requests_by_token[token]=(bytes.fromhex(digest),path.stem)
            cp=Journal(OUTPUT,path.stem)
            if cp.state.exists():
                with cp.claim():
                    pass
                cp.clear()
        except (OSError,RuntimeError,TypeError,KeyError,ValueError):
            app.logger.warning("Could not restore published job %s",path.stem)
    for row in paused_jobs():
        key=row["id"]
        try:
            cp=Journal(OUTPUT,key)
            info=read(cp.state)
            if info.get("state")=="cancelled":
                cp.cancel()
                continue
            update_job(key,state="paused",progress=row["progress"],recoverable=True,
                       message="Đã tìm thấy lượt dựng bị gián đoạn.")
            if info.get("token_hash"):
                requests_by_token[info["token_hash"]]=(bytes.fromhex(info["digest"]),key)
        except (OSError,RuntimeError,ValueError,TypeError,KeyError):
            app.logger.warning("Could not load recovery for %s",key)


@app.get("/api/recovery")
def recovery():
    return jsonify(paused_jobs())


@app.post("/api/recovery/<key>")
def recover(key):
    if request.headers.get("X-Linh-Studio")!="1":
        return jsonify(error="Hãy mở lại Linh Studio."),403
    if not re.fullmatch("[a-f0-9]{32}",key):
        return jsonify(error="Mã video không hợp lệ."),400
    action=request.form.get("action")
    if action not in ("resume","cancel"):
        return jsonify(error="Chọn tiếp tục hoặc hủy."),400
    with upload_slot:
        with lock:
            if jobs.get(key,{}).get("state") in ("queued","working"):
                if action=="resume":
                    return jsonify(id=key),202
                return jsonify(error="Video đang dựng."),409
        cp=Journal(OUTPUT,key)
        if not cp.state.exists() or (OUTPUT/f"{key}.json").exists():
            return jsonify(error="Không tìm thấy lượt đang dở."),404
        if action=="cancel":
            try:
                cp.cancel()
            except (OSError,RuntimeError,ValueError):
                return jsonify(error="Chưa dọn được dữ liệu. Hãy kiểm tra lượt dựng."),409
            with lock:
                jobs.pop(key,None)
                for token,(_,job_id) in list(requests_by_token.items()):
                    if job_id==key:
                        del requests_by_token[token]
            return jsonify(cancelled=True)
        try:
            if read(cp.state).get("state")=="cancelled":
                return jsonify(error="Lượt đã hủy. Hãy thử dọn dữ liệu bằng nút Hủy."),409
        except (OSError,ValueError):
            return jsonify(error="Không thể đọc mốc khôi phục."),409
        if not capacity.acquire(blocking=False):
            return jsonify(error="Hàng đợi đầy. Hãy thử lại sau."),429
        try:
            update_job(key,state="queued",message="Kiểm tra các đoạn đã lưu",progress=1)
            pool.submit(produce,key,None,None)
        except Exception:
            capacity.release()
            update_job(key,state="paused",recoverable=True,message="Chưa khởi động được bộ dựng.")
            return jsonify(error="Hãy thử lại."),503
        return jsonify(id=key),202


@app.get("/api/job/<key>")
def status(key):
    with lock:
        job = jobs.get(key)
    if job and job["state"] == "done" and not (OUTPUT / f"{key}.mp4").is_file():
        return jsonify(error="Video không còn trong thư mục output. Hãy tạo lại."), 404
    if not job and re.fullmatch("[a-f0-9]{32}", key) and (OUTPUT / f"{key}.mp4").is_file():
        try:
            record = json.loads((OUTPUT / f"{key}.json").read_text(encoding="utf-8"))
            record.pop("_request",None)
            if record["id"] == key:
                job = dict(record, state="done", progress=100)
        except (KeyError, TypeError, ValueError, OSError):
            pass
    if not job:
        return jsonify(error="Không tìm thấy lượt tạo này. Hãy kiểm tra thư viện."), 404
    return jsonify(job)


@app.get("/api/history")
def history():
    records = []
    for path in sorted(OUTPUT.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not re.fullmatch("[a-f0-9]{32}", path.stem) or not path.with_suffix(".mp4").is_file():
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if item["id"] == path.stem:
                item.pop("_request",None)
                records.append(item)
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return jsonify(records)


@app.get("/media/<file>")
def media(file):
    if not re.fullmatch(r"[0-9a-f]{32}\.(?:mp4|jpg|srt)", file):
        abort(404)
    return send_from_directory(OUTPUT, file, conditional=True, as_attachment=file.endswith(".srt"))


chat_projects.register(sys.modules[__name__])


def serve(port, open_browser, photos=None):
    url = f"http://127.0.0.1:{port}/"
    server = make_server("127.0.0.1", port, app, threaded=True)
    restore_queue()
    print(f"Linh Studio  {url}", flush=True)
    try:
        if photos:
            key = uuid4().hex
            capacity.acquire()
            update_job(key, state="queued", progress=1, message="Đang chờ dựng video")
            pool.submit(produce, key, photos, options({}))
            url += "#job=" + key
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pool.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Linh Studio")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--render", type=Path, nargs="+", metavar="PHOTO")
    parser.add_argument("--name", default="")
    parser.add_argument("--notes", default="")
    parser.add_argument("--group", choices=["auto", *CATALOG], default="auto")
    parser.add_argument("--presentation", choices=sorted(PLACEMENTS), default="auto")
    parser.add_argument("--delivery", choices=("natural", "soft", "clear"), default="natural")
    parser.add_argument("--tone", choices=("friendly", "lively", "elegant"), default="friendly")
    parser.add_argument("--quality",choices=tuple(PROFILES),default="standard")
    parser.add_argument("--no-try-on",dest="try_on",action="store_const",const="0",default="1")
    parser.add_argument("--try-on",dest="faithful",action="store_const",const="0",default="1")
    parser.add_argument("--plain-captions",dest="highlight",action="store_const",const="0",default="1")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    handler = RotatingFileHandler(OUTPUT / "studio.log", maxBytes=1_000_000, backupCount=2,
                                  encoding="utf-8", delay=True)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    if app.logger.name != "ai":
        logging.getLogger("ai.runtime").addHandler(handler)
    app.logger.addHandler(handler)
    app.logger.setLevel(logging.INFO)
    prepare()
    if args.render:
        app.config["DURABLE"]=True
        from contextlib import ExitStack
        with ExitStack() as stack:
            images = load_photos([stack.enter_context(p.open("rb")) for p in args.render])
        key = uuid4().hex
        capacity.acquire()
        produce(key, images, options(vars(args)))
        if jobs[key]["state"] == "error":
            sys.exit(jobs[key]["message"])
        for warning in jobs[key]["checks"]["warnings"]:
            print(warning)
        print(OUTPUT / f"{key}.mp4")
        return
    serve(args.port, not args.no_browser)


if __name__ == "__main__":
    main()
