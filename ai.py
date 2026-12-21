"""Linh Studio: local Vietnamese 3D product review generator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import threading
from uuid import uuid4
import webbrowser
import timed

from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from werkzeug.serving import make_server

from prepare_models import ROOT, check_local as prepare
from products import CATALOG, clean, make_review, read_image
from movie import render
from quality import PROFILES
from presentation import PLACEMENTS


app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=116*1024*1024, MAX_FORM_PARTS=26,
                  TRUSTED_HOSTS=["127.0.0.1", "localhost"])
app.json.ensure_ascii = False
OUTPUT = ROOT / "output"
SAMPLES = {"headphones", "cardigan"}
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")
capacity = threading.BoundedSemaphore(3)
jobs = {}
lock = threading.Lock()


def load_photos(files):
    if not 1 <= len(files) <= 5:
        raise ValueError("Hãy chọn từ 1 đến 5 ảnh của cùng một sản phẩm.")
    images = []
    for stream in files:
        data = stream.read(10*1024*1024+1)
        if len(data) > 10*1024*1024:
            raise ValueError("Mỗi ảnh chỉ được tối đa 10 MB.")
        images.append(read_image(data))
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
    return dict(quality=quality,highlight=form.get("highlight")!="0",faithful=form.get("faithful")!="0",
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
                    break


def produce(key, images, settings):
    path = OUTPUT / f"{key}.mp4"

    def progress(percent, message):
        update_job(key, state="working", progress=percent, message=message)

    try:
        progress(5, "Nhận diện sản phẩm và viết lời giới thiệu")
        title, lines, group = make_review(images, settings["name"], settings["notes"],
                                         settings["tone"], settings["script"],
                                         settings["group"], settings["sample"])
        timeline=settings.get("timeline")
        if timeline:
            lines=[c[2] for c in timeline.cues]
        script = "\n".join(lines)
        update_job(key, title=title, script=script)
        stage = {}
        def record_mode(mode):
            stage["presentation"] = mode
            update_job(key, presentation=mode)

        duration = render(images, title, lines, path, settings["tone"],
                          settings["captions"], settings["music"], progress,
                          group=group, sample=settings["sample"], delivery=settings["delivery"],
                          presentation=settings["presentation"], report=record_mode,
                          quality=settings["quality"],highlight=settings["highlight"],faithful=settings["faithful"],
                          timeline=timeline, audit=lambda results: stage.update(checks=results))
        stage["quality"] = settings["quality"]
        record = dict(**stage, id=key, title=title, script=script, duration=duration,
                      engine="local", delivery=settings["delivery"], group=group, sample=settings["sample"],
                      created=datetime.now().isoformat(timespec="seconds"))
        path.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        update_job(key, **record, state="done", progress=100, message="Đã tạo xong video")
    except Exception as exc:
        app.logger.exception("Render failed for %s", key)
        message = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else "Không thể dựng video. Hãy kiểm tra cửa sổ chạy ứng dụng."
        update_job(key, state="error", message=message)
    finally:
        capacity.release()


@app.after_request
def local_headers(response):
    # Windows may map .js to text/plain through the registry. Keep nosniff on.
    if request.path == "/static/app.js":
        response.content_type = "text/javascript; charset=utf-8"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    if request.path.startswith("/api/") or request.path in ("/", "/static/app.js", "/static/app.css"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Tệp quá lớn. Mỗi ảnh tối đa 10 MB, bản thu tối đa 64 MB."), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/create")
def create():
    if request.headers.get("X-Linh-Studio") != "1":
        abort(403)
    if not capacity.acquire(blocking=False):
        return jsonify(error="Đang có nhiều video chờ dựng. Hãy thử lại sau ít phút."), 429
    submitted = False
    try:
        settings = options(request.form)
        timeline=timed.inputs(request.files)
        if timeline:
            if settings["presentation"]=="minh":
                raise ValueError("Tệp SRT dùng với Linh ở chế độ nhiều góc hoặc quay liền cảnh.")
            mode="demo" if settings["presentation"]=="demo" else "flow"
            settings.update(timeline=timeline,presentation=mode,script="")
            if timeline.audio and "music" not in request.form:
                settings["music"]=False
        sample = request.form.get("sample")
        if sample in SAMPLES:
            with (ROOT / "static" / f"{sample}.png").open("rb") as stream:
                images = load_photos([stream])
        else:
            images = load_photos(request.files.getlist("images"))
        if settings["presentation"]=="flow" and len(images)!=1:
            raise ValueError("Quay liền cảnh cần đúng một ảnh sản phẩm.")
        key = uuid4().hex
        update_job(key, state="queued", progress=1, message="Đang chờ dựng video")
        pool.submit(produce, key, images, settings)
        submitted = True
        return jsonify(id=key), 202
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    finally:
        if not submitted:
            capacity.release()


@app.get("/api/job/<key>")
def status(key):
    with lock:
        job = jobs.get(key)
    if not job and re.fullmatch("[a-f0-9]{32}", key) and (OUTPUT / f"{key}.mp4").is_file():
        try:
            record = json.loads((OUTPUT / f"{key}.json").read_text(encoding="utf-8"))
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
                records.append(item)
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return jsonify(records)


@app.get("/media/<file>")
def media(file):
    if not re.fullmatch(r"[0-9a-f]{32}\.(?:mp4|jpg|srt)", file):
        abort(404)
    return send_from_directory(OUTPUT, file, conditional=True, as_attachment=file.endswith(".srt"))


def serve(port, open_browser, photos=None):
    url = f"http://127.0.0.1:{port}/"
    server = make_server("127.0.0.1", port, app, threaded=True)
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
    parser.add_argument("--try-on",dest="faithful",action="store_const",const="0",default="1")
    parser.add_argument("--plain-captions",dest="highlight",action="store_const",const="0",default="1")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    prepare()
    if args.render:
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
