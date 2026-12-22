"""One anonymous, randomly ordered A/B ballot per local invitation."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets

from flask import abort, jsonify, render_template, request, send_file


CRITERIA = {
    "movement": "Chuyển động nào tự nhiên hơn?",
    "expression": "Biểu cảm nào hợp lời nói hơn?",
    "interaction": "Tương tác với sản phẩm nào thuyết phục hơn?",
    "lips": "Khẩu hình nào khớp giọng nói hơn?",
    "review": "Video nào giống một buổi review thực tế hơn?",
}
CHOICES = {"A": "A", "tie": "Như nhau", "B": "B"}
ID = re.compile(r"[0-9a-f]{32}")


def folder(output):
    root = Path(output).resolve()
    path = root / ".blind"
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Thư mục phiếu không hợp lệ.")
    return path


def clip(output, key):
    if not isinstance(key, str) or not ID.fullmatch(key):
        raise ValueError("Mã video cần đúng 32 ký tự hex.")
    path = Path(output).resolve() / (key + ".mp4")
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError("Không tìm thấy video hoàn chỉnh trong output.")
    return path


def save_once(path, value):
    # Publish a complete file without overwriting another invitation or vote.
    temp = path.with_name(secrets.token_hex(16) + ".part")
    with temp.open("x", encoding="utf8") as stream:
        try:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except OSError:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            os.rename(temp, path)  # On Windows, an existing target fails.
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("Phiếu không hợp lệ.")
    value = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(value, dict):
        raise ValueError("Phiếu không hợp lệ.")
    return value


def invite(output, base, candidate):
    if base == candidate:
        raise ValueError("Hãy dùng hai video khác nhau.")
    for key in (base, candidate):
        clip(output, key)
    directory = folder(output)
    directory.mkdir(exist_ok=True)
    token = secrets.token_hex(16)
    save_once(directory / (token + ".json"),
              {"pair": [base, candidate], "swap": bool(secrets.randbelow(2))})
    return token


def order(directory, token):
    if not ID.fullmatch(token):
        raise ValueError("Mã phiếu không hợp lệ.")
    data = read(directory / (token + ".json"))
    pair = data.get("pair")
    if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
            or not all(isinstance(k, str) and ID.fullmatch(k) for k in pair)
            or type(data.get("swap")) is not bool):
        raise ValueError("Dữ liệu cặp video không hợp lệ.")
    return pair, data["swap"]


def valid(answers):
    return (set(answers) == set(CRITERIA) and
            all(isinstance(a, str) and a in CHOICES for a in answers.values()))


def summary(output, base, candidate):
    if base == candidate or not all(ID.fullmatch(k) for k in (base, candidate)):
        raise ValueError("Cần hai mã video khác nhau.")
    directory = folder(output)
    counts = {key: dict(base=0, tie=0, candidate=0) for key in CRITERIA}
    issued = votes = 0
    for path in directory.glob("*.json"):
        if not ID.fullmatch(path.stem):
            continue
        pair, swap = order(directory, path.stem)
        if pair != [base, candidate]:
            continue
        issued += 1
        ballot = directory / (path.stem + ".vote.json")
        if not ballot.is_file():
            continue
        answers = read(ballot)
        if not valid(answers):
            raise ValueError("Phát hiện phiếu không hợp lệ. Hãy kiểm tra thư mục .blind.")
        votes += 1
        labels = {"tie": "tie", "A": "candidate" if swap else "base",
                  "B": "base" if swap else "candidate"}
        for key, choice in answers.items():
            counts[key][labels[choice]] += 1
    return dict(issued=issued, votes=votes, criteria=counts)


def register(app, output):
    def resolve(token):
        try:
            directory = folder(output())
            pair, swap = order(directory, token)
            videos = [clip(output(), key) for key in pair]
            return directory / (token + ".vote.json"), videos[::-1] if swap else videos
        except (OSError, ValueError):
            abort(404)

    @app.after_request
    def blind_headers(response):
        if request.path == "/static/blind.js":
            response.content_type = "text/javascript; charset=utf-8"
        if request.path.startswith("/blind/"):
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers.pop("Last-Modified", None)
        return response

    @app.get("/blind/<token>")
    def blind_page(token):
        ballot, _ = resolve(token)
        return render_template("blind.html", token=token, voted=ballot.exists(),
                               criteria=CRITERIA, choices=CHOICES)

    @app.get("/blind/<token>/<letter>.mp4")
    def blind_video(token, letter):
        if letter not in ("A", "B"):
            abort(404)
        _, videos = resolve(token)
        return send_file(videos[letter == "B"], mimetype="video/mp4",
                         download_name=letter + ".mp4", etag=False, conditional=True)

    @app.post("/blind/<token>")
    def blind_vote(token):
        if request.headers.get("X-Linh-Studio") != "1":
            return jsonify(error="Hãy mở lại trang đánh giá trên máy."), 403
        ballot, _ = resolve(token)
        request.max_content_length = 1024
        if request.mimetype != "application/x-www-form-urlencoded":
            return jsonify(error="Vui lòng gửi phiếu từ trang đánh giá."), 415
        if not valid(request.form) or any(len(request.form.getlist(k)) != 1 for k in CRITERIA):
            return jsonify(error="Hãy chọn đúng một đánh giá cho mỗi câu."), 400
        try:
            save_once(ballot, request.form.to_dict())
        except FileExistsError:
            return jsonify(error="Phiếu này đã được ghi nhận."), 409
        except OSError:
            return jsonify(error="Chưa lưu được phiếu. Kiểm tra dung lượng ổ đĩa."), 500
        return jsonify(saved=True), 201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "output"
    try:
        if args.summary:
            print(json.dumps(summary(root, args.base, args.candidate), indent=2))
        else:
            if not 1 <= args.port <= 65535:
                parser.error("Cổng không hợp lệ.")
            code = invite(root, args.base, args.candidate)
            print(f"http://127.0.0.1:{args.port}/blind/{code}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
