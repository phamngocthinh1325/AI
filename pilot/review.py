"""Export a standalone review sheet for local pilot artifacts."""
import html
import json
from pathlib import Path
import argparse
import hashlib
import wave
from io import BytesIO

from pilot.vieneu_worker import RATE, clock

from PIL import Image


def _pcm(raw):
    with wave.open(BytesIO(raw), "rb") as audio:
        count = audio.getnframes()
        if audio.getparams()[:3] != (1, 2, RATE) or not 0 < count <= 20 * RATE:
            raise ValueError("Cần bản thu mono PCM 16 bit, 48 kHz, tối đa 20 giây.")
        samples = audio.readframes(count)
        if len(samples) != count * 2:
            raise ValueError("Tệp giọng đọc bị thiếu dữ liệu.")
        return samples


def validate_audio(folder):
    meta = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
    audio = (folder / "voice.wav").read_bytes()
    if hashlib.sha256(audio).hexdigest() != meta["sha256"]:
        raise ValueError("Không khớp bản thu trong bảng.")
    if len(meta["scenes"]) != 4:
        raise ValueError("Cần bốn cảnh thử.")
    full = _pcm(audio)
    cues = []
    start = 0
    for i, scene in enumerate(meta["scenes"], 1):
        clip = _pcm((folder / f"scene{i}.wav").read_bytes())
        frames = len(clip) // 2
        end = start + frames
        if (scene["id"] != i or scene["samples"] != frames or not 3 * RATE <= frames <= 5 * RATE
                or scene["start"] != start / RATE or scene["end"] != end / RATE
                or full[2 * start:2 * end] != clip):
            raise ValueError(f"Giọng hoặc mốc thời gian của cảnh {i} bị sai.")
        cues.append(f"{i}\n{clock(start)} --> {clock(end)}\n{scene['line']}\n\n")
        start = end
    if (meta["rate"] != RATE or 2 * start != len(full)
            or meta["duration"] != start / RATE or start < 15 * RATE):
        raise ValueError("Kiểm tra thời lượng bản thu.")
    if (folder / "voice.srt").read_text(encoding="utf-8-sig") != "".join(cues):
        raise ValueError("Phụ đề không khớp lời và mốc thời gian đã lưu.")
    return meta


def video_preview(folder, voice):
    """Show only a verified review copy for this particular recording and board."""
    draft = folder / "draft"
    if not draft.is_dir():
        return ""
    try:
        checks = json.loads((draft / "checks.json").read_text(encoding="utf-8"))
        selected = json.loads((draft / "selection.json").read_text(encoding="utf-8"))

        def digest(path):
            with path.open("rb") as source:
                return hashlib.file_digest(source, "sha256").hexdigest()

        if (checks["state"] not in ("draft_for_review", "needs_review")
                or digest(draft / "review.mp4") != checks["sha256"]
                or digest(draft / "review.srt") != digest(folder / "voice.srt")
                or digest(folder / "trial.json") != selected["trial_sha256"]
                or voice["sha256"] != selected["audio_sha256"]
                or len(selected["takes"]) != 4
                or any(t["reviewed"] is not True or t["approved_frame"] != digest(folder / f"{n}.png")
                       for n, t in enumerate(selected["takes"], 1))):
            raise ValueError("stale")
        notes = [f'Cảnh {n} · {t["note"]}' for n, t in enumerate(selected["takes"], 1) if t.get("note")]
        if checks.get("requested_audio") == "direct" and checks.get("actual_audio") == "voice-over":
            notes.insert(0, "Đã yêu cầu nói trực tiếp ở cảnh 1 và 4. Bản này dùng thuyết minh.")
        notices = "".join(f"<li>{html.escape(v)}</li>" for v in notes + checks["warnings"])
        widths = sorted({f"{int(w)} × {int(h)}" for w, h in checks["source_sizes"]})
        resolution = f'{int(checks["width"])} × {int(checks["height"])}'
        fps = int(checks["fps"])
    except (KeyError, TypeError, ValueError, OSError):
        return "<p>Chưa thể xác minh bản nháp hiện tại. Hãy kiểm tra lại ảnh, tiếng và tệp xuất.</p>"
    name = folder.name
    return (f'<div class="screening"><video controls playsinline preload="metadata" '
            f'poster="{name}/1.png" src="{name}/draft/review.mp4"></video><div>'
            '<div class="label">BẢN NHÁP &nbsp; / &nbsp; CHỜ XEM LẠI</div>'
            '<h3>Chuyển động và lời bình</h3>'
            f'<p>Wan tạo hình ở {", ".join(widths)}. Bản xem thử {resolution}, {fps} fps. '
            'Giọng đọc ngoài hình, chưa đồng bộ môi.</p>'
            f'<ul>{notices}</ul><p><a href="{name}/draft/review.mp4" download>Tải MP4</a>'
            f' &nbsp; · &nbsp; <a href="{name}/draft/review.srt" download>Tải SRT</a></p>'
            '</div></div>')


def content(folder, title):
    meta = validate_audio(folder)
    name = folder.name
    note = ("Kiểm tra tỷ lệ ngôi sao, phom áo và sự nhất quán của gương mặt."
            if name == "shirt" else
            "Chưa đạt. Chữ bên trong huy hiệu đỏ chưa khớp ảnh gốc. Đã dừng sau hai lần sửa cảnh 4. Ảnh mẫu CC0.")
    links = f'<a href="{name}/source.png">Ảnh gốc</a> · <a href="{name}/voice.srt" download>Phụ đề</a>'
    if name == 'shoes':
        links += ' · <a href="shoes/source.txt">Nguồn ảnh</a>'
    start = (f'<section><div class="label">{"01 / ÁO" if name == "shirt" else "02 / GIÀY MẪU"}'
             f' &nbsp; · &nbsp; {meta["duration"]:.2f} GIÂY &nbsp; · &nbsp; {html.escape(meta["voice"])}</div><h2>{title}</h2>'
             f'{video_preview(folder, meta)}<p>{note}</p><div class="tools"><audio controls preload="none" src="{name}/voice.wav"></audio>'
             f'<span>{links}</span></div><div class="grid">')
    data = []
    for index, scene in enumerate(meta["scenes"], 1):
        path = folder / f"{index}.png"
        with Image.open(path) as im:
            if im.width * 16 != im.height * 9:
                raise ValueError("Cần ảnh dọc 9:16.")
            im.verify()
        line = html.escape(scene["line"])
        data.append(f'<article><a href="{name}/{index}.png">'
                    f'<img src="{name}/{index}.png" alt="Cảnh {index}"></a>'
                    f'<small>0{index} &nbsp; / &nbsp; {scene["start"]:.2f} – {scene["end"]:.2f} s</small>'
                    f'<p>{line}</p><audio controls preload="none" src="{name}/scene{index}.wav"></audio>'
                    '</article>')
    return start + "".join(data) + "</div></section>"


HEADER = """<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file:; img-src 'self' file:; style-src 'unsafe-inline'">
<title>Linh Studio · Bảng duyệt ảnh</title>
<style>
*{box-sizing:border-box}body{background:#f4f2ed;color:#23231f;font:16px/1.5 "Segoe UI",sans-serif;max-width:1340px;margin:auto;padding:4vw}
h1,h2{font-family:Georgia,serif;font-weight:400;letter-spacing:-.03em;margin:12px 0 0;line-height:1.12}
h1{font-size:clamp(38px,5vw,70px)}h2{font-size:clamp(27px,3.4vw,46px)}
.label,small{font:600 13px/1.6 Consolas,monospace;color:#a63424;letter-spacing:.09em}
.tools,.voices{display:flex;flex-wrap:wrap;gap:16px;align-items:center;justify-content:space-between;margin:20px 0}
.voices label{flex:1 1 275px;font-weight:600}a{color:inherit;text-underline-offset:4px}
.screening{display:flex;gap:clamp(16px,4vw,48px);flex-wrap:wrap;align-items:center;margin:26px 0}
.screening video{width:min(100%,340px);aspect-ratio:9/16;border-radius:9px;background:#151515}
.screening div{flex:1 1 290px}.screening h3{font-size:24px;margin:8px 0}
.screening ul{padding-left:18px}.screening li{margin-bottom:.45em}
section{border-top:1px solid #c4c0b5;margin-top:38px;padding-top:26px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}
article{display:flex;flex-direction:column}article p{margin:7px 0 13px;flex:1}
img{width:100%;display:block;border-radius:9px;margin-bottom:12px}
audio{display:block;height:38px;max-width:100%;width:100%;margin-top:7px}.tools audio{width:min(480px,100%)}
@media(max-width:940px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:545px){.grid{grid-template-columns:1fr}body{padding:6vw}}
</style><main><div class="label">LINH STUDIO &nbsp; / &nbsp; THỬ NGHIỆM NGOẠI TUYẾN</div>
<h1>Duyệt ảnh và giọng đọc</h1>
<p>Ảnh do AI tạo. Nhấn vào ảnh để xem cỡ gốc. Nghe thử ba giọng bên dưới và chọn một giọng cho bản nháp.</p>
<div class="voices">
<label>Đoan Trang<audio controls preload="none" src="doan-trang.wav"></audio></label>
<label>Ngọc Trân<audio controls preload="none" src="ngoc-tran.wav"></audio></label>
<label>Kim Thanh<audio controls preload="none" src="kim-thanh.wav"></audio></label>
</div>"""


def export(root):
    page = (HEADER + content(root / "shirt", "Áo thun đỏ sao vàng")
            + content(root / "shoes", "Giày trắng cổ cao") + "</main></html>")
    (root / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pairs", type=Path, help="Thư mục có candidates.json để xem và chấm từng cặp")
    args = parser.parse_args()
    if args.pairs is not None:
        from pilot.ballot import export_pairs
        print(export_pairs(args.root, args.pairs), "cặp chờ chấm")
    else:
        export(args.root)
