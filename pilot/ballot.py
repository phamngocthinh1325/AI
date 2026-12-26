"""Build a local blind comparison. A preference never grants export approval."""
import hashlib
import html
import json
import secrets
import subprocess

from checkpoints import checksum, read
from pilot import retime
from pilot.draft import FPS, boundaries, reviewed_inputs, workspace
from pilot.candidates import KEY, VERSION


def make_pair(folder, pair, output):
    if output.exists():
        raise FileExistsError(output)
    inputs, filters = [], []
    n = pair[0]["scene_id"]
    for i,row in enumerate(pair):
        if not KEY.fullmatch(row["key"]) or row["state"] != "needs_review" or n != row["scene_id"]:
            raise ValueError("Chỉ so các lượt cùng cảnh chờ xem.")
        clip = folder.parent / "cache" / (row["key"]+".avi")
        meta = read(clip.with_suffix(".json"))
        cfg = meta["config"]
        if (clip.is_symlink() or clip.with_suffix(".json").is_symlink() or checksum(clip) != row["sha256"] or meta["sha256"] != row["sha256"]
                or cfg["refs"] != [checksum(folder/f"{n}.png")]
                or hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()!=row["key"]):
            raise ValueError("Tệp không còn khớp lần đo.")
        args = cfg["args"]
        expected = [int(args[args.index(k)+1]) for k in ("--fps","--video-frames","-W","-H")]
        if (meta.get("product_status") == "wrong_product" or cfg["stage"] != "motion"
                or expected != [row["fps"], row["count"], *row["size"]]):
            raise ValueError("Sai sản phẩm hoặc cấu hình cảnh.")
        retime.inspect(clip,row["count"],row["size"],row["fps"])
        inputs.extend(["-i",str(clip.resolve())])
        rate = retime.filter_chain(row["retime"]["method"],row["used"],row["target"],FPS)
        filters.append(f"[{i}:v]{rate},scale=378:672:force_original_aspect_ratio=increase:"
                       "out_color_matrix=bt709:out_range=tv,crop=378:672,setsar=1,"
                       f"format=yuv420p[v{i}]")
    filters.append("[v0][v1]hstack,pad=756:720:0:48:color=0x172129,"
                   "drawtext=font=Arial:text='A':fontsize=25:x=20:y=10:fontcolor=white,"
                   "drawtext=font=Arial:text='B':fontsize=25:x=398:y=10:fontcolor=white,"
                   "drawtext=font=Arial:text='AI  /  PREVIEW':fontsize=16:x=w-tw-20:y=15:fontcolor=white[v]")
    with workspace(output.parent) as work:
        (work/"result").mkdir()
        dest = work/"result"/"review.mp4"
        wav = folder/f"scene{n}.wav"
        args = ["ffmpeg","-nostdin","-v","error","-n","-filter_complex_threads","1",*inputs,
                "-i",str(wav),"-filter_complex",";".join(filters),"-map","[v]","-map","2:a",
                "-r",str(FPS),"-c:v","libx264","-threads","2","-preset","veryfast","-crf","16",
                "-colorspace","bt709","-color_range","tv","-pix_fmt","yuv420p","-c:a","aac",
                "-b:a","160k","-ar","48000","-movflags","+faststart",str(dest)]
        result = subprocess.run(args,stderr=subprocess.PIPE,timeout=180)
        if result.returncode:
            raise RuntimeError(result.stderr[-600:].decode(errors="replace"))
        retime.inspect(dest,pair[0]["target"],(756,720),FPS,silent=False)
        dest.rename(output)


HEADER = """<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' file:">
<title>Linh Studio · Xem chuyển động</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1100px;background:#f5f4ef;color:#182931;padding:4vw;font:16px/1.55 Segoe UI,sans-serif}
header{border-bottom:1px solid #a9b3af;padding-bottom:26px}
small{font:600 13px Consolas,monospace;letter-spacing:.08em;color:#a33924}
h1,h2{font:normal clamp(31px,5vw,62px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:.4em 0}
h2{font:600 clamp(23px,2vw,29px)/1.28 "Segoe UI",sans-serif;letter-spacing:-.02em}p{max-width:720px}a{color:#005e55;text-underline-offset:4px}
article{display:flex;gap:4%;flex-wrap:wrap;align-items:center;border-bottom:1px solid #b8bfbb;padding:32px 0}
article>div{flex:1 1 290px}video{width:min(100%,510px);border-radius:8px;background:#172129}
button,label{cursor:pointer;font:inherit;display:inline-block;border:1px solid #64766d;border-radius:6px;padding:7px 14px;margin:5px 3px;background:white}
label:has(:checked),#save{background:#155950;color:white}input{accent-color:#155950}
details{padding:15px 0;border-top:1px solid #b8bfbb}summary{cursor:pointer;font-weight:600}
section{padding:20px 0}li{margin-bottom:12px}code{font-size:14px}#msg{display:block;color:#8e321f}
</style><main><header><small>LINH STUDIO &nbsp; / &nbsp; THỬ NGHIỆM NGOẠI TUYẾN</small>
<h1>Chuyển động nào tự nhiên hơn?</h1>
<p>Xem khi tắt tiếng để đánh giá hành động. Bật tiếng để so với câu nói. Hai bên dùng cùng ảnh đầu và lời bình, chưa khớp môi. Vị trí A và B được xáo riêng cho từng cặp.</p>
<p>Đây là video tạo bằng AI đang chờ xem. Chọn A, B, ngang nhau hoặc bỏ qua. Phiếu ẩn danh lưu trên máy để đánh giá và học cách xếp hạng khi có đủ dữ liệu. Phiếu không duyệt xuất video.</p>
</header>"""

SCRIPT = """
<script>
const ballotId=Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');
const groups=[...document.querySelectorAll('article')];
for (const row of groups){
 const v=row.querySelector('video');
 row.querySelector('button').onclick=()=>{
   v.playbackRate=v.playbackRate===1?0.5:1;
   row.querySelector('button').innerText=v.playbackRate===1?'Xem chậm 0,5×':'Tốc độ 1×';
 };
 v.onplay=()=>{for(const other of groups)if(other!==row)other.querySelector('video').pause()};
}
document.querySelector('#save').onclick=()=>{
 const votes=[];
 for(const row of groups){
   const choice=row.querySelector('input:checked');
   if(choice)votes.push({pair:row.dataset.keys.split(' '),choice:choice.value});
 }
 const msg=document.querySelector('#msg');
 if(!votes.length){msg.textContent='Chọn ít nhất một cặp trước khi lưu.';return;}
 const ticket={source:'viewer',table_sha256:document.querySelector('main').dataset.table,
               trial_sha256:document.querySelector('main').dataset.trial,
               ballot_id:ballotId,votes};
 const url=URL.createObjectURL(new Blob([JSON.stringify(ticket)],{type:'application/json'}));
 const link=document.createElement('a');link.href=url;link.download=ticket.ballot_id+'.ballot.json';link.click();
 setTimeout(()=>URL.revokeObjectURL(url),15000);
 msg.textContent='Đã yêu cầu lưu '+votes.length+' lựa chọn. Đặt tệp .ballot.json cạnh candidates.json. Chỉ giữ một bản cho mỗi lượt xem.';
};
</script></html>"""


def summary(table):
    lines = []
    for row in table["candidates"]:
        flags = " ".join(f'{item["start"]:.2f}–{item["end"]:.2f}s {item["reason"]}' for item in row["flags"])
        value = "loại" if row["score"] is None else f'{row["score"]:.1f}/100 · chờ xem'
        if row.get("hold"):
            value += " · tạm loại khỏi gợi ý"
        lines.append(f'<li>Cảnh {int(row["scene_id"])} · <code>{html.escape(row["key"][:10])}</code> · '
                     f'{value}<br>{html.escape(" ".join(row["reasons"])+" "+flags)}</li>')
    keys = " / ".join(k[:10] for k in table["suggested_keys"])
    return ("<details><summary>Kết quả đo và cảnh cần kiểm tra</summary>"
            "<p>Điểm theo quy tắc dựa trên vùng ảnh, độ nét và thời điểm chuyển động. "
            "Điểm không xác nhận khuôn mặt, ngón tay hay lực chạm. Các mốc dưới đây tính trên lịch dựng.</p>"
            f"<p>Gợi ý theo thứ tự cảnh &nbsp; <code>{html.escape(keys or 'Chưa có bộ hợp lệ')}</code></p>"
            "<ol>"+"".join(lines)+"</ol></details>")


def export_pairs(folder, root):
    folder, root = folder.resolve(), root.resolve()
    table_sha = checksum(root/"candidates.json")
    table = read(root/"candidates.json")
    selection = read(folder/"draft"/"selection.json")
    voice, clips = reviewed_inputs(folder, selection)
    cuts = boundaries(voice["scenes"])
    if (table["meter"]!=VERSION or checksum(folder/"trial.json")!=table["trial_sha256"]
            or voice["sha256"]!=table["audio_sha256"]):
        raise ValueError("Bảng kết quả không còn khớp đầu vào.")
    dest = root/"index.html"
    if dest.exists():
        raise FileExistsError(dest)
    page = HEADER.replace("<main>", f'<main data-table="{table_sha}" data-trial="{table["trial_sha256"]}">')
    count = 0
    for scene in voice["scenes"]:
        rows = [r for r in table["candidates"] if r["scene_id"]==scene["id"] and r["state"]=="needs_review"]
        i = scene["id"]-1
        for row in rows:
            original = selection["takes"][i]
            previous = row["key"] == original["key"]
            if (row["previous"] is not previous or any(type(row[k]) is not int for k in ("count","used","target"))
                    or row["used"] != (clips[i][1] if previous else row["count"])
                    or row["target"] != cuts[i+1]-cuts[i]
                    or row["image_sha256"] != original["approved_frame"]
                    or any(x["key"] == row["key"] or x["sha256"] == row["sha256"]
                           for x in selection.get("excluded", []))):
                raise ValueError("Giới hạn duyệt hoặc số khung đã đổi.")
        for older in (r for r in rows if r["previous"]):
            for new in (r for r in rows if not r["previous"]):
                pair = [older,new]
                if secrets.randbelow(2):
                    pair.reverse()
                count += 1
                name = f"pair-{count}-{secrets.token_hex(3)}.mp4"
                make_pair(folder,pair,root/name)
                keys = " ".join(r["key"] for r in pair)
                page += (f'<article data-keys="{keys}"><video controls muted playsinline preload="metadata" src="{name}"></video>'
                         f'<div><small>CẢNH {scene["id"]:02} &nbsp; / &nbsp; {scene["start"]:.2f}–{scene["end"]:.2f} s</small>'
                         f'<h2>{html.escape(scene["line"])}</h2><button>Xem chậm 0,5×</button>'
                         '<p>Bên nào diễn đạt câu này tự nhiên hơn?</p>')
                for value,text in (("A","A"),("B","B"),("tie","Ngang nhau"),("neither","Cả hai chưa đạt")):
                    page += f'<label><input type="radio" name="p{count}" value="{value}"> {text}</label>'
                page += '</div></article>'
    if not count:
        page += "<p>Chưa có cặp hợp lệ. Kiểm tra các lượt bị loại bên dưới.</p>"
    files = [("auto/review.mp4","Bản đổi nhịp"),("comparison.mp4","So sánh cùng nguồn"),
             ("scene-2-slow.mp4","Cảnh đi 0,5×"), ("auto/review.srt","Phụ đề SRT")]
    links = ' &nbsp; · &nbsp; '.join(f'<a href="{p}">{name}</a>' for p,name in files if (root/p).is_file())
    page += ('<section><button id="save">Lưu phiếu trên máy</button><span id="msg" role="status"></span></section>'
             +summary(table)+f'<section>{links}</section></main>'+SCRIPT)
    if table_sha != checksum(root/"candidates.json") or read(folder/"draft"/"selection.json") != selection:
        raise ValueError("Dữ liệu thay đổi trong lúc ghép.")
    reviewed_inputs(folder, selection)
    with dest.open("x",encoding="utf-8") as stream:
        stream.write(page)
    return count
