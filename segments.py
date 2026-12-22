"""Independent lossless RGB GOPs. Final CBR encoding runs once, with one audio clock."""
from contextlib import closing
import json
import shutil
from uuid import uuid4
import subprocess
import numpy as np

from checkpoints import BLOCK,write
from runtime_support import encoder_guard
from resources import check_ram


def summarize(rows):
    if not rows:return {}
    data=np.array(rows)
    held=data[data[:,4]>.001]
    return dict(frames=len(rows),held=len(held),min_visible=float(data[:,3].min()),
                opposed_min=float(held[:,1:3].min()) if len(held) else None)


def validate_file(path,size,count):
    info=subprocess.run(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,nb_read_frames","-of","json",str(path)],
        capture_output=True,timeout=60,check=True)
    item=json.loads(info.stdout)["streams"][0]
    if (item["width"],item["height"],int(item["nb_read_frames"]))!=(*size,count):
        raise RuntimeError("Đoạn trung gian thiếu khung hình.")


def chunks(cp,frames,size,total,update,measures,results):
    blocks=cp.meta["blocks"]
    start=sum(b["frames"] for b in blocks)
    if start>total or any(b["frames"]!=min(BLOCK,total-i*BLOCK) for i,b in enumerate(blocks)):
        raise ValueError("Mốc khung hình không hợp lệ.")
    with closing(frames):
        for first in range(start,total,BLOCK):
            check_ram()
            if shutil.disk_usage(cp.root).free < 768*1024**2:
                raise RuntimeError("Ổ đĩa còn dưới 768 MB. Hãy dọn dung lượng rồi tiếp tục.")
            n=min(BLOCK,total-first)
            path=cp.file(f"chunk{len(blocks):04}.mkv")
            pending=cp.file("pending"+uuid4().hex+".mkv")
            measures.clear()
            cmd=["ffmpeg","-nostdin","-y","-v","error","-f","rawvideo","-pix_fmt","rgba",
                 "-s",f"{size[0]}x{size[1]}","-r","30","-i","pipe:0","-an","-threads","3",
                 "-c:v","libx264rgb","-qp","0","-preset","ultrafast","-g","60",str(pending)]
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc, encoder_guard(proc) as beat:
                for index in range(n):
                    frame=next(frames,None)
                    if frame is None:
                        raise RuntimeError("Bộ dựng dừng trước khung hình cuối.")
                    proc.stdin.write(frame)
                    beat()
                    if index%12==0:
                        update(30+round(61*(first+index)/total),f"Dựng khung {first+index+1}/{total}")
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("Không ghi được đoạn RGB. Kiểm tra dung lượng và libx264rgb.")
            validate_file(pending,size,n)
            pending.replace(path)
            cp.block(path,n,summarize(measures),total)
            update(cp.meta["progress"],f"Đã lưu mốc {first+n}/{total} khung")
    contact=[b["contact"] for b in blocks if b["contact"]]
    if contact:
        held=[m for m in contact if m["held"]]
        if not held:
            raise ValueError("Chưa xác nhận được pha bàn tay giữ sản phẩm.")
        results["pickup"]=dict(frames=sum(m["frames"] for m in contact),
                               held_frames=sum(m["held"] for m in held),
                               min_visible=round(min(m["min_visible"] for m in contact),4),
                               min_contact=round(min(m["opposed_min"] for m in held),2))
    # A fixed frame counter avoids accumulated millisecond rounding at GOP boundaries.
    playlist=cp.file("chunks.txt")
    if not cp.has("render"):
        from checkpoints import atomic
        text="".join("file "+b["name"]+"\n" for b in blocks)
        atomic(playlist,lambda f:f.write(text.encode("ascii")))
        write(cp.file("report.json"),results)
        cp.commit("render",["chunks.txt","report.json"],92)
    return ["-f","concat","-safe","1","-i",playlist.name]
