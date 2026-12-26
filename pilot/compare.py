"""Place two verified pilot exports side by side. Only the original exports are scored."""
import argparse
from pathlib import Path
import subprocess

from checkpoints import checksum, read
from pilot.draft import FPS, reviewed_inputs, workspace
from pilot.retime import inspect


def compare(folder, root, scene=2):
    root = root.resolve()
    left, right = root / "legacy", root / "auto"
    selection = read(left / "selection.json")
    if read(right / "selection.json") != selection:
        raise ValueError("Hai bản phải dùng cùng cảnh đã duyệt.")
    reviewed_inputs(folder, selection)
    videos = []
    checks = read(left / "checks.json")
    cuts = checks["cut_frames"]
    for sub in (left, right):
        path = sub / "review.mp4"
        meta = read(sub / "checks.json")
        if (checksum(path) != meta["sha256"] or checksum(sub/"review.srt") != checksum(folder/"voice.srt")
                or cuts != meta["cut_frames"] or meta["retime"] != sub.name):
            raise ValueError("Bản xuất không khớp nhật ký.")
        inspect(path, cuts[-1], (720,1280), FPS, silent=False)
        videos.extend(["-i",str(path)])
    if not 0 < scene < len(cuts):
        raise ValueError("Chọn một cảnh trong lịch dựng.")
    a,b = cuts[scene-1:scene+1]
    for zoom, name in [(False,"comparison.mp4"),(True,f"scene-{scene}-slow.mp4")]:
        dest = root / name
        if dest.exists():
            raise FileExistsError(dest)
        with workspace(root) as work:
            (work / "result").mkdir()
            temp = work / "result" / "review.mp4"
            trim = f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS," if zoom else ""
            graph = "".join(f"[{i}:v]{trim}scale=540:960:flags=lanczos,setsar=1[v{i}];" for i in range(2))
            graph += ("[v0][v1]hstack,pad=1080:1032:0:72:color=0x111a25,"
                      "drawtext=font=Arial:text='A   /   Legacy':fontsize=29:fontcolor=white:x=30:y=20,"
                      "drawtext=font=Arial:text='B   /   Auto':fontsize=29:fontcolor=0x8df5d4:x=570:y=20")
            if zoom:
                graph += (",split[f][s];[f]drawtext=font=Arial:text='1x':fontcolor=white:"
                          "fontsize=27:x=475:y=22[fast];[s]setpts=2*PTS,"
                          "drawtext=font=Arial:text='0.5x':fontcolor=white:fontsize=27:x=453:y=22[slow];"
                          f"[fast][slow]concat=n=2:v=1:a=0,tpad=stop=2:stop_mode=clone,fps={FPS},"
                          f"trim=end_frame={3*(b-a)}")
            cmd = ["ffmpeg","-nostdin","-n","-v","error","-xerror","-filter_complex_threads","1",
                   *videos,"-filter_complex",graph+"[v]","-map","[v]"]
            cmd += ["-an"] if zoom else ["-map","1:a:0","-c:a","copy"]
            cmd += ["-c:v","libx264","-threads","2","-preset","veryfast","-crf","17",
                    "-pix_fmt","yuv420p","-colorspace","bt709","-color_trc","bt709",
                    "-color_primaries","bt709","-movflags","+faststart",str(temp)]
            subprocess.run(cmd,check=True,timeout=180)
            inspect(temp, 3*(b-a) if zoom else cuts[-1], (1080,1032), FPS, silent=zoom)
            temp.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--scene",type=int,default=2)
    a = p.parse_args()
    compare(a.folder, a.root, a.scene)
