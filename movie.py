"""Vertical video composition and H.264/AAC export."""

from bisect import bisect_right
from math import ceil
import os
from pathlib import Path
import shutil
import subprocess
from contextlib import contextmanager
from uuid import uuid4

import numpy as np
from PIL import Image

from subtitles import write_captions
from quality import PROFILES, preflight, verify

from motion import action_for, performance, ease
from presentation import DETAIL_WIDTH
from scenes import Camera, SIZE, plates
from speech import narrate
import everyday
import presenter
import filming
from coupling import Follow
import timed


FPS = 30


def shot_plan(shots, speech, sample):
    """Protect real uploaded angles, snap edits to spoken pauses and phrases."""
    duration = speech.duration
    if len(shots)==1 or duration<3:
        return shots[:1],[0.,duration]
    if len(shots)<=4:
        if duration<4.5:
            shots = [shots[0],shots[2]]
        elif duration<6:
            shots = shots[:3]
    # Revisit the host between details for a long custom read. The camera
    # reverses direction on alternate shots, without duplicating video frames.
    slots = max(len(shots),ceil(duration/3.85))
    if slots>len(shots) and len(shots)>=4:
        host, angles, detail = shots[0],shots[1:-2],shots[-2]
        pool = [host,*angles,detail]
        shots = [pool[i%len(pool)] for i in range(slots-1)]
        if shots[-1] is host:
            shots[-1] = angles[-1]
        shots.append(host)
    n = len(shots)
    if n>1 and getattr(shots[0],"portrait","")=="minh":
        # Leave the opening gesture room even for a short multi-angle read.
        first = min(duration*.68,max(2.15,min(3.6,duration/n)))
        cues = [v for v in speech.cuts if max(2.,first-.35)<=v<=min(duration*.70,first+.44)]
        first = min(cues,key=lambda v:abs(v-first),default=first)
        candidates = [*speech.cuts,*(a for a,_,_ in speech.captions)]
        boundaries = np.linspace(first,duration,n)
        margin = min(.42,(duration-first)/(n-1)*.32)
        cuts = [0.,first]
        for pos in boundaries[1:-1]:
            choices = [v for v in candidates if abs(pos-v)<margin]
            cuts.append(float(min(choices,key=lambda v:abs(v-pos),default=pos)))
        return shots,[*cuts,duration]
    natural = [*speech.cuts,duration]
    if (len(natural)==n+1 and min(np.diff(natural))>=1.05 and
            max(np.diff(natural))<4.6):
        return shots,natural
    if n>4 and not sample and duration<1.5*n:
        span = min(.55*duration,max(.32*duration,.92*(n-3)))
        hold = (duration-span)/3
        targets = [0.,*np.linspace(hold,hold+span,n-2),duration-hold,duration]
    else:
        targets = np.linspace(0.,duration,n+1)
    cues = [(a,0.) for a in speech.cuts[1:]]
    cues += [(a,.115) for a,_,_ in speech.captions]
    cues += [(a,.23) for a,_,_ in speech.words]
    cuts = [0.]
    gap = min(.85,.65*min(np.diff(targets)))
    for j in range(1,n):
        target = targets[j]
        radius = min(.7,.40*min(target-targets[j-1],targets[j+1]-target))
        options = [(abs(a-target)+cost,a) for a,cost in cues
                   if abs(a-target)<=radius and cuts[-1]+gap<=a<=duration-gap*(n-j)]
        cuts.append(float(min(options,default=(0.,target))[1]))
    return shots,[*cuts,duration]


def local_frames(shots, sample, speech, update, tone="friendly", *, size=SIZE, plan=None):
    shots,cuts = plan or shot_plan(shots,speech,sample)
    try:
        cam = Camera(size)
    except Exception as exc:
        raise RuntimeError("Không thể khởi tạo OpenGL 3.3. Kiểm tra trình điều khiển đồ họa.") from exc
    try:
        previous = -1
        studio = None
        continuous = None
        # FFmpeg consumes this buffer synchronously. Reuse it instead of making
        # a PIL image, flipping it and allocating fresh RGB bytes on every frame.
        pixels = bytearray(size[0]*size[1]*4)
        outgoing = None
        expressions=list(performance(speech,FPS,tone))
        if any(s.gesture in (12,13,14,15) for s in shots):
            cam.follow=Follow(presenter.Performance(speech),expressions,FPS)
        for i, expression in enumerate(expressions):
            t = i / FPS
            shot = bisect_right(cuts, t)-1
            if shot != previous:
                if previous>=0 and min(cuts[shot+1]-cuts[shot],cuts[shot]-cuts[shot-1])>.6:
                    # A brief dissolve uses only frames within the original
                    # timeline. Do not overlap two separately posed faces.
                    if bool(shots[previous].mouth[2]) != bool(shots[shot].mouth[2]):
                        outgoing = Image.frombytes("RGBA",size,bytes(pixels))
                        first = i
                update(30+round(61*t/speech.duration), f"Dựng cảnh {shot+1}/{len(shots)}")
                action = action_for(shots[shot], cuts[shot], cuts[shot+1], speech.captions, tone)
                if shots[shot].gesture==13 and shots[shot].interaction=="ear":
                    # Leave enough time at either side for wrist travel.
                    from motion import Action
                    start,end=cuts[shot:shot+2]
                    duration=end-start
                    event=next((a for a,b,w in speech.words if start<=a<end and
                                w.casefold().strip(".,!?") in ("đệm","ôm","đeo","chạm","chỉnh")),action.contact)
                    speed=min(1.,duration/2.72)
                    hit=max(start+.86*speed,min(event,end-1.57*speed))
                    action=Action(hit,min(end-.80*speed,hit+1.15),.71*speed,.72*speed)
                cam.load(shots[shot], action)
                if shots[shot].portrait=="minh":
                    studio = studio or everyday.TableStage(cam)
                    reach = everyday.Reach.for_speech(speech.words,cuts[shot],cuts[shot+1])
                if shots[shot].gesture==12:
                    continuous = continuous or presenter.Presenter(cam,speech,cam.follow)
                previous = shot
            f = (t-cuts[shot])/(cuts[shot+1]-cuts[shot])
            cam.zoom_target = None
            if (sample in DETAIL_WIDTH and shots[shot].gesture==0 and not shots[shot].interaction
                    and shot+1<len(shots) and shots[shot+1].interaction and cuts[shot+1]-cuts[shot]>1.0):
                # Project the full product into the exact incoming crop, with
                # no duplicate exposure of buttons, lettering or logos.
                k = ease(1.-(cuts[shot+1]-t)/.48)
                zoom = 2.1-(2.1-.11)*588*DETAIL_WIDTH[sample]/720
                cam.zoom_target = (k,zoom,0.,0.)
            elif (shots[shot].gesture==0 and shots[shot].detail_view and shot+1<len(shots) and shots[shot+1].interaction
                  and cuts[shot+1]-cuts[shot]>1.):
                ratio,x,y = shots[shot].detail_view
                next_depth = .11 if (shot+1)%2==0 else .27
                lens = 2.1/(2.1-next_depth)
                k = ease(1.-(cuts[shot+1]-t)/.52)
                cam.zoom_target = (k,2.1-(2.1-next_depth)/ratio,
                                   (360-x)*ratio*lens/360, (161+(y-640)*ratio)*lens/640)
            if shots[shot].gesture==12:
                continuous.draw(t,speech.pose(t),expression)
            elif shots[shot].portrait=="minh":
                take = "photo" if shot==0 and cuts[1]>=1.45 else "return"
                studio.draw(take,t-cuts[shot],speech.pose(t),expression,reach,
                            shots[shot].contact,clock=t)
            else:
                cam.draw(f, shot, t, speech.pose(t), expression, 1/FPS)
            cam.fbo.read_into(pixels, components=4, alignment=4)
            if outgoing is not None and i-first<3:
                incoming = Image.frombuffer("RGBA",size,pixels,"raw","RGBA",0,1)
                yield Image.blend(outgoing,incoming,(.14,.70,.97)[i-first]).tobytes()
            else:
                outgoing = None
                yield pixels
    finally:
        cam.close()


@contextmanager
def work_files(parent):
    # Inherit normal Windows folder permissions for both Python and FFmpeg.
    folder = parent / (".render-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        for name in ("voice.wav", "movie.mp4", "ffmpeg.log", "motion.mp4", "captions.ass", "poster.jpg"):
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()


def render(images, title, lines, dest, tone="friendly", captions=True, music=True,
           update=lambda *args: None, *, group="other", sample=None, delivery="natural",
           presentation="auto", report=None, quality="standard", highlight=True,
           faithful=True, audit=None, timeline=None):
    if quality not in PROFILES:
        raise ValueError("Cấu hình xuất video không hợp lệ.")
    size,mbps = PROFILES[quality]
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        raise RuntimeError("Chưa tìm thấy FFmpeg hoặc FFprobe. Hãy cài FFmpeg và thêm vào PATH.")
    dest = Path(dest).resolve()
    dest.parent.mkdir(exist_ok=True, parents=True)
    demo = presentation=="demo"
    flow = not demo and (presentation=="flow" or timeline is not None)
    if demo: sample=None
    if flow:
        sample=None
        if len(images)!=1:
            raise ValueError("Quay liền cảnh cần đúng một ảnh. Tắt chế độ này để dùng nhiều ảnh.")
    male = presentation=="minh" and not flow
    if male:
        captions = False
        sample = None
    with work_files(dest.parent) as folder:
        notices=[]
        if timeline is None:
            update(14, "Tổng hợp giọng nam tiếng Việt" if male else "Tổng hợp giọng nữ tiếng Việt")
            speech = narrate(lines,tone,delivery,speaker=everyday.speaker() if male else None)
        else:
            update(14,"Căn khẩu hình theo tệp SRT")
            speech=timed.speech_from_timeline(timeline,tone,delivery,folder,notices,update)
        wav, mp4 = folder / "voice.wav", folder / "movie.mp4"
        update(27, "Đặt sản phẩm vào cảnh")
        if demo:
            mode="demo"
            plan,angles,notes=filming.arrange(images,group,title,speech,size)
            shots=plan[0]
            notices.extend(notes)
        elif flow:
            mode="flow"
            actor,masked=presenter.prepare(images[0],size)
            shots=[actor]
            if not masked:
                notices.append("Khó tách nền. Đã đặt nguyên ảnh trên bàn.")
            elif "product_alpha" not in images[0].info:
                notices.append("Kiểm tra viền và tỷ lệ sản phẩm sau khi tách nền.")
        elif male:
            mode = "minh"
            shots,masked = everyday.review(images,size)
        else:
            modes = []
            shots = plates(images, group, title, sample, presentation, modes.append, size=size, faithful=faithful)
            mode = modes[0]
        if report:
            report(mode)
        if not demo:
            plan = shot_plan(shots,speech,sample)
        results = preflight(speech,lines,*plan,images,mode,sample)
        results["warnings"].extend(notices)
        if demo:
            results["angles"]=angles
        if flow or demo:
            cues=presenter.Performance(speech)
            results.update(gesture_times=[round(x.time,3) for x in cues.beats],
                           blink_times=[round(float(b[0]),3) for b in cues.blinks],
                           source="recording" if timeline and timeline.audio else "piper",
                           srt_cues=len(speech.captions) if timeline else 0)
        if male:
            if not masked:
                results["warnings"].append("Khó tách nền. Minh chỉ vào nguyên ảnh trên bàn.")
            elif "product_alpha" not in images[0].info:
                results["warnings"].append("Đã tách nền khi đặt trên bàn. Kiểm tra viền sản phẩm và tỷ lệ minh họa.")
            if plan[1][1]<1.45:
                results["warnings"].append("Lời đọc quá ngắn để thực hiện trọn động tác chỉ tay.")
        frames = local_frames(shots, sample, speech, update, tone,size=size,plan=plan)
        inputs = ["-f","rawvideo","-pix_fmt","rgba","-s",f"{size[0]}x{size[1]}","-r",str(FPS),"-i","pipe:0"]
        view = "vflip"
        credit = "Voice: Piper vi_VN-vais1000-medium / VAIS-1000 (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/"
        if male:
            credit = everyday.CREDIT
        if timeline and timeline.audio:
            credit = "Original uploaded audio / Linh Studio"
        total = ceil(speech.duration * FPS)
        speech.save(wav, music)
        filters = [view,"scale=in_range=full:out_range=tv:out_color_matrix=bt709","format=yuv420p"]
        if captions:
            cues = list(timed.display_cues(speech)) if timeline else speech.captions
            write_captions(folder/"captions.ass",cues,plan[1][1] if mode=="floor" else 0.,words=speech.words,highlight=highlight)
            filters.append("ass=captions.ass")
        buffer = f"{mbps*2}M" if quality=="standard" and speech.duration>=5 else f"{mbps*600}k"
        cmd = [ffmpeg, "-v", "error", "-nostdin", *inputs, "-i", wav.name,
               "-map", "0:v:0", "-map", "1:a:0", "-vf", ",".join(filters),
               "-fps_mode", "passthrough",
               "-c:v", "libx264", "-threads", "4", "-preset","veryfast",
               "-b:v",f"{mbps}M","-minrate",f"{mbps}M","-maxrate",f"{mbps}M",
               "-bufsize",buffer,"-x264-params","nal-hrd=cbr:vbv-init=0.97:force-cfr=1",
               "-g","60","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar","48000","-b:a","192k", "-movflags", "+faststart",
               "-metadata", f"comment={credit}", mp4.name,
               "-map", "0:v:0", "-vf", view, "-frames:v", "1", "-q:v", "2", "poster.jpg"]
        try:
            with (folder / "ffmpeg.log").open("w+b") as log:
                with subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=log,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                    try:
                        for i, pixels in enumerate(frames):
                            proc.stdin.write(pixels)
                            if i % 6 == 0:
                                update(30 + round(61*i/total), "Dựng chuyển động và lời thoại")
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
                    if proc.wait(timeout=60):
                        log.seek(0)
                        error = log.read(600).decode(errors="replace")
                        if "No such filter" in error and "ass" in error:
                            raise RuntimeError("FFmpeg thiếu libass. Hãy tắt phụ đề trên hình hoặc cài FFmpeg có libass.")
                        raise RuntimeError("FFmpeg không thể xuất video. " + error)
        finally:
            frames.close()
        update(93,"Kiểm tra hình ảnh, phụ đề và âm thanh")
        verify(mp4,total,FPS,size,mbps,results,speech,plan[0])
        if audit:
            audit(results)
        (folder / "poster.jpg").replace(dest.with_suffix(".jpg"))
        update(98, "Lưu video và phụ đề")
        dest.with_suffix(".srt").write_text(speech.srt(), encoding="utf-8")
        mp4.replace(dest)
    return round(speech.duration, 2)
