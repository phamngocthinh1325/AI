"""Vertical video composition and H.264/AAC export."""

from bisect import bisect_right
from math import ceil
from pathlib import Path
import shutil
import subprocess
from contextlib import contextmanager, nullcontext
from checkpoints import read, write
from resources import budget, gpu
from segments import chunks, summarize
from uuid import uuid4

import numpy as np
from PIL import Image

from subtitles import write_captions
from quality import PROFILES, preflight, verify
from runtime_support import encoder_guard, retry_io

from motion import scheduled_action, performance, ease
import gesture_timing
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


def motion_tracks(shots,speech,tone,cues=None):
    expressions=list(performance(speech,FPS,tone,
                                 expressive=any(bool(s.direction) for s in shots),
                                 blink_schedule=getattr(cues,"blinks",None)))
    follow=None
    extra=gesture_timing.enabled()
    if any(s.coordinated_wear or s.gesture in (12,13,14,15) or
           (extra and s.portrait=="minh") for s in shots):
        cues=cues or presenter.Performance(speech)
        if extra and not hasattr(cues,"goals"):
            # Flow and Minh have salience beats but no demo choreography.
            from speech import envelope
            from choreography import Accent
            from kinetic import speech_plan
            energy=envelope(speech.samples,speech.rate)
            energy=np.clip(energy/max(.002,np.percentile(energy,94)),0.,1.3)
            t=np.arange(len(expressions))/FPS
            beats=[Accent(e.time,e.weight,e.time+e.hold,e.side,"",
                          "detail" if e.detail else "accent") for e in cues.beats]
            cues.goals=speech_plan(t,energy,beats,.86,np.zeros_like(t))
        follow=Follow(cues,expressions,FPS)
    return expressions,follow


def _dissolve(before, after):
    if bool(before.mouth[2]) == bool(after.mouth[2]):
        return False
    # A worn product and its packshot have different positions and scales.
    # A double exposure duplicates the print or puts a logo across the face.
    from phone_grip import is_wrap
    if is_wrap(before.grasp) or is_wrap(after.grasp):
        return False
    angles = {(shot.direction or {}).get("angle") for shot in (before, after)}
    return not (angles & {"listen", "adjust", "portrait"} and angles & {"photo", "detail"})


def local_frames(shots, sample, speech, update, tone="friendly", *, size=SIZE, plan=None, start_frame=0, saved_motion=None, measures=None, lip_frames=None, journal=None):
    shots,cuts = plan or shot_plan(shots,speech,sample)
    try:
        cam = Camera(size)
    except Exception as exc:
        raise RuntimeError("Không thể khởi tạo OpenGL 3.3. Kiểm tra trình điều khiển đồ họa.") from exc
    try:
        if journal:
            renderer=cam.ctx.info.get("GL_RENDERER","")
            if journal.meta.get("renderer",renderer)!=renderer and start_frame:
                raise RuntimeError("GPU dựng đã thay đổi. Hãy chọn lại thiết bị ban đầu để tránh lệch hình.")
            journal.meta["renderer"]=renderer
            if "nvidia" in renderer.lower():
                snapshot=gpu()
                if snapshot:
                    budget(snapshot,vram=480 if size[0]==1080 else 280)
        previous = -1
        studio = None
        continuous = None
        # FFmpeg consumes this buffer synchronously. Reuse it instead of making
        # a PIL image, flipping it and allocating fresh RGB bytes on every frame.
        pixels = bytearray(size[0]*size[1]*4)
        outgoing = None
        expressions,cam.follow = saved_motion or motion_tracks(shots,speech,tone)
        # Standard portraits have no learned torso track. Compute inertia
        # from their speech poses once, including the prefix on block resume.
        loose = bends = None
        if any(s.gesture in (1,2,6,9,10) and not s.coordinated_wear for s in shots):
            from coupling import lock_motion
            head = np.array([(e.pitch,e.yaw,e.roll+.036*e.incline) for e in expressions])
            import hair_motion
            torso = np.zeros((len(head),6))
            carry = np.array([e.carry for e in expressions])
            if hair_motion.enabled():
                bends = hair_motion.offsets(head, torso, carry)
            else:
                loose = lock_motion(head, torso, carry)
        # Only a cut can depend on the previous framebuffer. Warm up that
        # single source frame if the boundary falls inside a 3-frame dissolve.
        first_needed=start_frame
        for cut in cuts[1:-1]:
            n=ceil(cut*FPS)
            if n<=start_frame<n+3:
                first_needed=max(0,n-1)
        pickup=None
        for i in range(first_needed,len(expressions)):
            expression=expressions[i]
            t = i / FPS
            shot = bisect_right(cuts, t)-1
            lips=tuple(lip_frames[i]) if lip_frames is not None else speech.pose(t)
            if shot != previous:
                if previous>=0 and min(cuts[shot+1]-cuts[shot],cuts[shot]-cuts[shot-1])>.6:
                    # A brief dissolve uses only frames within the original
                    # timeline. Do not overlap two separately posed faces.
                    if _dissolve(shots[previous], shots[shot]):
                        outgoing = Image.frombytes("RGBA",size,bytes(pixels))
                        first = i
                update(30+round(61*t/speech.duration), f"Dựng cảnh {shot+1}/{len(shots)}")
                action = scheduled_action(shots[shot],cuts[shot],cuts[shot+1],speech,tone)
                cam.load(shots[shot], action)
                pickup=None
                if shots[shot].pickup or (shots[shot].gesture==12 and shots[shot].grasp):
                    from pickup import Pickup
                    pickup=Pickup(cam,shots[shot])
                if shots[shot].portrait=="minh":
                    studio = studio or everyday.TableStage(cam)
                    reach = everyday.Reach.for_speech(speech.words,cuts[shot],cuts[shot+1],captions=speech.captions)
                    if "requested" in (shots[shot].direction or {}):
                        from directed import minh_reach
                        reach = minh_reach(shots[shot], reach, cuts[shot], cuts[shot+1], shot)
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
            if shots[shot].pickup:
                observation=pickup.draw(f)
                if measures is not None and i>=start_frame:
                    measures.append(observation)
            elif shots[shot].gesture==12:
                left=bool((shots[shot].grasp or {}).get("left"))
                continuous.draw(t,lips,expression,free_hand=not left)
                if pickup is not None:
                    pickup.draw(t, cam.program["beat"].value)
            elif shots[shot].portrait=="minh":
                take = reach.take(shot,cuts[1])
                studio.draw(take,t-cuts[shot],lips,expression,reach,
                            shots[shot].contact,clock=t)
            else:
                if cam.has_locks and cam.gesture in (1,2,6,9,10) and not cam.wearing:
                    if bends is not None:
                        cam.program["bendLeft"] = tuple(bends[i,0])
                        cam.program["bendRight"] = tuple(bends[i,1])
                        cam.program["chainBlend"] = 1.
                    elif loose is not None:
                        cam.program["lag"] = (0.,0.,float(loose[i]),0.)
                cam.draw(f, shot, t, lips, expression, 1/FPS)
            cam.fbo.read_into(pixels, components=4, alignment=4)
            if i<start_frame:
                continue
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
            retry_io(lambda: (folder / name).unlink(missing_ok=True))
        retry_io(folder.rmdir)


def render(images, title, lines, dest, tone="friendly", captions=True, music=True,
           update=lambda *args: None, *, group="other", sample=None, delivery="natural",
           presentation="auto", report=None, quality="standard", highlight=True,
           faithful=True, audit=None, timeline=None, journal=None, motion_options=None, try_on=False, preview=None):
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
    director = (motion_options or {}).get("director")
    if director:
        import directed
        motion_options, try_on = directed.configure(motion_options, group, title, try_on)
    wearing = ""
    fixed = flow
    if (try_on and not sample and presentation in ("auto","demo","flow")
            and (not motion_options or motion_options["interaction"] in ("auto","demonstrate"))):
        import wardrobe
        from pickup import category
        wearing = wardrobe.family(group,title)
        if wearing or (not flow and category(group,title)):
            demo,flow = True,False
            motion_options = motion_options or dict(mode="enhanced", style="natural",
                                                   intensity="natural", interaction="auto")
    male = presentation=="minh" and not flow
    if male:
        captions = False
        sample = None
    with (nullcontext(journal.root) if journal else work_files(dest.parent)) as folder:
        notices=[]
        if journal and journal.has("audio"):
            speech,notices=journal.speech()
        elif timeline is None:
            update(14, "Tổng hợp giọng nam tiếng Việt" if male else "Tổng hợp giọng nữ tiếng Việt")
            speech = narrate(lines,tone,delivery,speaker=everyday.speaker() if male else None,
                             **({"directed": True} if director else {}))
        else:
            update(14,"Căn khẩu hình theo tệp SRT")
            speech=timed.speech_from_timeline(timeline,tone,delivery,folder,notices,update)
        if journal and not journal.has("audio"):
            journal.audio(speech,notices)
        wav, mp4 = folder / "voice.wav", folder / "movie.mp4"
        update(27, "Đặt sản phẩm vào cảnh")
        cached=journal and journal.has("character")
        angles,masked=[],False
        if cached:
            plan,mode,angles,notices,masked=journal.plan()
            shots=plan[0]
        elif wearing:
            mode = "wear"
            plan,angles,notes = wardrobe.arrange(images,wearing,speech,motion_options,fixed)
            shots,masked = plan[0],True
            notices.extend(notes)
        elif demo:
            mode="demo"
            plan,angles,notes=filming.arrange(images,group,title,speech,size,motion_options)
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
        if wearing:
            lock = wardrobe.validate(shots,wearing)
        if report:
            report(mode)
        if not cached:
            if not demo:
                plan = shot_plan(shots,speech,sample)
            if director:
                shots = [directed.tag(shot, i, director) for i, shot in enumerate(plan[0])]
                plan = shots, plan[1]
            if journal:
                journal.characters(plan,mode,angles,notices,masked)
        results = preflight(speech,lines,*plan,images,mode,sample)
        results["warnings"].extend(notices)
        if wearing:
            results["try_on"] = dict(lock,presentation=presentation)
        if demo:
            results["angles"]=angles
        cues=None
        enhanced=demo and bool(motion_options)
        if flow or demo:
            cues=presenter.Performance(speech)
            if enhanced:
                from choreography import Choreography
                cues=Choreography(speech,plan,cues,tone)
                import cinema, coupling, reach_model, kinetic
                models=dict(body=coupling.selected(),lips=cinema.selected(),reach=reach_model.selected())
                if wearing in ("top","collared"):
                    import drape
                    models["sleeves"] = drape.selected()
                import continuity
                if continuity.enabled():
                    models["continuity"]="residual" if continuity.residual_enabled() else True
                if kinetic.enabled():
                    models["kinetic"]=True
                if gesture_timing.enabled():
                    models["actions"]=3
                results["motion_v3"]=dict(shots[0].direction,events=cues.events,models=models)
                for shot in shots:
                    if shot.grasp:
                        results["motion_v3"]["grasp"]=shot.grasp
            results.update(gesture_times=[round(x.time,3) for x in cues.beats],
                           blink_times=[round(float(b[0]),3) for b in cues.blinks],
                           source="recording" if timeline and timeline.audio else "piper",
                           srt_cues=len(speech.captions) if timeline else 0)
        if enhanced and not any(s.coordinated_wear or s.gesture in (12,13,14) for s in shots):
            results["warnings"].append("Góc này dùng chuyển động cơ thể tiêu chuẩn vì chưa có khớp nâng cao.")
        if male:
            if not masked:
                results["warnings"].append("Khó tách nền. Minh chỉ vào nguyên ảnh trên bàn.")
            elif "product_alpha" not in images[0].info:
                results["warnings"].append("Đã tách nền khi đặt trên bàn. Kiểm tra viền sản phẩm và tỷ lệ minh họa.")
            if plan[1][1]<1.45:
                results["warnings"].append("Lời đọc quá ngắn để thực hiện trọn động tác chỉ tay.")
        if director:
            results["storyboard"] = directed.storyboard(
                plan, speech, tone, male, director, cues, results["warnings"])
            if preview:
                preview(results["storyboard"],speech.duration)
        total=ceil(speech.duration*FPS)
        def tracks():
            return motion_tracks(shots,speech,tone,cues)
        motion=journal.motion(tracks) if journal else tracks() if enhanced else None
        create_lips=None
        if enhanced:
            from choreography import lip_track
            def create_lips():
                return lip_track(speech,total)
        lips=journal.lips(speech,total,create_lips) if journal else create_lips() if enhanced else None
        measures=[]
        start=journal.meta.get("reused",0) if journal else 0
        frames = local_frames(shots, sample, speech, update, tone,size=size,plan=plan,
                              start_frame=start,saved_motion=motion,measures=measures,lip_frames=lips,journal=journal)
        inputs = ["-f","rawvideo","-pix_fmt","rgba","-s",f"{size[0]}x{size[1]}","-r",str(FPS),"-i","pipe:0"]
        view = "vflip"
        if journal:
            inputs=chunks(journal,frames,size,total,update,measures,results)
            view="settb=1/30,setpts=N,vflip"
        credit = "Voice: Piper vi_VN-vais1000-medium / VAIS-1000 (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/"
        if male:
            credit = everyday.CREDIT
        if timeline and timeline.audio:
            credit = "Original uploaded audio / Linh Studio"
        if not journal or not journal.has("encode"):
            speech.save(wav, music)
            if director and director.get("sound_effects"):
                directed.add_contacts(wav, speech, results["storyboard"])
        filters = [view,"scale=in_range=full:out_range=tv:out_color_matrix=bt709","format=yuv420p"]
        if captions:
            cues = list(timed.display_cues(speech)) if timeline else speech.captions
            write_captions(folder/"captions.ass",cues,plan[1][1] if mode=="floor" else 0.,words=speech.words,highlight=highlight)
            filters.append("ass=captions.ass")
        buffer = f"{mbps*2}M" if quality=="standard" and speech.duration>=5 else f"{mbps*600}k"
        # A child encoder may outlive the worker. Never let two runs write
        # the same MP4 or thumbnail, even across a hard interpreter exit.
        attempt = uuid4().hex if journal else ""
        output_video = folder / (attempt + "movie.mp4")
        output_cover = folder / (attempt + "poster.jpg")
        cmd = [ffmpeg, "-y", "-v", "error", "-nostdin", *inputs, "-i", wav.name,
               "-map", "0:v:0", "-map", "1:a:0", "-vf", ",".join(filters),
               "-fps_mode", "passthrough",
               "-c:v", "libx264", "-threads", "4", "-preset","veryfast",
               "-b:v",f"{mbps}M","-minrate",f"{mbps}M","-maxrate",f"{mbps}M",
               "-bufsize",buffer,"-x264-params","nal-hrd=cbr:vbv-init=0.97:force-cfr=1",
               "-g","60","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar","48000","-b:a","192k", "-movflags", "+faststart",
               "-metadata", f"comment={credit}", output_video.name,
               "-map", "0:v:0", "-vf", view, "-frames:v", "1", "-q:v", "2", output_cover.name]
        if journal:
            if not journal.has("encode"):
                update(93,"Mã hóa các đoạn đã xác minh")
                proc=subprocess.run(cmd,cwd=folder,timeout=max(120,total*.42),capture_output=True,
                                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                if proc.returncode:
                    raise RuntimeError("Lỗi mã hóa FFmpeg. "+proc.stderr[:320].decode(errors="replace"))
                verify(output_video,total,FPS,size,mbps,results,speech,plan[0])
                with Image.open(output_cover) as cover:
                    cover.verify()
                retry_io(lambda:output_video.replace(mp4))
                retry_io(lambda:output_cover.replace(folder/"poster.jpg"))
                write(folder/"verified.json",results)
                journal.commit("encode",["movie.mp4","poster.jpg","verified.json"],98)
            else:
                results=read(folder/"verified.json")
            if audit:
                audit(results)
            update(98,"Lưu video và phụ đề")
            from checkpoints import atomic
            atomic(dest.with_suffix(".srt"),lambda f:f.write(speech.srt().encode("utf-8")))
            for item,suffix in ((folder/"poster.jpg",".jpg"),(mp4,".mp4")):
                with item.open("rb") as source:
                    atomic(dest.with_suffix(suffix),lambda f:shutil.copyfileobj(source,f))
            return round(speech.duration,2)
        try:
            with (folder / "ffmpeg.log").open("w+b") as log:
                with subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=log,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc, encoder_guard(proc) as heartbeat:
                    try:
                        for i, pixels in enumerate(frames):
                            proc.stdin.write(pixels)
                            heartbeat()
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
        if measures:
            results["pickup"]=summarize(measures)
        verify(mp4,total,FPS,size,mbps,results,speech,plan[0])
        if audit:
            audit(results)
        retry_io(lambda: (folder / "poster.jpg").replace(dest.with_suffix(".jpg")))
        update(98, "Lưu video và phụ đề")
        retry_io(lambda: dest.with_suffix(".srt").write_text(speech.srt(), encoding="utf-8"))
        retry_io(lambda: mp4.replace(dest))
    return round(speech.duration, 2)
