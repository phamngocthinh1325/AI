"""Regenerate three text-free vertical studies locally with Python and FFmpeg."""
from uuid import uuid4
from pathlib import Path
import subprocess
from types import SimpleNamespace
import wave

import numpy as np
from PIL import Image

from everyday import ASSETS, BASE, CREDIT, Reach, TableStage, host, speaker
from motion import Shot, Expression, performance
from movie import FPS
from quality import PROFILES, verify
from scenes import Camera
from speech import mix_audio, narrate

LINES = ["Bạn có thấy cái chấm nhỏ này không?","Đây, ngay phía trên này nè.","Để mình cầm lên cho bạn xem nhé."]
SIZE, RATE = PROFILES["standard"]
HZ = 48000


def sound(kind, count, speech):
    rng = np.random.default_rng(509+count)
    t = np.arange(count*HZ//FPS)/HZ

    def filtered(n):
        kernel = np.hanning(n)
        noise = np.convolve(rng.standard_normal(len(t)),kernel,"same")
        return noise / noise.std()

    bed = .00065*filtered(213) + .00023*filtered(29)
    # Soft cloth and tabletop contact, timed to the same clock as grip().
    cloth = filtered(45)
    moves = {"turn":[(1.74,.15),(2.23,.29)],"talk":[(1.86,.20),(3.7,.22)],
             "lift":[(.84,.23),(1.82,.10),(2.43,.15),(3.27,.25),(4.7,.18),(5.44,.09),(6.01,.29)]}
    for a,width in moves[kind]:
        bed += .0029*cloth*np.exp(-((t-a)/width)**2)
    if kind=="lift":
        for contact,gain in [(1.87,.019),(5.23,.085)]:
            u = np.maximum(t-contact,0.)
            bell = sum(k*np.sin(2*np.pi*freq*u) for k,freq in [(1.,141),(.4,328),(.14,450)])
            bed += gain*(bell+.22*cloth)*np.exp(-35*u)*(1-np.exp(-760*u))
    if kind=="talk":
        voice = mix_audio(speech.samples,speech.rate,False)
        bed += np.interp(t*speech.rate,np.arange(len(voice)),voice,right=0.)
    return bed * np.clip(np.minimum(t,t[-1]-t)*15,0.,1.)


def wavefile(path, samples):
    with wave.open(str(path),"wb") as out:
        out.setparams((1,2,HZ,0,"NONE",""))
        out.writeframes((np.clip(samples,-1,1)*32767).astype("<i2").tobytes())


def check(path,samples,cuts):
    report = dict(warnings=[],cuts=cuts)
    track = SimpleNamespace(samples=samples,rate=HZ,duration=len(samples)/HZ)
    verify(path,round(track.duration*FPS),FPS,SIZE,RATE,report,track,[])
    if len(cuts)>2 or path.stem!="minh-talk":
        report["warnings"]=[w for w in report["warnings"] if "trong lời đọc" not in w]
    print(path.name,report,flush=True)


def ff(*args):
    return ["ffmpeg","-v","error","-nostdin","-y",*args]


def render(folder):
    speech = narrate(LINES,speaker=speaker())
    dialogue = list(performance(speech,FPS))
    hit = next((a for a,b,w in speech.words if w.casefold().startswith("đây")),2.47)
    reach = Reach(max(.08,hit-1.18),2.95)
    print('Cue',hit,'Pointing',reach,flush=True)
    man = host()
    table = Shot(Image.open(ASSETS/"minh_desk.png").convert("RGB"))
    cam = Camera(SIZE)
    cuts = [0.]
    tracks = []
    parts = []
    pixels = bytearray(SIZE[0]*SIZE[1]*4)
    audio = ["-map","0:v:0","-map","1:a:0","-c:a","aac","-ar",str(HZ),"-b:a","192k",
             "-movflags","+faststart"]
    stamp = ["-metadata",f"comment={CREDIT}"]
    try:
        stage = TableStage(cam)
        for kind,count in (("talk",len(dialogue)),("lift",215),("turn",127)):
            cam.load(table if kind=="lift" else man)
            output = folder/f"minh-{kind}.mp4"
            wav = folder/"take.wav"
            samples = sound(kind,count,speech)
            wavefile(wav,samples)
            tracks.append(samples)
            cuts.append(cuts[-1]+count/FPS)
            # Strip AAC priming offsets before concatenating the H.264 tracks.
            silent = folder/f"{kind}.mp4"
            parts.append(f"file '{silent.name}'\nduration {count/FPS:.9f}\n")
            cmd = ff("-f","rawvideo","-pix_fmt","rgba","-s",f"{SIZE[0]}x{SIZE[1]}","-r",str(FPS),"-i","pipe:0",
                     "-i",wav,"-vf","vflip,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                     "-c:v","libx264","-threads","4","-preset","veryfast","-b:v",f"{RATE}M",
                     "-minrate",f"{RATE}M","-maxrate",f"{RATE}M","-bufsize","6M",
                     "-x264-params","nal-hrd=cbr:vbv-init=0.97:force-cfr=1","-g","60",
                     "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",
                     *audio,*(stamp if kind=="talk" else []),output)
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                for index in range(count):
                    t=index/FPS
                    pose, ex = (speech.pose(t),dialogue[index]) if kind=="talk" else ((0.,)*6,Expression())
                    stage.draw(kind,t,pose,ex,reach)
                    cam.fbo.read_into(pixels,components=4,alignment=4)
                    proc.stdin.write(pixels)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("FFmpeg error in "+kind)
            check(output,samples,[0.,count/FPS])
            subprocess.run(ff("-i",output,"-map","0:v","-c:v","copy",silent),check=True)
    finally:
        cam.close()
    listing = folder/"shots.txt"
    listing.write_text("".join(parts),encoding="ascii")
    samples = np.concatenate(tracks)
    wavefile(wav,samples)
    reel = folder/"minh.mp4"
    subprocess.run(ff("-f","concat","-safe","0","-i",listing,"-i",wav,"-c:v","copy",
                      *audio,*stamp,reel),check=True)
    check(reel,samples,cuts)
    subprocess.run(ff("-i",folder/"minh-talk.mp4","-vn","-b:a","128k",*stamp,
                      folder/"minh-hello.mp3"),check=True)
    subprocess.run(ff("-i",folder/"minh-talk.mp4","-frames:v","1","-vf","scale=540:960",
                      "-q:v","2",folder/"minh.jpg"),check=True)


if __name__=="__main__":
    folder = BASE/('.minh-'+uuid4().hex)
    folder.mkdir()
    try:
        render(folder)
        for item in folder.glob("minh*"):
            item.replace(BASE/"static"/item.name)
    finally:
        for name in ("talk.mp4","lift.mp4","turn.mp4","shots.txt","take.wav","minh-talk.mp4","minh-turn.mp4","minh-lift.mp4",
                     "minh.mp4","minh-hello.mp3","minh.jpg"):
            (folder/name).unlink(missing_ok=True)
        folder.rmdir()
