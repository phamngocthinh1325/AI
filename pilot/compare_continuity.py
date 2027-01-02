"""Compare local builds on one frozen speech alignment. No network or training."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
from time import monotonic
from uuid import uuid4

import numpy as np

import ai
import movie
import speech
import timed
from checkpoints import Journal, checksum, read
from launch import MOTION_MODELS
from pilot.compare_worn import decoded_digest
from products import read_image

ROOT = Path(ai.ROOT)
PILOT = ROOT/"output/pilot"
CASES = ("shirt","swipe","bottle","transfer","ear","minh")


def fixture(case):
    if case=="shirt":
        path=PILOT/"shirt"
        cues=timed.parse_srt((path/"voice.srt").read_bytes())
        timeline=timed.Timeline(cues,(path/"voice.wav").read_bytes(),".wav")
        return path/"source.png","Áo thun","top",[c[2] for c in cues],timeline
    title,group,image="Điện thoại Mint","tech",ROOT/"assets/mint.png"
    if case=="bottle":
        image=PILOT/"natural-presentation-01/bottle/fixture.png"
        title,group="Chai Nắng","beauty"
        lines=["Bạn có để ý màu của chiếc chai này không?", "Phần nắp sẫm hơn thân chai.",
               "Mình cầm lên để bạn nhìn rõ phần nhãn ở giữa nhé.", "Bạn sẽ chọn màu này chứ?"]
    elif case=="swipe":
        image=PILOT/"phone-actions-01/swipe/fixture.png"
        lines=["Bạn thấy màn hình này thế nào?", "Mình đang cầm máy theo chiều dọc.",
               "Giờ mình vuốt lên trên màn hình để bạn xem nhé.", "Bạn thường dùng một hay hai tay?"]
    elif case=="minh":
        lines=["Bạn thử nhìn vào chiếc điện thoại trên bàn nhé.", "Bạn thấy màu xanh này thế nào?",
               "Đây là phần mặt lưng của máy.", "Bạn thích màu này hay màu đậm hơn?"]
    else:
        action=("Mình đưa máy lên tai như lúc nghe điện thoại nhé." if case=="ear"
                else "Mình đổi tay để bạn nhìn rõ hơn phần viền ở bên này nhé.")
        lines=["Bạn thấy màu xanh này thế nào?", "Đây là mặt lưng của chiếc điện thoại Mint.",
               action, "Ở góc này, bạn còn thấy rõ cụm camera phía sau không?"]
    return image,title,group,lines,None


def stats(x):
    x=np.asarray(x,dtype="f8")
    speed=np.diff(x,axis=0)
    values=[x-x.mean(0),speed,np.diff(speed,axis=0),np.diff(speed,n=2,axis=0)]
    return {k:round(float(np.sqrt(np.mean(v*v))),10)
            for k,v in zip(("range_rms","speed","acceleration","jerk"),values)}


def render(folder,case,version):
    path,title,group,lines,timeline=fixture(case)
    folder=folder/case
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/(version+".mp4")
    if target.exists():
        raise FileExistsError(target)
    img=[read_image(path.read_bytes())]
    male=case=="minh"
    config=ai.options(dict(group=group,presentation="minh" if male else "demo",music="0",
        motion_quality="standard" if male else "enhanced",product_interaction="auto" if male else "demonstrate"))
    config["timeline"]=timeline
    cp=Journal(folder,uuid4().hex)
    cp.begin(img,config)
    cp.script(lambda:(title,lines,group))
    if version=="before":
        notes=[]
        if timeline:
            spoken=timed.speech_from_timeline(timeline,"friendly","natural",cp.root,notes)
        else:
            import everyday
            spoken=speech.narrate(lines,speaker=everyday.speaker() if male else None)
        cp.audio(spoken,notes)
        for name in ("voice.npz","speech.json"):
            shutil.copyfile(cp.file(name),folder/name)
    else:
        for name in ("voice.npz","speech.json"):
            shutil.copyfile(folder/name,cp.file(name))
        cp.commit("audio",["voice.npz","speech.json"],26)
    report={}
    class Stop(Exception):
        pass
    def update(percent,message):
        if version=="resume" and len(cp.meta["blocks"])==2 and not cp.meta.get("reused"):
            raise Stop()
    start=monotonic()
    while True:
        with cp.claim():
            data,settings=cp.open()
            try:
                movie.render(data,title,lines,target,music=False,group=group,presentation=config["presentation"],
                             timeline=settings.get("timeline"),try_on=True,motion_options=config["motion"],
                             journal=cp,update=update,audit=report.update)
                break
            except Stop:
                cp.save(state="paused")
        cp=Journal(folder,cp.key)
    report.update(elapsed=round(monotonic()-start,3),renderer=cp.meta["renderer"],
                  model_versions=cp.meta["versions"],reused=cp.meta["reused"],
                  image=checksum(path),speech=checksum(cp.file("speech.json")),
                  pcm=checksum(cp.file("voice.npz")),mouth=checksum(cp.file("lips.npz")),
                  srt=checksum(target.with_suffix(".srt")),audio=decoded_digest([target],"audio"))
    if case=="shirt" and version!="before":
        report["rgb"]=decoded_digest([cp.file(b["name"]) for b in cp.meta["blocks"]],"video")
    pose=read(cp.file("samples.json"))
    if pose:
        series={key:np.asarray([p[key] for p in pose]) for key in ("turn","gaze","posture","affect")}
        with np.load(cp.file("motion.npz"),allow_pickle=False) as z:
            x=z["joints"]
            series.update(chest=x[:,:3],neck=x[:,3:6],hair=x[:,6:10])
            if x.shape[1]>=17:
                series["wrists"]=x[:,11:17]
        if "bendLeft" in pose[0]:
            for name in ("bendLeft","bendRight"):
                series[name] = np.array([p[name] for p in pose])
        if "fabric" in pose[0]:
            series["fabric"]=np.array([p["fabric"] for p in pose])
        np.savez_compressed(folder/(version+"-pose.npz"),**series)
        report["track"]={k:stats(v) for k,v in series.items()}
    cp.clear()
    (folder/(version+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print(case,version,report["elapsed"],report["frames"],report.get("angles"),report.get("rgb"),flush=True)
    if version!="before":
        first=read(folder/("before.json" if version=="after" else "after.json"))
        fields=["image","speech","pcm","mouth","srt","audio","renderer","cuts","frames"]
        if version=="resume":
            fields+=["rgb","track"]
            if report["reused"]<=0:
                raise ValueError("Không đọc lại khung đã lưu.")
        for key in fields:
            if first[key]!=report[key]:
                raise ValueError("Khác dữ liệu đối chứng "+key)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("version",choices=["before","after","resume"])
    parser.add_argument("cases",nargs="+",choices=CASES)
    args=parser.parse_args()
    os.environ.update(MOTION_MODELS, LINH_KINETIC="1",LINH_ACTIONS="3",LINH_DRAPE_MODEL="direct")
    for case in args.cases:
        render(args.folder.resolve(),case,args.version)
