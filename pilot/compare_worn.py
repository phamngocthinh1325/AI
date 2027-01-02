"""Re-render one recorded take with identical phoneme timing and different fits.

python -B -m pilot.compare_worn output/pilot/wear-01
Requires the local pilot/shirt fixture and installed pilot dependencies.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

import ai
from checkpoints import Journal, checksum, read
from launch import MOTION_MODELS
import movie
from pilot.check_worn import audit
from products import read_image
import timed


class Interrupted(Exception):
    pass


def decoded_digest(paths,track):
    """Check decoded data and frame count independently of container metadata."""
    import av
    h = sha256()
    count = 0
    for path in paths:
        with av.open(str(path)) as stream:
            for frame in stream.decode(**{track:0}):
                h.update((frame.to_ndarray(format="rgb24") if track=="video" else frame.to_ndarray()).tobytes())
                count+=1
    return dict(frames=count,sha256=h.hexdigest())


def take(folder, case, images, settings, spoken, notices):
    os.environ["LINH_DRAPE_MODEL"] = "ridge" if case=="ridge" else "direct"
    wearing = case != "legacy"
    job = Journal(folder,uuid4().hex)
    job.begin(images,dict(settings,try_on=wearing))
    lines = [text for _,_,text in spoken.captions]
    job.script(lambda: ("Áo thun",lines,"top"))
    job.audio(spoken,notices)
    report = {}
    dest = folder/(case+".mp4")
    def progress(_,message):
        if case=="resume" and len(job.meta["blocks"])==2 and not job.meta.get("reused"):
            raise Interrupted()
    started = monotonic()
    while True:
        with job.claim():
            data,config = job.open()
            try:
                movie.render(data,"Áo thun",lines,dest,group="top",presentation="demo",
                             timeline=config["timeline"],try_on=config["try_on"],music=False,
                             motion_options=config["motion"],journal=job,update=progress,audit=report.update)
                break
            except Interrupted:
                job.save(state="paused")
        job = Journal(folder,job.key)
    report.update(seconds=round(monotonic()-started,3),renderer=job.meta["renderer"],
                  reused=job.meta.get("reused",0),sha256=checksum(dest),
                  lips_hash=checksum(job.file("lips.npz")),voice_hash=checksum(job.file("voice.npz")))
    if timed.parse_srt(dest.with_suffix(".srt").read_bytes()) != settings["timeline"].cues:
        raise ValueError("Lệch phụ đề.")
    if wearing:
        samples=read(job.file("samples.json"))
        fabric=np.array([s["fabric"] for s in samples])
        if fabric.shape!=(report["frames"],3) or not np.isfinite(fabric).all():
            raise ValueError("Thiếu chuyển động tay áo.")
        report["max_abs_fabric_rad"]=abs(fabric).max(axis=0).tolist()
        report["max_fabric_step_rad"]=abs(np.diff(fabric,axis=0)).max(axis=0).tolist()
    if case in ("direct","resume"):
        report["lossless"]=decoded_digest([job.file(b["name"]) for b in job.meta["blocks"]],"video")
        if report["lossless"]["frames"]!=report["frames"]:
            raise RuntimeError("Sai số khung RGB.")
    report["audio"]=decoded_digest([dest],"audio")
    print(case,report["seconds"],report["reused"],report["sha256"],report.get("lossless"),flush=True)
    job.clear()
    return report


def compare(folder,fixture):
    os.environ.update(MOTION_MODELS, LINH_KINETIC="1", LINH_ACTIONS="3")
    source=fixture/"source.png"
    images=[read_image(source.read_bytes())]
    timeline=timed.Timeline(timed.parse_srt((fixture/"voice.srt").read_bytes()),
                            (fixture/"voice.wav").read_bytes(),".wav")
    folder.mkdir(parents=True,exist_ok=False)
    notices=[]
    spoken=timed.speech_from_timeline(timeline,"friendly","natural",folder,notices)
    settings=ai.options(dict(group="top",presentation="demo",motion_quality="enhanced",
                             product_interaction="demonstrate",music="0"))
    settings["timeline"]=timeline
    runs={}
    for case in ("direct","ridge","resume","legacy"):
        runs[case]=take(folder,case,images,settings,spoken,notices)
    for field in ("voice_hash","lips_hash","renderer","cuts","frames","audio"):
        if len({str(v[field]) for v in runs.values()})!=1:
            raise ValueError("Không cùng điều kiện quay " + field)
    # Multithreaded VBV rate control can encode identical input differently.
    # Compare EVERY decoded RGB frame before lossy encoding, not just the MP4.
    same = runs["resume"]["sha256"]==runs["direct"]["sha256"]
    lossless = runs["resume"]["lossless"]==runs["direct"]["lossless"]
    for case,run in runs.items():
        if case=="resume" and same:
            run["qa"]=runs["direct"]["qa"]
        else:
            run["qa"]=audit(folder/(case+".mp4"),source,run["cuts"])
        print(case,run["qa"]["flags"],flush=True)
    result=dict(runs=runs,resume_mp4_identical=same,resume_lossless_identical=lossless,source=checksum(source),
                pcm_hash=sha256(spoken.samples.tobytes()).hexdigest())
    (folder/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    if not (lossless and runs["resume"]["reused"]>0 and all(runs[k]["qa"]["passed"] for k in ("direct","ridge","resume"))):
        raise RuntimeError("Cần xem lại video hoặc mốc khôi phục.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fixture",type=Path,default=Path("output/pilot/shirt"))
    args=parser.parse_args()
    compare(args.folder.resolve(),args.fixture.resolve())
