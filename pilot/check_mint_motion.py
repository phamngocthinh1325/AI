"""Track the mint phone in the last two seconds of an A/B fixture pair.

python -B -m pilot.check_mint_motion FOLDER
Only for the back of the Mint phone on the studio set. This color measure
is not a product identity, realism, anatomy, or lip-sync score.
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import numpy as np


def sample(path,frames,*,lift=None):
    # Use a fixed 720 x 1280 coordinate space, excluding captions and hair.
    start=frames-60 if lift is None else lift
    count=60 if lift is None else 90
    width,height,top=(720,320,320) if lift is None else (288,640,96)
    graph=(f"select=between(n\\,{start}\\,{start+count-1}),scale=720:1280,"
           f"crop={width}:{height}:0:{top}")
    cmd=["ffmpeg","-nostdin","-xerror","-v","error","-threads","2","-i",str(path),
         "-vf",graph,"-an","-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-"]
    raw=subprocess.check_output(cmd,timeout=120)
    track=[]
    for frame in np.frombuffer(raw,'u1').reshape(count,height,width,3):
        r,g,b=frame.astype('i2').transpose(2,0,1)
        y,x=np.nonzero((g>155)&(g-r>20)&(b-r>12)&(g-b<33)&(g>b-5))
        if not 8500<=len(x)<=20000 or x.std()>55 or y.std()>77:
            raise ValueError("Không tách được vùng điện thoại Mint.")
        track.append([float(x.mean()),float(top+y.mean()),int(len(x))])
    points=np.asarray(track)[:,:2]
    speed=np.linalg.norm(np.diff(points,axis=0),axis=1)
    rms=lambda n:float(np.sqrt(np.mean(np.sum(np.diff(points,n,axis=0)**2,axis=1))))
    return dict(start=start,end=start+count-1,span_xy=np.ptp(points,axis=0).tolist(),
                area_range=[min(t[2] for t in track),max(t[2] for t in track)],
                max_speed=float(speed.max()),rms_velocity=rms(1),rms_acceleration=rms(2),
                rms_jerk=rms(3),steps_under_015=int((speed<.15).sum()),centres=track)


def evaluate(folder):
    report=json.loads((folder/"checks.json").read_bytes())
    result={}
    for version in ("before","trial"):
        meta=report[version]
        if (meta["fps"]!=30 or meta["angles"][-1]!="handheld" or
                meta["cuts"][-2]>meta["frames"]/30.-2.):
            raise ValueError("Cần hai giây cuối trên cùng một góc quay.")
        path=folder/(version+".mp4")
        with path.open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=report["videos"][version]:
                raise ValueError("Video đã thay đổi.")
        result[version]=sample(path,meta["frames"])
        cue=meta["motion_v3"].get("phone_action",{})
        if cue.get("action")=="ear":
            first=round((cue["anchor"]-.25)*30.)
            if meta["cuts"][-2]*30.<=first and first+90<=meta["frames"]:
                result.setdefault("lift",{})[version]=sample(path,meta["frames"],lift=first)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    values=evaluate(args.folder)
    with (args.folder/"mint-motion.json").open("x",encoding="utf8") as f:
        json.dump(values,f,indent=2)
    for key in ("before","trial"):
        print(key,{k:v for k,v in values[key].items() if k!="centres"})
        if "lift" in values:
            print("Lift RMS d3",values["lift"][key]["rms_jerk"])
