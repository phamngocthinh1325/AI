"""Fit a temporal ridge model to 120 Hz BVH data from CMU Graphics Lab."""
import argparse
from pathlib import Path
import re
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from coupling import MODEL,features

SOURCE="https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871/data"


def motion(path):
    skeleton,values=path.read_text(encoding="ascii").split("MOTION")
    joints=re.findall(r"(?:ROOT|JOINT)\s+(\w+)",skeleton)
    channels=re.findall(r"CHANNELS\s+(.+)",skeleton)
    if not all(v.strip().endswith("Zrotation Yrotation Xrotation") for v in channels):
        raise ValueError("Expected CMU ZYX rotations.")
    lines=values.strip().splitlines()
    if abs(float(lines[1].split(":")[1])*120-1.)>.001:
        raise ValueError("Expected 120 Hz motion capture.")
    raw=np.loadtxt(lines[2:])
    angles=raw[:,3:].reshape(len(raw),len(joints),3)
    def bone(name):
        return Rotation.from_euler("ZYX",angles[:,joints.index(name)],degrees=True)
    # All three targets are expressed in the same hip-relative coordinates.
    spine=bone("LowerBack")*bone("Spine")*bone("Spine1")
    neck=spine*bone("Neck")
    head=neck*bone("Neck1")*bone("Head")
    def neutral(rot):
        return (rot*rot.mean().inv()).as_rotvec()
    def lift(side):
        arm=bone(side+"Arm")
        forearm=arm*bone(side+"ForeArm")
        # Elevation of a normalized two-link limb, independent of arm length.
        axis=(1 if side=="Left" else -1,0.,0.)
        y=.54*arm.apply(axis)[:,1]+.46*forearm.apply(axis)[:,1]
        return y-y.mean()
    signal=np.column_stack([neutral(head),lift("Left"),lift("Right")])
    target=np.column_stack([neutral(spine),neutral(neck)])
    def decimate(x):
        return gaussian_filter1d(x,2.05,axis=0,mode="nearest")[::4]
    return decimate(signal),decimate(target),len(raw)


def dataset(folder,number,augment):
    inputs,labels,total=[],[],0
    for trial in ("08","09","10","11"):
        x,y,n=motion(folder/f"{number}_{trial}.bvh")
        total+=n
        inputs.append(features(x))
        labels.append(y)
        if augment:
            mirror=x[:,[0,1,2,4,3]]*[1,-1,-1,1,1]
            inputs.append(features(mirror))
            labels.append(y*[1,-1,-1,1,-1,-1])
    return np.vstack(inputs),np.vstack(labels),total


def fit(folder,dest):
    x,y,n=dataset(folder,18,True)
    test,truth,m=dataset(folder,19,False)
    scale=np.maximum(x.std(0),.03)
    z=x/scale
    # Isotropic regularization on standardized channels, neutral pose at zero.
    beta=np.linalg.solve(z.T@z+len(z)*.085*np.eye(z.shape[1]),z.T@y)/scale[:,None]
    pred=test@beta
    def scores(a):
        loss=np.abs(np.degrees(a)).reshape(-1,2,3).mean((0,2))
        return list(np.round(loss,4))
    stats=dict(train_actor=18,test_actor=19,source=SOURCE,train_frames=n,
               test_frames=m,hz=120,train_at_30=len(x)//2,test_at_30=len(test),
               mae_deg=scores(pred-truth),neutral_mae_deg=scores(truth))
    if not np.isfinite(beta).all():raise ValueError("Invalid fit")
    print(json.dumps(stats))
    np.savez_compressed(dest,matrix=beta.astype("f4"),stats=json.dumps(stats))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--output",type=Path,default=MODEL)
    args=parser.parse_args()
    fit(args.folder,args.output)
