"""Isolated render comparison. Never changes the app's installed model."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import json
import shutil
from unittest.mock import patch

import numpy as np
import continuity
from launch import MOTION_MODELS
from pilot.compare_continuity import render, CASES
from pilot.train_continuity_candidate import predict


def compare(weights, out, cases, baseline=None, projected=False):
    report=json.loads(Path(__file__).with_name("continuity_candidate.json").read_text("utf8"))
    if sha256(weights.read_bytes()).hexdigest()!=report["model"]:
        info=(Path(__file__).with_name("temporal_selection.json") if projected
              else weights.parent/"selection.json")
        report=json.loads(info.read_text("utf8"))
        if not report["passed"]:
            raise ValueError("Candidate rejected")
    if sha256(weights.read_bytes()).hexdigest()!=report["model"] or report["baseline"]!=continuity.DIGEST:
        raise ValueError("Mô hình chưa được kiểm định.")
    with np.load(weights,allow_pickle=False) as data:
        residual="kernel" in data
        kernel=data["kernel" if residual else "adaptive"]
    if projected and (not residual or report["model"]!=continuity.RESIDUAL_DIGEST):
        raise ValueError("Wrong residual candidate")
    original=continuity.correct
    def adapt(x,group):
        w=kernel[continuity.GROUPS.index(group)]
        if residual:
            return original(original(x,group),group,w)
        return predict(x,group,w)
    os.environ.update(MOTION_MODELS,LINH_KINETIC="1",LINH_ACTIONS="3",
                      LINH_DRAPE_MODEL="direct",LINH_CONTINUITY="1")
    result=dict(baseline=report["baseline"],candidate=report["model"],projected=projected,cases={})
    out.mkdir(exist_ok=False,parents=True)
    for key in cases:
        if baseline and (baseline/key/"before.json").is_file():
            (out/key).mkdir()
            for name in ("before.json","before.mp4","before.srt","voice.npz","speech.json"):
                shutil.copyfile(baseline/key/name,out/key/name)
        else:
            render(out,key,"before")
        mode=(patch.dict(os.environ,LINH_CONTINUITY="residual") if projected
              else patch.object(continuity,"correct",adapt))
        with mode:
            render(out,key,"after")
        a,b=[json.loads((out/key/(v+".json")).read_text("utf8")) for v in ("before","after")]
        item=dict(frames=b["frames"],av_ms=b["av_ms"],seconds=[a["elapsed"],b["elapsed"]],
                  warnings=b["warnings"],relative_percent={})
        for track,x in a["track"].items():
            item["relative_percent"][track]={k:round(100*(b["track"][track][k]/x[k]-1),3)
                                             for k in x if x[k]}
        result["cases"][key]=item
        (out/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
        print(key,item["relative_percent"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("cases",choices=CASES,nargs="+")
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--projected",action="store_true")
    args=parser.parse_args()
    compare(args.weights,args.output,args.cases,args.baseline,args.projected)
