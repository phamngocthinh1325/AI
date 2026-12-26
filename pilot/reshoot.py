"""Generate an unapproved take from an already approved pilot board, offline."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from checkpoints import checksum, read, write
from pilot import offline
from pilot.directing import plan
from pilot.draft import reviewed_inputs
from resources import memory, budget


def _cached(folder, record):
    """A receipt must bind the model command, pixels and original request."""
    req = record["request"]
    key = record.get("key")
    if not isinstance(key,str) or not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Mã lượt thử không hợp lệ.")
    path = folder.parent/"cache"/(key+".avi")
    sidecar = path.with_suffix(".json")
    if path.is_symlink() or sidecar.is_symlink():
        raise ValueError("Cần video và metadata cục bộ.")
    meta = read(sidecar)
    cfg = meta["config"]
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    args = offline.build("motion",[folder/f"{req['scene_id']}.png"],req["prompt"],
                         req["seed"],tuple(req["size"]),req["frames"],req["image"],
                         negative=req["negative"],ram=req["ram"],vram=req["vram"])
    if (cfg_hash != key or cfg["args"] != args or cfg["stage"] != "motion"
            or checksum(path) != record["sha256"] or meta["sha256"] != record["sha256"]
            or cfg["refs"] != [req["image"]] or meta.get("product_status") == "wrong_product"):
        raise ValueError("Bản chờ xem bị thay đổi.")
    offline.verify_clip(path,req["frames"],tuple(req["size"]),16)


def attempt(folder, selection, scene_id, *, seed, retry_of=None, minutes=9,
            ram=1.6, vram=3.2, models=None):
    folder = folder.resolve(strict=True)
    if not 1 <= scene_id <= 4 or not 0 < seed < 2**31:
        raise ValueError("Kiểm tra số cảnh và seed.")
    if not .1 <= minutes <= 45 or not 1 <= vram <= 16 or not .5 <= ram <= 16:
        raise ValueError("Kiểm tra ngân sách thời gian và bộ nhớ.")
    audio, clips = reviewed_inputs(folder, selection)
    shots = plan(folder)
    shot = shots[scene_id-1]
    approved = selection["takes"][scene_id-1]["approved_frame"]
    if shot["keyframe_sha256"] != approved or audio["sha256"] != shot["audio_sha256"]:
        raise ValueError("Bảng duyệt đã thay đổi.")
    directory = folder/"compare-v2"/"takes"
    directory.mkdir(parents=True, exist_ok=True)
    prompt = shot["prompt"]
    if retry_of and shot["fallback_prompt"]:
        prompt = shot["fallback_prompt"]
        if shot["action"] == "step":
            shot = dict(shot, action="shift", intent="Giới thiệu phom khi chuyển trọng tâm",
                        prompt=prompt, pose="both feet on the floor", exit="steady after weight shift")
        else:
            shot = dict(shot, prompt=prompt, intent="Xoay người để thấy thay đổi của nếp vải",
                        exit="hold the turn")
    request = dict(trial_sha256=selection["trial_sha256"], image=approved, scene_id=scene_id,
                   seed=seed, prompt=prompt, negative=shot["negative"], frames=shot["frames"],
                   size=list(clips[scene_id-1][2]), vram=vram, ram=ram, retry_of=retry_of)
    first = directory / f"scene-{scene_id}-1.json"
    dest = directory / f"scene-{scene_id}-{2 if retry_of else 1}.json"
    with offline.gpu_slot(directory/"attempt.lock"):
        if retry_of:
            prior = read(first)
            if (prior.get("state") != "needs_review" or prior.get("key") != retry_of
                    or prior["request"]["seed"] == seed or prior["request"]["image"] != approved
                    or prior["request"]["trial_sha256"] != selection["trial_sha256"]
                    or prior["request"]["scene_id"] != scene_id):
                raise ValueError("Lần hai cần mã lượt đầu và seed khác.")
            _cached(folder,prior)
        if dest.exists():
            rec = read(dest)
            if rec["state"] == "interrupted" and not rec.get("key"):
                rec["request"].update(ram=ram,vram=vram)
            if rec["request"] != request:
                raise ValueError("Đã dùng lượt này. Chỉ cho phép hai lượt mỗi cảnh.")
            if rec.get("key"):
                _cached(folder,rec)
                return rec
        budget(memory(), ram=int((ram+.5)*1024))
        rec = dict(state="running", request=request, plan=shot)
        write(dest,rec)
        try:
            path, meta, hit = offline.run(
                "motion",[folder/f"{scene_id}.png"],prompt,seed,tuple(request["size"]),
                shot["frames"],approved,models or offline.BASE/"models"/"generative",
                folder.parent/"cache",negative=shot["negative"],ram=ram,vram=vram,minutes=minutes)
            rec.update(state="needs_review",key=path.stem,sha256=meta["sha256"],
                       elapsed_s=meta["elapsed_s"],cached=hit,api_cost_usd=0)
        except Exception as exc:
            rec.update(state="interrupted", error=type(exc).__name__)
            write(dest,rec)
            raise
        write(dest,rec)
        return rec


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--scene",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--retry-of")
    parser.add_argument("--minutes",type=float,default=9)
    parser.add_argument("--ram",type=float,default=1.6)
    parser.add_argument("--vram",type=float,default=3.2)
    a=parser.parse_args()
    item=attempt(a.folder,read(a.selection or a.folder/"draft"/"selection.json"),
                 a.scene, seed=a.seed, retry_of=a.retry_of, minutes=a.minutes, ram=a.ram,vram=a.vram)
    print(item["state"],item["key"],item["elapsed_s"])
