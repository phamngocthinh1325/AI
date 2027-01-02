"""Local job journal. Only committed, verified artifacts can be replayed."""
from dataclasses import fields
from datetime import datetime
import hashlib
import json
import os
import time
from pathlib import Path
import re
from functools import lru_cache

import numpy as np
from PIL import Image

from coupling import Follow
from motion import Shot, Expression
from speech import Speech
from timed import Timeline, FORMATS
from runtime_support import retry_io
from resources import Monitor, check_ram

ORDER=("product","script","audio","character","motion","lips","render","encode")
BLOCK=60


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dump(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,
                      default=lambda x:x.tolist() if isinstance(x,(np.ndarray,np.generic)) else str(x))


def atomic(path, writer):
    temp=path.with_name(path.name+".part")
    with temp.open("wb") as out:
        writer(out)
        out.flush()
        os.fsync(out.fileno())
    # Windows can report ACCESS_DENIED instead of SHARING_VIOLATION
    # while a reader holds the previous manifest open.
    for attempt in range(5):
        try:
            retry_io(lambda:temp.replace(path))
            break
        except PermissionError as exc:
            if getattr(exc,"winerror",0)!=5 or not path.exists() or attempt==4:
                raise
            time.sleep(.025*2**attempt)


def write(path,value):
    raw=dump(value).encode()
    atomic(path,lambda f:f.write(raw))


def read(path):
    # On Windows a reader can briefly see EACCES during the manifest swap.
    # Never replay work or retry malformed JSON, missing files or data blobs.
    for attempt in range(4):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if path.name!="job.json" or os.name!="nt" or attempt==3:
                raise
            time.sleep(.025*2**attempt)


@lru_cache(maxsize=1)
def versions():
    import cinema
    import drape
    import continuity
    import hair_motion
    import kinetic
    import gesture_timing
    import coupling
    import prepare_models
    import reach_model
    import onnxruntime
    root=Path(__file__).resolve().parent
    source=hashlib.sha256()
    for p in sorted(root.glob("*.py")):
        if not p.name.startswith(("train_","test_","build_")):
            source.update(p.read_bytes())
    return dict(schema=2,hair_chain=hair_motion.enabled(),sleeves=drape.selected(),continuity=continuity.enabled(),
                residual=continuity.residual_enabled(),code=source.hexdigest(),kinetic=kinetic.enabled(),
                actions=gesture_timing.enabled(),onnxruntime=onnxruntime.__version__,
                provider="CPUExecutionProvider",reach=reach_model.selected(),
                body=coupling.selected(),lips=cinema.selected(),
                models={k:v[2] for k,v in prepare_models.FILES.items() if k.endswith(".onnx")},
                assets={p.name:checksum(p) for p in sorted((root/"assets").glob("*.npz"))})


class Journal:
    def __init__(self,output,key):
        if not re.fullmatch("[a-f0-9]{32}",key):
            raise ValueError("Mã video không hợp lệ.")
        self.output=Path(output).resolve()
        self.root=self.output/".resume"/key
        if self.root.resolve()!=self.root:
            raise ValueError("Thư mục khôi phục không hợp lệ.")
        self.key=key
        self.state=self.root/"job.json"
        self.meta={}
        self.monitor=None

    def file(self,name):
        if not re.fullmatch("[a-zA-Z0-9_-]+[.][a-z0-9]+",name):
            raise ValueError("Tên dữ liệu trung gian không hợp lệ.")
        p=self.root/name
        if p.is_symlink():
            raise ValueError("Không hỗ trợ liên kết tệp trong checkpoint.")
        return p

    def save(self,**updates):
        self.meta.update(updates)
        write(self.state,self.meta)

    def valid(self,files):
        try:
            return bool(files) and all(checksum(self.file(k))==v for k,v in files.items())
        except (OSError,ValueError):
            return False

    def commit(self,stage,names,progress):
        hashes={}
        for name in names:
            path=self.file(name)
            if not path.stat().st_size:
                raise ValueError("Tệp trung gian trống.")
            if name.endswith(".npz"):
                with np.load(path,allow_pickle=False) as z:
                    for field in z.files:
                        if not np.isfinite(z[field]).all():
                            raise ValueError("Tệp trung gian chứa dữ liệu không hợp lệ.")
            if name.endswith(".json"):
                read(path)
            hashes[name]=checksum(path)
        self.meta["stages"][stage]=hashes
        if self.monitor:
            self.meta["metrics"][stage]=self.monitor.read()
        self.save(progress=progress)
        check_ram()

    def claim(self):
        # Non-blocking OS lock released even on TerminateProcess.
        handle=(self.root/"owner.lock").open("a+b")
        try:
            handle.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return handle
        except OSError:
            handle.close()
            raise RuntimeError("Một tiến trình khác đang dựng video này.")

    def begin(self,images,settings,token="",digest=None):
        self.root.mkdir(parents=True,exist_ok=False)
        self.monitor=Monitor()
        self.meta=dict(id=self.key,started=datetime.now().isoformat(timespec="seconds"),
                       progress=0,stages={},blocks=[],metrics={},state="queued",error="",
                       versions=versions(),token_hash=hashlib.sha256(token.encode()).hexdigest() if token else "",
                       digest=digest.hex() if digest else "")
        config=dict(settings)
        timeline=config.pop("timeline",None)
        data={}
        for i,image in enumerate(images):
            data["image"+str(i)]=np.asarray(image)
            if "product_alpha" in image.info:
                data["alpha"+str(i)]=np.asarray(image.info["product_alpha"])
        self.arrays("images",data)
        self.meta["product_id"]=checksum(self.file("images.npz"))[:32]
        names=["images.npz","settings.json"]
        if timeline:
            config["cues"]=timeline.cues
            config["suffix"]=timeline.suffix
            if timeline.audio:
                atomic(self.file("input.bin"),lambda f:f.write(timeline.audio))
                names.append("input.bin")
        write(self.file("settings.json"),config)
        self.meta["config"]={k:config.get(k) for k in ("quality","tone","group","delivery","presentation","music","captions","faithful","highlight","motion","try_on")}
        self.commit("product",names,3)

    def open(self):
        self.meta=read(self.state)
        if self.meta["id"]!=self.key:
            raise ValueError("Mã công việc không khớp.")
        if self.meta.get("state")=="cancelled":
            raise ValueError("Lượt này đã bị hủy. Hãy thử dọn dữ liệu lần nữa.")
        if self.meta["versions"]!=versions():
            raise ValueError("Mã hoặc mô hình đã thay đổi. Hãy dùng đúng phiên bản đã tạo mốc.")
        self.monitor=Monitor()
        stages=self.meta["stages"]
        for i,name in enumerate(ORDER):
            if self.valid(stages.get(name)):
                continue
            if not i:
                raise ValueError("Ảnh hoặc cấu hình đã hỏng. Hãy hủy lượt này và tải lại.")
            for later in ORDER[i:]:
                stages.pop(later,None)
            if i<ORDER.index("render"):
                self.meta["blocks"]=[]
            break
        for i,block in enumerate(self.meta["blocks"]):
            if block["name"]!=f"chunk{i:04}.mkv" or not self.valid({block["name"]:block["sha"]}):
                self.meta["blocks"]=self.meta["blocks"][:i]
                stages.pop("render",None)
                stages.pop("encode",None)
                break
        self.meta["reused"]=sum(b["frames"] for b in self.meta["blocks"])
        self.save(state="working",error="")
        check_ram()
        config=read(self.file("settings.json"))
        if "cues" in config:
            suffix=config.pop("suffix")
            if suffix and suffix not in FORMATS:
                raise ValueError("Định dạng bản thu không hợp lệ.")
            config["timeline"]=Timeline(tuple(config.pop("cues")),self.file("input.bin").read_bytes() if suffix else None,suffix)
        images=[]
        with np.load(self.file("images.npz"),allow_pickle=False) as z:
            for i in range(5):
                if f"image{i}" not in z:break
                item=Image.fromarray(z[f"image{i}"])
                if f"alpha{i}" in z:
                    item.info["product_alpha"]=Image.fromarray(z[f"alpha{i}"])
                images.append(item)
        return images,config

    def has(self,stage):
        return stage in self.meta["stages"]

    def arrays(self,name,data):
        atomic(self.file(name+".npz"),lambda f:np.savez(f,**data))

    def script(self,generate):
        path=self.file("script.json")
        if not self.has("script"):
            write(path,generate())
            self.commit("script",["script.json"],12)
        return read(path)

    def audio(self,speech,notices):
        self.arrays("voice",dict(samples=speech.samples,articulation=speech.lips))
        write(self.file("speech.json"),[speech.rate,speech.captions,speech.cuts,speech.words,notices])
        self.commit("audio",["voice.npz","speech.json"],26)

    def speech(self):
        rate,caps,cuts,words,notes=read(self.file("speech.json"))
        with np.load(self.file("voice.npz"),allow_pickle=False) as z:
            return Speech(z["samples"],rate,caps,cuts,z["articulation"],words),notes

    def characters(self,plan,mode,angles,notices,masked):
        shots,cuts=plan
        images,idx,items={},{},[]
        def add(image):
            if image is None:return None
            if id(image) not in idx:
                key="im"+str(len(images))
                idx[id(image)]=key
                images[key]=np.asarray(image)
            return idx[id(image)]
        for s in shots:
            meta={f.name:getattr(s,f.name) for f in fields(s) if f.name not in ("image","overlay","source_id")}
            items.append([meta,add(s.image),add(s.overlay),idx.get(s.source_id)])
        self.arrays("plates",images)
        write(self.file("shots.json"),[items,cuts,mode,angles,notices,masked])
        self.commit("character",["plates.npz","shots.json"],27)

    def plan(self):
        items,cuts,*info=read(self.file("shots.json"))
        with np.load(self.file("plates.npz"),allow_pickle=False) as z:
            images={k:Image.fromarray(z[k]) for k in z.files}
        shots=[]
        for fields_,im,ov,parent in items:
            shots.append(Shot(images[im],overlay=images.get(ov),source_id=id(images[parent]) if parent else 0,**fields_))
        return (shots,cuts),*info

    def motion(self,create):
        if not self.has("motion"):
            expressions,follow=create()
            data=dict(poses=np.asarray([list(vars(ex).values()) for ex in expressions]))
            if follow:
                data["joints"]=follow.outputs
            self.arrays("motion",data)
            write(self.file("samples.json"),follow.samples if follow else [])
            self.commit("motion",["motion.npz","samples.json"],28)
            return expressions,follow
        follow=None
        with np.load(self.file("motion.npz"),allow_pickle=False) as z:
            if "joints" in z:
                follow=Follow.__new__(Follow)
                follow.rate=30
                follow.samples=read(self.file("samples.json"))
                follow.outputs=z["joints"]
            return [Expression(*v) for v in z["poses"]],follow

    def lips(self,speech,total,create=None):
        if not self.has("lips"):
            poses=create() if create else np.array([speech.pose(i/30) for i in range(total)])
            self.arrays("lips",dict(poses=poses))
            self.commit("lips",["lips.npz"],29)
        with np.load(self.file("lips.npz"),allow_pickle=False) as z:
            return z["poses"]

    def block(self,path,n,measures,total):
        with path.open("rb+") as f:
            os.fsync(f.fileno())
        blocks=self.meta["blocks"]
        blocks.append(dict(name=path.name,frames=n,sha=checksum(path),contact=measures,
                           metrics=self.monitor.read()))
        count=sum(b["frames"] for b in blocks)
        self.save(progress=30+round(61*count/total))
        check_ram()

    def report(self):
        return dict(product_id=self.meta["product_id"],started=self.meta["started"],
                    completed=list(self.meta["stages"]),reused_frames=self.meta.get("reused",0),
                    metrics=self.meta["metrics"],blocks=[b["metrics"] for b in self.meta["blocks"]],
                    versions=self.meta["versions"],renderer=self.meta.get("renderer"))

    def cancel(self):
        with self.claim():
            self.meta=read(self.state)
            self.save(state="cancelled",error="Lượt này đã hủy. Bấm Hủy để thử dọn dữ liệu còn lại.")
        self.clear()

    def clear(self):
        # No recursive removal. Only generated files under this one job UUID.
        if self.root.exists() and self.root.resolve()==self.root:
            for f in self.root.iterdir():
                if f.is_file() and not f.is_symlink() and f!=self.state:
                    retry_io(lambda:f.unlink(missing_ok=True))
            self.state.unlink(missing_ok=True)
            retry_io(self.root.rmdir)
