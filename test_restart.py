"""Manual integration probes. Run with 'python test_restart.py', outside the live server."""
from pathlib import Path
import json
import subprocess
import sys
import time
import uuid


def worker(root,mode):
    import ai
    ai.OUTPUT=root
    ai.restore_queue()
    client=ai.app.test_client()
    headers={"X-Linh-Studio":"1"}
    if mode=="new":
        with (Path(__file__).parent/"assets"/"mint.png").open("rb") as stream:
            resp=client.post("/api/create",headers=headers,data={
                "images":(stream,"phone.png"),"presentation":"demo","group":"tech",
                "name":"Điện thoại Mint","quality":"draft","music":"0",
                "script":"Bạn thích màu xanh này không? Đây là chiếc điện thoại Mint. Mình cầm lên để bạn nhìn gần hơn nhé. Mặt lưng màu xanh nhạt. Bạn thấy thiết kế này thế nào?"})
        assert resp.status_code==202,resp.data
        key=resp.json["id"]
        (root/"key.txt").write_text(key)
    else:
        key=(root/"key.txt").read_text()
        paused=client.get("/api/recovery").json
        assert len(paused)==1 and paused[0]["id"]==key, paused
        assert key in client.get("/").text
        for _ in range(2):
            assert client.post("/api/recovery/"+key,headers=headers,data={"action":"resume"}).json["id"]==key
    ai.pool.shutdown()
    job=client.get("/api/job/"+key).json
    assert job["state"]=="done",job
    assert len(client.get("/api/history").json)==1
    print(key,job["checkpoint"]["reused_frames"],job["checks"]["frames"],flush=True)


def run(corrupt=False,encode=False):
    root=Path("tmp")/("restart-"+uuid.uuid4().hex)
    root.mkdir(parents=True)
    cmd=[sys.executable,"-X","utf8",str(Path(__file__).resolve()),str(root)]
    proc=subprocess.Popen([*cmd,"new"])
    try:
        until=time.monotonic()+160
        while time.monotonic()<until:
            if proc.poll() is not None:
                raise RuntimeError("Worker exited before interruption")
            if (root/"key.txt").exists():
                key=(root/"key.txt").read_text()
                folder=root/".resume"/key
                path=folder/"job.json"
                if path.exists():
                    meta=json.loads(path.read_text(encoding="utf8"))
                    if encode:
                        if "render" in meta["stages"] and list(folder.glob("?*movie.mp4")):
                            break
                    elif len(meta["blocks"])>=2:
                        break
            time.sleep(.04)
        else:
            raise TimeoutError("No checkpoint received")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    print("Stopped own worker",proc.pid,proc.returncode,flush=True)
    count=sum(b["frames"] for b in json.loads(path.read_text(encoding="utf8"))["blocks"])
    if corrupt:
        (folder/"chunk0001.mkv").write_bytes(b"truncated")
        count=60
    subprocess.run([*cmd,"resume"],check=True,timeout=220)
    record=json.loads((root/(key+".json")).read_text(encoding="utf8"))
    assert record["checkpoint"]["reused_frames"]==count
    if encode:
        assert count==record["checks"]["frames"]
    assert len(record["checkpoint"]["completed"])==8
    assert record["checks"]["pickup"]["held_frames"]>0
    assert not folder.exists()
    print("PASS",root,record["checks"]["pickup"],flush=True)


if __name__=="__main__":
    if len(sys.argv)==3:
        worker(Path(sys.argv[1]),sys.argv[2])
    else:
        run("--corrupt" in sys.argv,"--encode" in sys.argv)
