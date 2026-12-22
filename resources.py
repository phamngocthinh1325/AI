"""Windows resource sampling. No dependency on CUDA for inference."""
import ctypes as ct
import gc
import os
import shutil
import subprocess
import time

MB = 1024**2


# Windows x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation = 9.
class _BasicLimits(ct.Structure):
    _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64),
                ("flags", ct.c_uint32), ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t),
                ("active_limit", ct.c_uint32), ("affinity", ct.c_size_t),
                ("priority", ct.c_uint32), ("scheduling", ct.c_uint32)]


class _ExtendedLimits(ct.Structure):
    _fields_ = [("basic", _BasicLimits), ("io_counters", ct.c_uint64 * 6),
                ("process_limit", ct.c_size_t), ("job_limit", ct.c_size_t),
                ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t)]


def _process_limit():
    limits = _ExtendedLimits()
    if ct.windll.kernel32.QueryInformationJobObject(None, 9, ct.byref(limits), ct.sizeof(limits), None):
        if limits.basic.flags & 0x100:  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
            return limits.process_limit
    return None


def memory():
    if os.name != "nt":
        return {}
    info = (ct.c_ulonglong*8)()
    info[0] = ct.sizeof(info)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(info)):
        return {}
    # PROCESS_MEMORY_COUNTERS_EX has two DWORDs then nine SIZE_Ts on x64.
    counters = (ct.c_size_t*10)()
    counters[0] = ct.sizeof(counters)
    result = dict(total_mb=info[1]//MB, available_mb=info[2]//MB)
    if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(counters),ct.sizeof(counters)):
        result.update(rss_mb=counters[2]//MB,private_mb=counters[9]//MB)
        limit = _process_limit()
        if limit is not None:
            remaining = max(0, limit - counters[9]) // MB
            result.update(process_limit_mb=limit // MB, process_headroom_mb=remaining)
    return result


def cpu_clock():
    counters=[ct.c_ulonglong() for _ in range(3)]
    if os.name=="nt" and ct.windll.kernel32.GetSystemTimes(*[ct.byref(x) for x in counters]):
        return [x.value for x in counters]
    return [0,0,0]


def gpu():
    out={}
    if shutil.which("nvidia-smi"):
        try:
            data=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits"],timeout=4,text=True,stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            name,total,free,load=data.splitlines()[0].split(",")
            out.update(nvidia=name.strip(),vram_mb=int(total),free_vram_mb=int(free),gpu_pct=int(load))
        except (OSError,IndexError,ValueError,subprocess.SubprocessError):
            pass
    return out


def budget(snapshot, *, ram=512, vram=0):
    if snapshot.get("process_headroom_mb", ram) < ram:
        raise MemoryError("Giới hạn RAM của tiến trình không đủ để dựng tiếp.")
    if snapshot.get("available_mb",ram)<ram:
        raise MemoryError("Thiếu RAM để dựng tiếp.")
    if vram and snapshot.get("free_vram_mb",0)<vram:
        raise RuntimeError("Không đủ VRAM khả dụng. Đã giữ mốc dựng gần nhất.")


def check_ram():
    sample=memory()
    if min(sample.get("available_mb", 1024), sample.get("process_headroom_mb", 1024)) < 512:
        gc.collect()
        budget(memory())


class Monitor:
    def __init__(self):
        self.cpu=cpu_clock()
        self.start=time.monotonic()
        self.gpu=gpu()
        self.last=self.start
        self.process=time.process_time()

    def read(self):
        now=time.monotonic()
        if now-self.start>10:
            self.gpu=gpu()
            self.start=now
        cpu=cpu_clock()
        idle,kernel,user=[a-b for a,b in zip(cpu,self.cpu)]
        elapsed=max(.0001,now-self.last)
        current=time.process_time()
        item=dict(**memory(),**self.gpu,seconds=round(elapsed,3),
                  system_cpu_pct=round(100*(1-idle/(kernel+user)),1) if kernel+user else None,
                  process_cpu_pct=round(100*(current-self.process)/elapsed/(os.cpu_count() or 1),2))
        self.cpu,self.last,self.process=cpu,now,current
        return item
