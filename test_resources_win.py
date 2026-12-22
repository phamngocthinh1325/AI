"""Windows integration probes. Only a dedicated child gets a small memory cap."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import resources as r


def _limited_ram():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ct.c_void_p
    handle = ct.c_void_p(kernel.CreateJobObjectW(None, None))
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        baseline = r.memory()
        limits = r._ExtendedLimits()
        limits.basic.flags = 0x100
        limits.process_limit = (baseline["private_mb"] + 12) * r.MB
        if not kernel.SetInformationJobObject(handle, 9, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())
        if not kernel.AssignProcessToJobObject(handle, ct.c_void_p(-1)):
            raise ct.WinError(ct.get_last_error())
        limited = r.memory()
        if not (3 <= limited["process_headroom_mb"] < 16):
            raise AssertionError(limited)
        try:
            r.check_ram()
        except MemoryError as error:
            if "tiến trình" not in str(error):
                raise
        else:
            raise AssertionError("RAM guard missed OS process limit")
        # Never request more than 24 MiB, even if the OS limit fails.
        block = bytearray(3 * r.MB)
        peak = r.memory()
        del block
        released = r.memory()
        if released["private_mb"] >= peak["private_mb"]:
            raise AssertionError((peak, released))
        try:
            bytearray(24 * r.MB)
        except MemoryError:
            return dict(guard=True, os_denied_mb=24, limited=limited,
                        peak_mb=peak["private_mb"], released_mb=released["private_mb"])
        raise AssertionError("Unexpectedly allocated beyond process memory limit")
    finally:
        kernel.CloseHandle(handle)


def _cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise AssertionError("Must hide CUDA before importing runtime")
    try:
        driver = ct.WinDLL("nvcuda.dll")
    except OSError:
        status = "no driver"
    else:
        status = driver.cuInit(0)
        count = ct.c_int()
        if status == 0:
            status = driver.cuDeviceGetCount(ct.byref(count))
        if status not in (0, 100) or count.value != 0:
            raise AssertionError((status, count.value))
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image
    import products
    r.check_ram()
    net = products.session("image.onnx")
    with Image.open(Path(__file__).parent / "static" / "headphones.png") as image:
        vec = products.Recognizer.features(SimpleNamespace(vision=net), [image.convert("RGB")])
    if not np.isfinite(vec).all() or not np.isclose(np.linalg.norm(vec), 1):
        raise AssertionError("Invalid feature vector")
    return dict(cuda_status=status, providers=net.get_providers(), features=vec.size)


def _child(mode):
    env = dict(os.environ, PYTHONUTF8="1")
    if mode == "--cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()), mode],
                           env=env, timeout=90, encoding="utf-8", capture_output=True)
    if child.returncode:
        raise AssertionError(f"{child.returncode} {child.stderr} {child.stdout}")
    print(child.stdout.strip())
    return json.loads(child.stdout)


@unittest.skipUnless(os.name == "nt" and ct.sizeof(ct.c_void_p) == 8, "Requires Windows x64")
class ResourceTests(unittest.TestCase):
    def test_windows_memory_limit(self):
        result = _child("--ram")
        self.assertTrue(result["guard"])
        self.assertEqual(result["os_denied_mb"], 24)

    def test_hidden_cuda_cpu_inference(self):
        from prepare_models import MODELS
        if not (MODELS / "image.onnx").is_file():
            self.skipTest("Local image.onnx missing")
        result = _child("--cpu")
        self.assertEqual(result["providers"], ["CPUExecutionProvider"])
        self.assertGreater(result["features"], 0)

    def test_live_vram_guard(self):
        snap = r.gpu()
        if not snap:
            self.skipTest("No NVIDIA measurements")
        print(snap)
        with self.assertRaisesRegex(RuntimeError, "VRAM"):
            r.budget(snap, ram=0, vram=snap["free_vram_mb"] + 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--ram"]:
        print(json.dumps(_limited_ram()))
    elif sys.argv[1:] == ["--cpu"]:
        print(json.dumps(_cpu()))
    else:
        unittest.main(verbosity=2)
