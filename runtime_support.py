"""Small, bounded recovery helpers for local I/O and FFmpeg."""
from contextlib import contextmanager
import errno
import logging
import subprocess
import threading
import time


log = logging.getLogger("ai.runtime")


def retry_io(operation, *, attempts=3, timeout_retry=False):
    """Only replay a read or an atomic local operation, never a render."""
    for attempt in range(attempts):
        try:
            return operation()
        except subprocess.TimeoutExpired:
            if not timeout_retry or attempt + 1 >= attempts:
                raise
        except OSError as exc:
            transient = (exc.errno in (errno.EINTR, errno.EAGAIN) or
                         getattr(exc, "winerror", None) in (32, 33))
            if not transient or attempt + 1 >= attempts:
                raise
        delay = .25 * 2**attempt
        log.warning("Temporary I/O failure, retrying in %.2fs", delay)
        time.sleep(delay)


@contextmanager
def encoder_guard(proc, seconds=120):
    """Monitor the blocking stdin pipe, not just FFmpeg's final wait()."""
    stop = threading.Event()
    expired = threading.Event()
    last = time.monotonic()

    def heartbeat():
        nonlocal last
        last = time.monotonic()

    def monitor():
        while not stop.wait(min(1., seconds / 4)):
            if time.monotonic() - last > seconds:
                if proc.poll() is None:
                    expired.set()
                    proc.kill()
                return

    monitor_thread = threading.Thread(target=monitor, name="encoder-watch", daemon=True)
    monitor_thread.start()
    try:
        yield heartbeat
    finally:
        stop.set()
        monitor_thread.join()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if expired.is_set():
            raise TimeoutError("FFmpeg không nhận thêm khung hình. Hãy thử chế độ Bản nháp.")
