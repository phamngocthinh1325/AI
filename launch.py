"""Open a running local instance or start a new one."""

import http.client
import os
from contextlib import ExitStack
from pathlib import Path
import sys
import webbrowser

URL = "http://127.0.0.1:7860/"
MOTION_MODELS = {"LINH_BODY_MODEL": "balanced", "LINH_LIP_MODEL": "refined",
                 "LINH_REACH_MODEL": "adaptive"}


def running():
    con = http.client.HTTPConnection("127.0.0.1", 7860, timeout=2)
    try:
        con.request("GET", "/")
        return b"Linh Studio" in con.getresponse().read(4096)
    except (OSError, http.client.HTTPException):
        return False
    finally:
        con.close()


def choose_files():
    import tkinter as tk
    from tkinter.filedialog import askopenfilenames
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        return askopenfilenames(parent=root, title="Chọn 1 đến 5 ảnh của một sản phẩm",
                                filetypes=[("Ảnh sản phẩm", "*.jpg *.jpeg *.png *.webp")])
    finally:
        root.destroy()


def open_photos(paths):
    if not paths:
        return
    if len(paths) > 5:
        raise ValueError("Chọn tối đa 5 ảnh của cùng một sản phẩm.")
    files = [Path(path) for path in paths]
    for file in files:
        if file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or file.stat().st_size > 10*1024*1024:
            raise ValueError("Chỉ nhận JPG, PNG hoặc WebP tối đa 10 MB mỗi ảnh.")
    online = running()
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open("rb")) for p in files]
        if online:
            import requests
            with requests.Session() as session:
                session.trust_env = False
                result = session.post(URL + "api/create", headers={"X-Linh-Studio": "1"},
                                      files=[("images", (p.name, f)) for p, f in zip(files, streams)],
                                      timeout=45, allow_redirects=False)
            if result.status_code != 202:
                raise RuntimeError(result.json().get("error", "Chưa mở được ảnh."))
            url = URL + "#job=" + result.json()["id"]
            print(url, flush=True)
            webbrowser.open(url)
            return
        import ai
        images = ai.load_photos(streams)
    ai.prepare()
    ai.serve(7860, True, images)


if __name__ == "__main__":
    if sys.argv[1:2] in (["--motion"],["--motion2"],["--motion3"]):
        if running():
            sys.exit("Linh Studio đang chạy. Hãy hoàn tất các video, đóng phiên cũ rồi mở lại bản Motion.")
        os.environ.update(MOTION_MODELS)
        os.environ["LINH_KINETIC"]="1" if sys.argv[1] in ("--motion2","--motion3") else "0"
        os.environ["LINH_ACTIONS"]="3" if sys.argv[1]=="--motion3" else "0"
        del sys.argv[1]
        from ai import main
        main()
    elif sys.argv[1:2] == ["--pick"]:
        try:
            open_photos(sys.argv[2:] or choose_files())
        except (OSError, ValueError, RuntimeError) as exc:
            sys.exit(str(exc))
    elif running():
        webbrowser.open(URL)
    else:
        from ai import main
        main()
