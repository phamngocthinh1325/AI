"""Head rotation stress test on calibrated studio plates. Run with python -m pilot.check_hair."""
import json
from dataclasses import replace

import numpy as np
from PIL import Image, ImageOps
import moderngl as gl

import actor_layers
import everyday
import motion
import scenes
from prepare_models import ROOT


def check(cam, shot):
    cam.load(shot)
    cam.draw(0., 0, 0., (0., 0.), scenes.Expression())
    p = cam.program
    p["camera"] = (0., 0., 0.)
    im = ImageOps.fit(shot.image, cam.size, Image.Resampling.LANCZOS)
    mask = np.asarray(actor_layers._refine(im, scenes.predict("u2netp", im, (320, 320))))
    # Dilate independently of the runtime room matte.
    h, w = mask.shape
    valid = np.pad((mask >= 3).astype(int), 25)
    integral = np.pad(valid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    covered = integral[51:, 51:] + integral[:-51, :-51] - integral[:-51, 51:] - integral[51:, :-51]
    bg = (covered == 0) & (np.arange(h)[:, None] < 460)

    def frame(sign):
        p["turn"] = (0., sign*.12, sign*.045)
        cam.fbo.clear()
        getattr(cam, "draw_actor", cam.mesh.render)()
        data = cam.fbo.read(components=3, alignment=1)
        return np.frombuffer(data, np.uint8).reshape(h, w, 3)[::-1].astype("i2")

    err = abs(frame(-1) - frame(1)).max(2)
    x, y, span, _ = np.array(shot.landmarks(shot.mouth)) * (w/720)
    yy, xx = np.indices(mask.shape)
    scalp = (mask > 245) & (np.asarray(im.convert("L")) < 100) & (yy < y-2.7*span) & (abs(xx-x) < span)
    yy, xx = np.where(scalp)
    assert len(xx) and bg.any()
    uv = (np.vstack(([x, y], np.column_stack((xx, yy))))/[w, h]).astype("f4")
    prog = cam.ctx.program(vertex_shader=motion.VERT, varyings=["gl_Position"])
    vert = cam.ctx.buffer(uv)
    vao = cam.ctx.vertex_array(prog, [(vert, "2f", "uv")])
    buf = cam.ctx.buffer(reserve=len(uv)*16)
    for key in prog:
        if key in p and hasattr(p[key], "value"):
            prog[key].value = p[key].value

    def rotate(sign):
        prog["turn"] = (0., 0., sign*.045)
        vao.transform(buf, mode=gl.POINTS, vertices=len(uv))
        xyzw = np.frombuffer(buf.read(), dtype="f4").reshape(-1, 4)
        return xyzw[:, 0]*(w/2)/xyzw[:, 3]

    dx = rotate(1) - rotate(-1)
    ratio = (dx[1:]-dx[0])/(-2*np.sin(.045)*(y-yy))
    for resource in (vao, buf, vert, prog):
        resource.release()
    return dict(background=int(bg.sum()), changed=int((err[bg] > 2).sum()),
                moving_actor=int((err[mask > 252] > 2).sum()), scalp=len(xx),
                under_80_pct=round(100*float((ratio < .8).mean()), 3),
                median_follow=round(float(np.median(ratio)), 4))


def evaluate():
    with Image.open(ROOT/"static/linh.png") as src:
        front = motion.wearer(src.convert("RGB"), "top", "")
    with Image.open(ROOT/"assets/hand.png") as src:
        palm = motion.wearer(src.convert("RGB"), "tech", "")
    cam = scenes.Camera((540, 960))
    try:
        return {name: check(cam, shot) for name, shot in (
            ("front", front), ("minh", everyday.host()), ("hand", palm),
            ("wardrobe", replace(front, direction={"wardrobe": True})))}
    finally:
        cam.close()


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
