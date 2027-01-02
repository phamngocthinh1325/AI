"""Offline product placement and camera movement through depth-estimated scenes."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from interaction import Arm
from motion import VERT, FRAG, Action, Expression, wearer, example, drive
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from prepare_models import ROOT
from products import session
from presentation import SIZE, placement, isolate, with_host, original, insert, detail_path

sys.path.insert(0, str(ROOT / ".deps"))
import moderngl as gl

ASSETS = ROOT / "assets"


@lru_cache(maxsize=2)
def model(name):
    return session(name + ".onnx")


def predict(name, image, size):
    net = model(name)
    pixels = np.asarray(image.resize(size, Image.Resampling.BICUBIC), "f4") / 255.
    pixels -= np.array([.485, .456, .406], "f4")
    pixels /= np.array([.229, .224, .225], "f4")
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
    pred = net.run(None, {net.get_inputs()[0].name: tensor})[0].squeeze()
    return (pred - pred.min()) / max(np.ptp(pred), 1e-6)


def place(base, piece, x, y, shadow=6):
    mask = piece.getchannel("A")
    shade = mask.filter(ImageFilter.GaussianBlur(shadow)).point(lambda n: n*.28)
    base.paste((48, 26, 30), (x+2, y+shadow, x+2+piece.width, y+shadow+piece.height), shade)
    base.paste(piece, (x, y), mask)


def fit_top(piece, size):
    """Register a straight-on flat lay to the shoulder, cuff and waist landmarks."""
    src = np.array(piece.resize((800, 800), Image.Resampling.LANCZOS))
    mask = src[:, :, 3] > 100
    # Estimate the central hem separately from the sleeves.
    rows = np.where(mask[:, 320:480].mean(axis=1) > .5)[0]
    hem = int(rows[-1]) if len(rows) else 799
    height = min(1000, round(735*799/max(hem, 580)))
    w = size[0]
    dest = np.zeros((height, w, 4), "uint8")
    targets = [0, 48, 90, 150, 280, 370, 525, 710, 920]
    right = 799-np.argmax(mask[:, ::-1], axis=1)
    left = np.argmax(mask, axis=1)
    for y in range(height):
        sy = min(799, round((y/height)*799))
        extent = np.interp(y, targets, [117, 330, 386, 404, 413, 399, 395, 400, 418])
        if sy < hem:
            a, b = left[sy], right[sy]
        else:
            a, b = 0, 799
        if b <= a:
            continue
        # Contract the neckline, preserve the width of the placket.
        xx = np.arange(w) - (w/2+14-y*.021)
        u = np.interp(xx, [-extent, -extent*.46, 0, extent*.46, extent],
                     [a, .54*400+.46*a, 400, .54*400+.46*b, b])
        valid = abs(xx) < extent
        dest[y, valid] = src[sy, np.clip(u[valid].round().astype(int), 0, 799)]
        if y < 100:
            dest[y, (xx/133)**2 + ((y+12)/89)**2 < 1, 3] = 0
    return Image.fromarray(dest)


def garment(base, piece, group):
    # Front-view templates are measured in the original 941 x 1672 studio coordinates.
    # The hem, shoulders and waist stay fixed in scene space as the camera moves.
    width, height, top = {"top": (878, 802, 673), "outfit": (477, 1090, 297),
                          "bottom": (347, 904, 587)}[group]
    if group == "bottom" and piece.height / piece.width < 1.24:
        height = 392
    x = (base.width-width)//2
    fabric = fit_top(piece, (width, height)) if group == "top" else piece.resize((width, height), Image.Resampling.LANCZOS)
    height = fabric.height
    # Preserve knit and pattern detail while picking up light from the studio.
    u = np.arange(width) / width
    light = .91 + .13*np.cos(4*(u-.36)) - .065*np.exp(-((u-.78)/.08)**2)
    under = base.crop((x, top, x+width, top+height)).convert("L")
    folds = np.array(under, float) - np.array(under.filter(ImageFilter.GaussianBlur(10)), float)
    data = np.array(fabric)
    data[:, :, :3] = np.clip(data[:, :, :3] * (light+np.clip(folds/290,-.08,.08))[:, :, None], 0, 255)
    place(base, Image.fromarray(data), x, top)
    return base


def presented(piece, group, name, *, palm_bounds=(315,436)):
    if group in {"top", "bottom", "outfit"}:
        source = ROOT/"static/linh.png" if group == "top" else ASSETS/"body.png"
        base = Image.open(source).convert("RGB").resize((941, 1672))
        return garment(base, piece, group)
    if group == "accessory" and ("kính" in name.lower() or "mũ" in name.lower()):
        base = Image.open(ROOT/"static/linh.png").convert("RGB").resize((941, 1672))
        if "kính" in name.lower():
            piece = piece.resize((350, 133), Image.Resampling.LANCZOS)
            place(base, piece, 316, 371, 3)
        else:
            piece = piece.resize((547, 327), Image.Resampling.LANCZOS)
            place(base, piece, 214, 24)
        return base
    if group == "headphones":
        base = Image.open(ROOT/"static/linh.png").convert("RGB").resize((941, 1672))
        # Keep the face visible through the headband of a front-view cutout.
        cans = piece.resize((481, 505), Image.Resampling.LANCZOS)
        matte = cans.getchannel("A")
        ImageDraw.Draw(matte).ellipse((94, 97, 387, 590), fill=0)
        cans.putalpha(matte.filter(ImageFilter.GaussianBlur(2)))
        place(base, cans, 246, 80)
        return base
    base = Image.open(ASSETS / "hand.png").convert("RGB").resize((941, 1672))
    piece = ImageOps.contain(piece, palm_bounds, Image.Resampling.LANCZOS)
    shadow = Image.new("L", base.size)
    half=min(94,max(22,piece.width//2))
    ImageDraw.Draw(shadow).ellipse((755-half,962,755+half,990),fill=98)
    base.paste((48, 26, 30), (0, 0, *base.size), shadow.filter(ImageFilter.GaussianBlur(13)))
    place(base, piece, 755-piece.width//2, 985-piece.height)
    return base


def sample_shots(sample):
    """Each demo has four bespoke, product-specific camera views."""
    sheet = Image.open(ASSETS / f"{sample}.png").convert("RGB")
    w, h = sheet.width//2, sheet.height//2
    for x, y in [(0, 0), (w, 0), (0, h), (w, h)]:
        yield sheet.crop((x+2, y+2, x+w-2, y+h-2))


def plates(images, group, name, sample, presentation="auto", report=None, *, size=SIZE, faithful=False):
    if sample:
        examples = example(list(sample_shots(sample)), sample)
        if not images:
            return examples
        # Same presenter, hair and outfit in the return shot.
        first = examples[0]
        if report:
            report("sample")
        end = closer(first)
        return [first,original(images[0],size=size),original(images[0],True,size,detail=sample),end]
    mode = placement(group, name, presentation)
    if faithful and mode == "wear":
        # A single photograph gives no reliable view of the hidden surfaces.
        mode = "table"
    piece = None if mode == "photo" else isolate(images[0], predict)
    if piece is None:
        mode = "photo"
    if report:
        report(mode)
    if mode == "photo":
        first = with_host(images[0],mode,size)
        close = original(images[0],close=True,size=size)
    elif mode in ("table", "floor"):
        first, close = with_host(piece,mode,size), insert(piece,group,size)
    else:
        first, close = on_body(piece, "palm" if mode == "palm" else group, name, group)
    originals = [original(im,size=size) for im in images]
    if mode in ("table","floor") and len(images)==1 and piece.info.get("source_box"):
        # Map the measured source bounding box onto its position on the
        # detail plate. Move the whole photograph, never individual vertices.
        im = images[0]
        left,top,right,bottom = piece.info["source_box"]
        fit = min(588/im.width,700/im.height)
        origin = np.array([360.,min(555.,854.-im.height*fit/2)])
        delta = np.array([left+right-im.width,top+bottom-im.height])*.5*fit
        into = min(590/piece.width,694/piece.height)/fit
        if 1.02<into<2.65:
            originals[0] = replace(originals[0],detail_view=(float(into),*(origin+delta)))
    end = closer(first) if faithful and first.overlay is not None else first
    return [first, *originals, close, end]


def closer(shot):
    # Reuse pixels and calibration from this very portrait. A new crop of
    # the presenter never causes a product to float in front of the face.
    w,h = shot.image.size
    x,y,diameter,_ = shot.mouth
    width = min(w, round(diameter*7.4))
    height = min(h,round(width*16/9))
    left = max(0,min(w-width,round(x-width*.52)))
    top = max(0,min(h-height,round(y-height*.385)))
    crop = shot.crop((left,top,left+width,top+height))
    return replace(crop, overlay=None,gesture=1)


def on_body(piece, group, name, category, *, fitted=None):
    if group == "accessory":
        # This branch is reached only for headwear or eyewear.
        name = "kính" if any(k in name.casefold() for k in ("kính", "glasses")) else "mũ"
    frame = presented(piece, group, name) if fitted is None else fitted
    first = wearer(frame, group, name)
    if group in ("outfit", "bottom") or (group == "accessory" and name == "mũ"):
        return first, insert(piece, group)
    center = {"top": (.5, .54),
              "headphones": (.51, .24)}.get(group, (.94, .48))
    if group == "accessory" and any(t in name.lower() for t in ("mũ", "kính")):
        center = (.5, .25)
    zoom = .86 if first.gesture == 2 else .69
    w, h = int(first.image.width*zoom), int(first.image.height*zoom)
    box = (round((first.image.width-w)*center[0]), round((first.image.height-h)*center[1]))
    gesture = {"headphones": "ear"}.get(group, "")
    contact = (0., 0.)
    if group == "top":
        # Flat-lay long sleeves extend below the torso hem or to its sides.
        alpha = np.asarray(piece.getchannel("A").resize((100, 100))) > 128
        lower = alpha[76:95]
        long_sleeves = lower[:, 40:60].mean() < .6 or lower[:, :12].mean() > .3
        gesture = "collar" if long_sleeves else "neckline"
    if first.gesture == 2:
        gesture = "point"
        width, height = ImageOps.contain(piece, (315, 436)).size
        path = detail_path(piece, category)
        u, v = path[0] if path else (.32, .56)
        contact = (755+(u-.5)*width, 985+(v-1.)*height)
    if group == "accessory" and "kính" in name.lower():
        gesture = "ear"
    close = first.crop((*box, box[0]+w, box[1]+h), gesture, contact)
    if first.gesture == 2 and path:
        u, v = path[-1]
        end = (755+(u-.5)*width-box[0], 985+(v-1.)*height-box[1], 0., 0.)
        close = replace(close, trace=(close.contact, close.landmarks(end)[:2]))
    return first, close


# Accumulate subframes in linear light only during a fast reach. The final
# pass converts the exposure back to display RGB before the usual readback.
SCREEN_VERTEX = """
#version 330
out vec2 uv;
void main() {
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
EXPOSURE_FRAGMENT = """
#version 330
uniform sampler2D frame;
uniform bool finish;
in vec2 uv;
out vec4 color;
void main() {
    vec3 rgb=texture(frame,uv).rgb;
    color=vec4(finish ? sqrt(max(rgb,vec3(0.))) : rgb*rgb*.2,1.);
}
"""


def lip_seam(image, point):
    """Measure the closed lip contour in this exact frame, including close-ups."""
    x, y, width, angle = point
    if width <= 0.:
        return np.zeros(128, "f4")
    a, b = np.cos(angle+.053)*width/65., np.sin(angle+.053)*width/65.
    patch = image.transform((128, 32), Image.Transform.AFFINE,
                            (a, -b, x-64*a+16*b, b, a, y-64*b-16*a), Image.Resampling.BICUBIC)
    rgb = np.asarray(patch, "f4")
    column = np.arange(128)-63.5
    z = np.arange(32)[:, None]-15.5
    prior = 2.-.0045*column**2
    # Dark red values track the seam, while the spatial prior rejects nostrils.
    cost = rgb[...,1]+.34*rgb[...,0]+.64*(z-prior)**2
    p = np.exp((cost.min(0)-cost)/9.)
    line = (z*p).sum(0)/p.sum(0)
    line[:34], line[94:] = line[34], line[93]
    return np.convolve(line, np.array([1,2,3,4,3,2,1])/16., "same").astype("f4")


class Camera:
    def __init__(self, size=SIZE):
        self.size = size
        self.ctx = ctx = gl.create_standalone_context(require=330)
        self.program = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.program["actorRoom"] = 13
        self.program["looseLocks"] = 14
        self.lock_texture = None
        self.lock_mesh = None
        self.has_locks = False
        self.room = None
        self.program["displayLayer"] = 6
        self.layer = ctx.texture(self.size, 4)
        self.program["seam"] = 7
        self.seam = ctx.texture((128,1), 1, dtype="f4")
        self.program["headMap"] = 8
        self.head = ctx.texture((192,192), 1, dtype="f4")
        with np.load(Path(__file__).with_name("assets") / "head_geometry.npz", allow_pickle=False) as data:
            self.surfaces = {key: data[key] for key in data.files}
        self.program["scene"] = 0
        self.program["depth_map"] = 1
        self.program["mouthAtlas"] = 2
        self.program["eyeAtlas"] = 3
        with np.load(Path(__file__).with_name("assets") / "expressions.npz", allow_pickle=False) as atlas:
            self.expressions = {key: atlas[key] for key in atlas.files}
        self.mouth = ctx.texture_array((128, 92, 7), 3)
        self.eyes = ctx.texture_array((200, 88, 3), 3)
        self.portrait = None
        self.cache = {}
        w,h = self.size[0]//4,self.size[1]//4
        uv = np.stack(np.meshgrid(np.linspace(0,1,w), np.linspace(0,1,h)), axis=-1).astype("f4")
        ids = np.arange(w*h, dtype="u4").reshape(h,w)[:-1,:-1]
        triangles = np.stack([ids,ids+w,ids+1, ids+1,ids+w,ids+w+1], -1)
        self.vertices, self.indices = ctx.buffer(uv), ctx.buffer(triangles)
        self.mesh = ctx.vertex_array(self.program, [(self.vertices, "2f", "uv")], self.indices)
        self.arm = None
        self.shutter = None
        self.follow = None
        self.zoom_target = None
        self.fbo = ctx.simple_framebuffer(self.size, components=4)
        self.fbo.use()
        ctx.enable(gl.DEPTH_TEST)
        self.rgb = ctx.texture(self.size, 3)
        self.depth = ctx.texture((252,448), 1, dtype="f4")
        for tex in [self.rgb, self.depth, self.mouth, self.eyes, self.layer, self.head]:
            tex.repeat_x = tex.repeat_y = False

    def load(self, shot, action=None):
        self.action = action
        self.direction = shot.direction
        self.program["supportMove"] = (0.,0.,0.,0.)
        self.lens = shot.detail_view if shot.gesture==13 or shot.coordinated_wear else ()
        if shot.portrait=="minh" and "minh" not in self.surfaces:
            with np.load(Path(__file__).with_name("assets")/"minh_face.npz",allow_pickle=False) as data:
                for k in ("minh","minh_pivot"):
                    self.surfaces[k] = data[k]
                for k in ("minh_mouth","minh_eyes"):
                    self.expressions[k] = data[k]
        self.arm = Arm(self.ctx, self.vertices, self.indices, shot.interaction, shot) if shot.interaction else None
        self.program["lips"] = shot.landmarks(shot.mouth)
        surface = shot.surface or shot.portrait or "front"
        self.head.write(self.surfaces[surface])
        self.head.use(8)
        pivot = tuple(self.surfaces[surface+"_pivot"])
        self.program["ear"] = pivot
        if self.arm:
            self.arm.prog["ear"] = pivot
        prefix = shot.portrait + "_" if shot.portrait else ""
        if prefix + "mouth" not in self.expressions:
            # An older studio installation may only have the frontal portrait.
            prefix = ""
        if prefix != self.portrait:
            lips = self.expressions[prefix+"mouth"]
            if len(lips)==4:
                lips = lips[[0,1,2,2,3,2,1]]
            self.mouth.write(lips.tobytes())
            self.eyes.write(self.expressions[prefix+"eyes"].tobytes())
            center = lips[4,36:48,60:68,1].mean(axis=1)
            self.program["cavity"] = float(36+center.argmin()+.5)
            self.portrait = prefix
        eyes = shot.landmarks(shot.eyes)
        self.program["eyes"] = eyes if prefix or not shot.portrait else (0., 0., 0., 0.)
        self.wearing = shot.coordinated_wear
        for shader in (self.program,self.arm.prog) if self.arm else (self.program,):
            shader["coordinatedWear"] = self.wearing
            shader["fabric"] = (0.,0.,0.)
            shader["framing"] = self.lens or (0.,0.,0.)
        self.gesture = shot.gesture
        self.program["gesture"] = shot.gesture
        # A supported phone is drawn in the hand pass after the presenter.
        # Neither the studio layer nor the free arm should reuse its matte.
        handheld = self.gesture == 12 and bool(shot.grasp)
        self.program["hasItem"] = shot.overlay is not None and not handheld
        if handheld:
            self.layer.write(bytes(self.size[0]*self.size[1]*4))
        elif shot.overlay is not None:
            overlay = shot.overlay if shot.overlay.size==self.size else shot.overlay.resize(self.size,Image.Resampling.LANCZOS)
            self.layer.write(overlay.tobytes())
        self.layer.use(6)
        from actor_layers import registered, prepare
        # Unregistered legacy interaction crops have no full-stage calibration.
        separate = bool(registered(shot) and
                        (shot.direction or not (shot.source_id and shot.interaction)))
        # A checkpoint restores landmarks as JSON arrays, unlike fresh tuples.
        key = (id(shot.image), self.gesture, separate, tuple(shot.mouth), shot.portrait)
        for name, value in (("lag",(0.,)*4), ("cervical",(0.,)*3), ("chest",(0.,)*3)):
            self.program[name] = value
        if key not in self.cache:
            im = ImageOps.fit(shot.image, self.size, Image.Resampling.LANCZOS)
            depth = predict("depth", im, (252, 448)) if shot.gesture else np.zeros((448, 252), "f4")
            # A softer silhouette keeps fine hair from tearing as the neck rotates.
            depth = Image.fromarray((depth*255).astype("uint8")).filter(ImageFilter.GaussianBlur(3))
            x,y,w,tilt = shot.landmarks(shot.mouth)
            s = self.size[0]/720
            seam = lip_seam(im,(x*s,y*s,w*s,tilt))
            room = locks = None
            if separate:
                plate = prepare(im, shot, predict, layers=True)
                if plate is not None:
                    im, background, locks = plate
                    room = background.tobytes()
            self.cache[key] = (shot.image, im.tobytes(), np.asarray(depth, "f4") / 255., seam, room, locks)
        _, rgb, depth, seam, room, locks = self.cache[key]
        self.program["registeredHead"] = room is not None
        if self.arm:
            self.arm.prog["registeredHead"] = room is not None
        self.program["chainBlend"] = 0.
        self.has_locks = locks is not None
        if locks:
            bounds, dimensions, pixels = locks
            self.program["lockBox"] = bounds
            if self.lock_texture is None or self.lock_texture.size != dimensions:
                if self.lock_texture is not None:
                    self.lock_texture.release()
                self.lock_texture = self.ctx.texture(dimensions, 4)
                self.lock_texture.repeat_x = self.lock_texture.repeat_y = False
            self.lock_texture.write(pixels)
            if self.lock_mesh is None:
                # Low-cost grid for the cropped ribbons only.
                grid = np.stack(np.meshgrid(np.linspace(0,1,33),np.linspace(0,1,49)), -1).astype("f4")
                ids = np.arange(33*49,dtype="u4").reshape(49,33)[:-1,:-1]
                tris = np.stack([ids,ids+33,ids+1,ids+1,ids+33,ids+34],-1)
                self.lock_mesh = self.ctx.vertex_array(self.program,
                    [(self.ctx.buffer(grid), "2f", "uv")], self.ctx.buffer(tris))
        self.program["splitActor"] = room is not None
        if room is not None:
            if self.room is None:
                self.room = self.ctx.texture(self.size, 4)
                self.room.repeat_x = self.room.repeat_y = False
            self.room.write(room)
            self.room.use(13)
        self.seam.write(seam)
        self.seam.use(7)
        self.rgb.write(rgb)
        self.depth.write(depth)
        self.rgb.use(0)
        self.depth.use(1)
        self.mouth.use(2)
        self.eyes.use(3)

    def _draw_pose(self, f, i, seconds, pose, expression, action):
        drive(self.program, seconds, f, i, pose, expression, self.arm, self.gesture, action)
        if self.follow is not None and (self.wearing or self.gesture in (13,14,15)):
            from filming import guide
            guide(self,seconds,f,action)
        self.program["screenShift"] = (0.,0.)
        if self.zoom_target is not None and self.gesture==0 and self.arm is None:
            mix,target,dx,dy = self.zoom_target
            depth = self.program["camera"].value[2]
            new_depth = depth+mix*(target-depth)
            self.program["camera"] = (0.,0.,new_depth)
            margin = max(0.,new_depth/(2.1-new_depth)-.006)
            self.program["screenShift"] = tuple(np.clip([dx*mix,dy*mix],-margin,margin))
        self.draw_actor()
        if self.arm:
            self.arm.draw()

    def draw_actor(self):
        self.mesh.render()
        if not self.has_locks:
            return
        # Premultiplied coverage, before the hand and phone passes.
        self.lock_texture.use(14)
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
        self.program["locksPass"] = True
        try:
            self.lock_mesh.render()
        finally:
            self.program["locksPass"] = False
            self.ctx.enable_only(gl.DEPTH_TEST)

    def _setup_shutter(self):
        ctx = self.ctx
        self.shutter = ctx.framebuffer(ctx.texture(self.size, 4), ctx.depth_renderbuffer(self.size))
        self.exposure = ctx.framebuffer(ctx.texture(self.size, 4, dtype="f2"))
        self.combine = ctx.program(vertex_shader=SCREEN_VERTEX, fragment_shader=EXPOSURE_FRAGMENT)
        self.combine["frame"] = 5
        self.screen = ctx.vertex_array(self.combine, [])

    def draw(self, f, i, seconds, pose, expression, frame_time=0.):
        action = self.action or Action(seconds+.40-f, seconds+.68-f, .4, .32)
        self.fbo.use()
        self.fbo.clear()
        progress=action.hold
        if self.gesture==13 and self.arm and self.follow is not None:
            from gesture_timing import enabled
            if enabled():
                from filming import pad_motion
                def progress(t):
                    return pad_motion(action,t)[0]
        delta = abs(progress(seconds+.5*frame_time)-progress(seconds-.5*frame_time))
        if self.arm and self.arm.distance:
            trace = action.trace_progress
            speed = min(self.arm.distance, 250*(action.release-action.contact))
            travel = speed*(trace(seconds+.5*frame_time)-trace(seconds-.5*frame_time))
            delta = max(delta, travel/660.)
        if not self.arm or delta < .022:
            self._draw_pose(f, i, seconds, pose, expression, action)
            return
        if self.shutter is None:
            self._setup_shutter()
        self.exposure.clear()
        self.combine["finish"] = False
        for offset in (-.16, -.08, 0., .08, .16):
            self.shutter.use()
            self.shutter.clear()
            self.ctx.enable_only(gl.DEPTH_TEST)
            self._draw_pose(f, i, seconds+offset*frame_time, pose, expression, action)
            self.exposure.use()
            self.shutter.color_attachments[0].use(5)
            self.ctx.enable_only(gl.BLEND)
            self.ctx.blend_func = gl.ONE, gl.ONE
            self.screen.render(vertices=3)
        self.fbo.use()
        self.ctx.enable_only(0)
        self.exposure.color_attachments[0].use(5)
        self.combine["finish"] = True
        self.screen.render(vertices=3)
        self.ctx.enable_only(gl.DEPTH_TEST)

    def frame(self, f, i, seconds=0., pose=(0., 0.)):
        self.draw(f, i, seconds, pose, Expression())
        return Image.frombytes("RGB", self.size, self.fbo.read(components=3, alignment=1), "raw", "RGB", 0, -1)

    def close(self):
        self.ctx.release()
