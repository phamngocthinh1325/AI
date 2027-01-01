"""Supported portrait phones on the calibrated studio set (Enhanced only).

The uploaded image is the rigid face of the device. Two calibrated views
of a right hand share a bottom-edge coordinate system and one speech clock.
This is limited-view 2.5D, not a reconstruction of the unseen product side.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ASSET = Path(__file__).with_name("assets") / "phone_hand.npz"
ELBOW = (95., 773.)
RIG = "right_wrap_v1"


def fit(piece, intensity):
    """Require a single contiguous phone with two load-bearing straight rails."""
    from pickup import geometry
    plan = dict(kind="phone", intensity=intensity, accepted=False, confidence=0.,
                reason="Cần một điện thoại thẳng đứng, thấy trọn hai cạnh và đáy.")
    geo = geometry(piece, "phone") if piece is not None and piece.mode == "RGBA" else None
    if not geo:
        return plan
    width, height, _ = geo
    aspect = height/width
    if not 1.72 <= aspect <= 2.31:
        return plan
    mask = np.asarray(piece.getchannel("A").resize((160, 256), Image.Resampling.BOX)) >= 170
    # In bottom-referenced coordinates the index and little finger are
    # 1.35 and .49 device widths above the base. Test the entire span.
    band = mask[round(256*(1.-1.45/aspect)):round(256*(1.-.27/aspect))]
    if (not band[:, 2:-2].all() or not mask[3:-3, 16:-16].all()
            or not mask[-2, 40:120].all() or mask.mean() < .948):
        return plan
    return dict(plan, accepted=True, confidence=round(float(mask.mean()), 4),
                geometry=dict(width=width, height=height, pivot=.5, span=width),
                rig=RIG, reason="Tay phải ôm hai cạnh máy từ đầu cảnh.",
                phases=dict(held=0., lift=.21, present=.43, rotate=.56, settle=.76, rest=1.))


def is_wrap(plan):
    return bool(plan and plan.get("rig") == RIG)


def time_grip(plan, words, start, end, speech=None):
    """Tie lift and inspection to their own spoken verbs when present."""
    def cue(names, default, low, high):
        times = [(a-start)/(end-start) for a, _, word in words
                 if start <= a < end and word.casefold().strip(".,!?") in names]
        return round(float(np.clip(min(times, key=lambda t: abs(t-default), default=default),
                                   low, high)), 5)

    rise = cue({"nâng", "cầm", "nhấc", "đưa"}, .21, .07, .39)
    detail = cue({"viền", "lưng"}, .56, rise+.195, .735)
    turn = detail if plan.get("no_rotate") else cue({"nghiêng", "xoay"}, detail, rise+.195, .735)
    plan["phases"] = dict(held=0., lift=rise, present=rise+.18, rotate=turn,
                          settle=turn+.16, rest=1.)
    plan["cut"] = [float(start), float(end)]
    # Cut planning also accepts a word-only timeline without recorded samples.
    rate = getattr(speech, "rate", 0)
    samples = getattr(speech, "samples", None)
    if rate and samples is not None:
        # Select isolated spoken stresses on the recorded audio. The wrist
        # anticipates a phrase, then relaxes. No loop during a quiet hold.
        from speech import envelope
        rms = envelope(samples[round(start*rate):round(end*rate)], rate)
        peaks = []
        for a, b, _ in words:
            lo, hi = max(0, round(100*(a-start))), min(len(rms), round(100*(b-start)))
            if hi-lo >= 7:
                index = int(lo+np.argmax(rms[lo:hi]))
                peaks.append((float(rms[index]), index*.01))
        accents = []
        for level, at in sorted(peaks, reverse=True):
            if level > .002 and all(abs(at-t) > .97 for t, _ in accents):
                accents.append([at, round(level/max(peaks)[0], 5)])
        plan["accents"] = sorted(accents)


def pose(geo, u, plan, *, wide=False, beat=0.):
    from pickup import _step, _INTENSITY
    w, h, _ = geo
    k = _INTENSITY[plan["intensity"]]
    p = plan["phases"]
    rise, turn = p["lift"], p["rotate"]
    # Contact is established *before* this cut. There is no unsupported
    # pickup or put-down. Wrist follows the elbow, then the pads resettle.
    lift = _step(u, rise-.062, p["present"])-.24*_step(u, .82, 1.15)
    inspect = _step(u, turn-.074, p["settle"])-.63*_step(u, turn+.16, 1.07)
    load = _step(u, -.22, .12)-_step(u, .9, 1.32)
    if plan.get("no_rotate"):
        inspect=0.
    if plan.get("accents"):
        now = u*(plan["cut"][1]-plan["cut"][0])
        beat += sum(amp*(_step(now, at-.46, at+.06)-_step(now, at+.06, at+.76))
                    for at, amp in plan["accents"])
    turn_scale = k*(.15 if plan.get("hold_only") else 1.)
    yaw = (.16*inspect-.047*load-.023*lift)*turn_scale
    if wide:
        # Project a fixed elbow with a shorter apparent forearm while
        # reaching forward. Coordinates are in the original studio frame.
        w2 = 86.+k*(3.*load+2.*beat)
        x = 118.+k*(19.*load+4.*beat+7.*lift)
        base = 637.-k*(31.*load+8.*beat+39.*lift)
        roll = -.06-k*(.065*load+.033*beat+.046*lift)-.038*inspect*turn_scale
    else:
        w2 = min(315., 621.*w/h)*(1.+k*(.057*lift+.033*inspect))
        x = 343.+k*(-24.*lift+13.*inspect+4.*beat)
        base = 898.-k*(64.*lift+14.*inspect+7.*beat)
        roll = -.19-k*(.086*lift+.028*load+.016*beat)-.125*turn_scale*inspect
    if plan.get("no_rotate"):
        yaw,roll=0.,(-.06 if wide else -.19)
    h2 = w2*h/w
    # Independent pad loading, all in the same frame as the rigid phone.
    def pressure(delay):
        return k*(_step(u, rise-.08+delay, rise+.085+delay)
                  -.72*_step(u, turn+.01+delay, turn+.23+delay))
    fingers = [pressure(d) for d in (.047, .012, -.022, -.039)]
    return (x, base-.5*h2, w2, h2, .5, yaw, roll, w2/w, 0., 0.,
            pressure(.063), 1., 1., *fingers)


def backdrop():
    from presentation import studio
    # Same curtain/window lighting, without a second presenter or a desk
    # contact shadow beneath the already supported phone.
    room = studio(False).crop((437, 35, 626, 371))
    return room.filter(ImageFilter.GaussianBlur(7.))


def host_plate(clean):
    """Uncover the narrow strip behind the original resting forearm.

    Reconstruct the plain wall and extend wood grain from the adjacent
    tabletop below the original hand. The sleeve and
    upper arm through the elbow remain the original studio pixels.
    """
    if clean.size != (627, 1254):
        raise ValueError("Phông nhân vật chưa có mốc khuỷu tay.")
    pixels = np.array(clean)
    y, x = np.mgrid[713:918, :120]
    # Extrapolate from the unobscured wall above the fingers.
    shadow = np.clip((x-30.)/90., 0., 1.)[..., None]
    fill = pixels[np.minimum(y, 822), x % 27].astype(float)-shadow*np.array([27., 28., 25.])
    fill = np.where((y >= 867)[..., None], pixels[y+57, x], fill)
    edge = np.interp(y, [713, 748, 819, 843, 864, 914], [128, 120, 119, 114, 111, 118])
    cap = 743.+37.*np.sqrt(np.maximum(0., 1.-((x-82.)/37.)**2))
    weight = np.clip((y-cap)/3., 0., 1.)*np.clip((edge-x)/7., 0., 1.)
    weight *= np.clip((918-y)/10., 0., 1.)
    weight *= np.clip((x-5.+np.maximum(0., y-818)*1.8)/35., 0., 1.)
    pixels[y, x] = pixels[y, x]*(1.-weight[..., None])+fill*weight[..., None]
    return Image.fromarray(pixels)


@lru_cache(maxsize=2)
def atlas(wide):
    dims = (726, 343, 4) if wide else (631, 535, 4)
    with np.load(ASSET, allow_pickle=False) as data:
        rgba = data["wide" if wide else "close"]
    if rgba.shape != dims or rgba.dtype != np.uint8:
        raise ValueError("Dữ liệu bàn tay không khớp mốc điện thoại.")
    return dims[1::-1], rgba.tobytes()

VERTEX = """
#version 330
in vec2 uv;
out vec2 coord;
out float shade, seam;
uniform vec4 box, curl;
uniform vec2 elbow;
uniform float handed;
uniform vec3 angles;
uniform bool wide;
mat2 spin(float a) {
    float c=cos(a), s=sin(a);
    return mat2(c,s,-s,c);
}
void main() {
    coord = uv;
    // Coordinates in phone widths from the middle of the bottom rail.
    vec2 p = wide ? (uv*vec2(343.,726.)-vec2(170.5,334.))/217.
                  : (uv*vec2(535.,631.)-vec2(199.5,381.))/259.;
    float l=1.-smoothstep(-.48,-.29,p.x);
    float r=smoothstep(.31,.49,p.x);
    float row = p.y;
    float thumb=r*smoothstep(-1.54,-1.17,row)*(1.-smoothstep(-1.01,-.91,row));
    vec4 delta = (vec4(row)-vec4(-1.30,-1.02,-.73,-.49))/vec4(.155,.135,.13,.116);
    vec4 pads = exp(-delta*delta)*l;
    float load=dot(pads,curl);
    // The index hooks behind the rail. The distal pads cup its front.
    // Keep the palm behind the phone even at the extreme inspection yaw.
    float tips=l*smoothstep(-1.17,-1.105,row)*(1.-smoothstep(-.41,-.36,row));
    float depth=mix(-.095,.048,max(thumb,tips));
    depth+=.027*load+.01*angles.z*thumb;
    p.x+=.009*load-.008*thumb*angles.z;
    // Follow the rail in a listening pose, including the pad depth
    // foreshortening. At small inspection angles the old pose is unchanged.
    float nearEar=wide?smoothstep(.17,.56,angles.x):0.;
    p.x+=nearEar*(.061*pads.w+.022*pads.z);
    p.y+=.005*dot(pads,curl*vec4(1.,-.7,.55,-.5))+.016*thumb*angles.z;
    // The close view exits the frame at the lower right. Continue the
    // wrist tangentially, without scaling the fingers or the device.
    if(!wide) {
        float tail=max(0.,p.y-.43);
        p+=vec2(.60,.86)*tail*tail*3.;
    }
    vec3 arm=vec3(vec2(handed*p.x,p.y)*box.z+vec2(0.,.5*box.w),depth*box.z);
    arm.xz=spin(angles.x)*arm.xz;
    arm.xy=spin(angles.y)*arm.xy;
    vec2 screen=box.xy+arm.xy/(1.-arm.z/2100.);
    seam=1.;
    if(wide) {
        // Transport the wrist to the elbow. Use the normal to the
        // projected bone, rather than scaling a rectangular forearm.
        float t=clamp((row-.36)/1.44,0.,1.);
        vec3 wrist=vec3(handed*.045*box.z,.5*box.w+.36*box.z,-.095*box.z);
        wrist.xz=spin(angles.x)*wrist.xz;
        wrist.xy=spin(angles.y)*wrist.xy;
        vec2 origin=box.xy+wrist.xy/(1.-wrist.z/2100.);
        vec2 dir=normalize(elbow-origin);
        vec2 normal=vec2(dir.y,-dir.x);
        float side=handed*(p.x-mix(.045,-.005,t));
        float width=mix(box.z,84.,t)+nearEar*11.*sin(t*3.14159);
        vec2 centre=mix(origin,elbow,t);
        vec2 axis=normalize(mix(spin(angles.y)*vec2(1.,0.),normal,smoothstep(.0,.65,t)));
        screen=mix(screen,centre+axis*width*side,smoothstep(.23,.53,row));
        seam=1.-smoothstep(.68,.98,t);
    }
    shade=1.-.032*angles.x+.026*load-.055*thumb*angles.z;
    gl_Position=vec4(screen/vec2(360.,-640.)+vec2(-1.,1.),clamp(-arm.z/500.,-.95,.95),1.);
}
"""

FRAGMENT = """
#version 330
uniform sampler2D atlas;
in vec2 coord;
in float shade, seam;
out vec4 color;
void main(){
    vec4 c=texture(atlas,coord);
    c.a*=seam;
    if(c.a<.004) discard;
    color=vec4(c.rgb*shade,c.a);
}
"""


class PhoneHand:
    def __init__(self, cam, wide, left=False):
        import moderngl as gl
        self.ctx = ctx = cam.ctx
        dims, raw = atlas(wide)
        self.skin = ctx.texture(dims, 4, raw)
        self.skin.build_mipmaps()
        self.limb = ctx.texture(cam.size, 4)
        self.depth = ctx.depth_texture(cam.size)
        self.depth.compare_func = ""
        self.depth.filter = gl.NEAREST, gl.NEAREST
        self.buffer = ctx.framebuffer(self.limb, self.depth)
        for tex in (self.skin, self.limb, self.depth):
            tex.repeat_x = tex.repeat_y = False
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.program["wide"] = wide
        self.program["handed"] = -1. if left else 1.
        self.program["elbow"] = (441.,769.) if left else ELBOW
        self.program["atlas"] = 9
        self.mesh = ctx.vertex_array(self.program, [(cam.vertices, "2f", "uv")], cam.indices)

    def draw(self, box, yaw, roll, flex, digits):
        import moderngl as gl
        self.buffer.use()
        self.buffer.clear()
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.skin.use(9)
        self.program["box"] = box
        self.program["angles"] = yaw, roll, flex
        self.program["curl"] = tuple(digits)
        self.mesh.render()
        self.limb.build_mipmaps()
