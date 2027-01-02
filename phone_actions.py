"""Speech-driven phone actions on a shared device and camera clock.

Only the motion towards contact comes from recorded grasps. The stroke,
load transfer and ear constraints are calibrated to the local presenter.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import math

import numpy as np

from phone_reach import phase, FINGER_SHA256, MOTION_SHA256
import kinetic
import gesture_timing
import phone_timing
import phone_cues

ATLAS = Path(__file__).with_name("assets") / "phone_actions.npz"
ATLAS_SHA = "5e4072bd62da6a018d6d2bcfbfbaf88a00228bfbc72a8e1e651b7bc15bc7dfe5"
SCREEN = ("point","touch","swipe")
LABEL = {"point": "Chỉ vào giữa màn hình.", "touch": "Chạm nhẹ vào màn hình.",
         "swipe": "Vuốt màn hình bằng ngón trỏ.",
         "transfer": "Chuyển máy từ tay phải sang tay trái.",
         "ear": "Đưa máy lên tai rồi hạ xuống."}


def step(t, a, b):
    t = min(1., max(0., (t-a)/(b-a)))
    return t*t*t*(10.+t*(-15.+6.*t))


def choose(views, speech, warnings, operation=None):
    """Return one supported action and view. Never guess an unseen side."""
    action, at = operation if operation is not None else phone_cues.request(speech)
    if not action:
        return None
    phrase = phone_cues.instruction(speech, at)
    if ((action == "ear" and "tai trai" in phrase)
            or (action == "transfer" and any(k in phrase for k in
                ("tu tay trai", "sang tay phai", "qua tay phai")))):
        warnings.append("Chỉ hỗ trợ tai phải hoặc đổi từ tay phải sang trái. Giữ tư thế cầm.")
        return None
    target = "front" if action in SCREEN else "back" if action=="ear" else None
    for index, (piece, plan) in enumerate(views):
        if not plan["accepted"]:
            continue
        if target and phone_cues.side(piece) != target:
            continue
        earliest, tail = (.5, 2.45) if action == "ear" else (2.14, 2.65)
        if not earliest <= at <= speech.duration-tail:
            warnings.append("Mốc thao tác quá sát đầu hoặc cuối lời đọc. Giữ cảnh cầm máy.")
            return None
        try:
            reach(.5)
            if action != "ear":
                surfaces()
        except (OSError, ValueError, KeyError):
            warnings.append("Thiếu hoặc sai dữ liệu động tác điện thoại. Giữ tư thế cầm thông thường.")
            return None
        event = dict(action=action, at=at, view=index, side=target or "either",
                     model=MOTION_SHA256 if kinetic.enabled() else FINGER_SHA256)
        if gesture_timing.enabled() and kinetic.enabled():
            event["timing"] = phone_timing.DIGEST
        if action in SCREEN:
            event["vector"] = phone_cues.axis(speech, at) if action=="swipe" else [0, 0]
        return piece, dict(plan, event=event)
    if target:
        need = "màn hình" if target == "front" else "mặt lưng"
        warnings.append(f"Chưa xác nhận được {need} điện thoại. Bỏ thao tác này, cần ảnh rõ {need}.")
    return None


def window(event, duration, start, end):
    """Reserve a continuous host interval for listening, an insert for the rest."""
    at = event["at"]
    if event["action"] == "ear":
        # The action must take place in a speaking shot, not the insert.
        at = min(duration-2.65, max(.55, at))
        # On a 7.6 s clip reserve the entire 2.45 s return motion.
        # At 2.8 s there is already room for an insert before the cue.
        if at+2.64 <= duration-2.96 or at < 2.8:
            start = min(at+2.64, duration-2.32)
            end = min(start+3.5, duration-1.2)
            event["host"] = "before"
        else:
            end = at-.44
            start = max(1.3, end-2.45)
            event["host"] = "after"
        event["anchor"] = at
    else:
        length = min(duration-2.8, max(4.1, end-start))
        start = max(1.35, min(duration-length-1.35, at-.42*length))
        end = start+length
        event["anchor"] = min(max(at, start+1.14), end-1.55)
    return float(start), float(end)


def reach(t):
    if gesture_timing.enabled() and kinetic.enabled():
        return phone_timing.progress(t)
    return phase(float(t), fingers=True, motion=kinetic.enabled())


def hands(t):
    """Arrival, preload, transfer of load, departure. t=0 at the action verb."""
    incoming = reach((t+.91)/.96)
    outgoing = reach(1.-(t-.43)/1.04)
    return (outgoing, incoming)


def ear_contact(t):
    up = reach((t+.14)/1.03)
    down = reach((2.45-t)/.95)
    return tuple(min(a, b) for a, b in zip(up[:2], down[:2]))


def swipe(t, vector):
    """Return tip location in device UV, distance from glass and wrist progress."""
    progress, wrist, *digits = reach(min((t+.97)/1.02, (1.67-t)/.82))
    if gesture_timing.enabled():
        from flight import progress as travel
        # Tip lands at .05 s. Leave a preload before moving along the glass.
        stroke = travel((t-.08)/.71,.71)
    else:
        stroke = step(t, .12, .79)
    dx, dy = vector
    # A stationary point reuses the contact trajectory without a swipe.
    x = .54+dx*(stroke-.5)*.54+(.03*math.sin(math.pi*stroke) if dx or dy else 0.)
    y = .515+dy*(stroke-.5)*.375
    # Release the pad before the hand retracts.
    # Give the fingertip room to leave the glass before full retraction.
    end = 1.10 if gesture_timing.enabled() else .93
    height = .26*(1.-progress)+.08*step(t, .79, end)
    return x, y, height, progress, wrist, digits


def adjust(tr, event, t, wide, ear=None, *, lock_width=None):
    """Apply one 3D rigid device transform shared by both hands and QA."""
    x, y, width, height, pivot, yaw, roll, *tail = tr
    action = event["action"]
    if action == "transfer":
        if gesture_timing.enabled():
            from flight import progress
            # Spread the load shift over the entering and exiting wrists.
            # The overlap stays centred on the two-hand preload interval.
            handover = progress((t+.72)/1.92,1.92)
        else:
            handover = step(t, -.44, .96)
        if wide and t > 0:
            x = 655.-x
            yaw, roll = -yaw, -roll
        elif not wide:
            # Bring the phone towards the centre, then pivot over the new wrist.
            x = 405.-97.*handover
            y = 554.+21.*math.sin(math.pi*handover)-13.*handover
            yaw = .07-.16*handover
            roll = -.185+.373*handover
            width, height = width*.92, height*.92
    elif action in SCREEN and not wide:
        # Do not rotate the screen away from the fingertip.
        still = step(t, -1.1, -.35)-step(t, 1.0, 1.76)
        x += still*(365.-x)
        y += still*(526.-y)
        if lock_width is not None:
            factor = lock_width/width
            width, height = lock_width, height*factor
            if tail:
                tail[0] *= factor
        roll += still*(-.10-roll)
        yaw *= 1.-still
    elif action == "ear" and wide:
        arm, wrist = ear_contact(t)
        # Align the top inside rim near the pinna. Follow the actual head
        # rather than fixing the receiver at a constant screen location.
        px, py = (213., 278.) if ear is None else ear
        yaw += wrist*(.58-yaw)
        roll += wrist*(-.302-roll)
        tx = px-.43*width*math.cos(roll)*math.cos(yaw)-.35*height*math.sin(roll)
        ty = py-.43*width*math.sin(roll)*math.cos(yaw)+.35*height*math.cos(roll)
        x += arm*(tx-x)-22.*math.sin(math.pi*arm)
        y += arm*(ty-y)
    return (x,y,width,height,pivot,yaw,roll,*tail)


@lru_cache(maxsize=1)
def surfaces():
    raw = ATLAS.read_bytes()
    if sha256(raw).hexdigest() != ATLAS_SHA:
        raise ValueError("Sai dữ liệu hình bàn tay.")
    with np.load(BytesIO(raw), allow_pickle=False) as source:
        from PIL import Image
        hand = Image.alpha_composite(Image.fromarray(source["palm"]),
                                     Image.fromarray(source["thumb"]))
        return {"hand": hand.tobytes(), "swipe": source["swipe"].tobytes()}


class EarAnchor:
    """Project the calibrated right-ear point through the live portrait shader."""
    def __init__(self, cam):
        from motion import RIG
        self.cam = cam
        ctx = cam.ctx
        self.shader = ctx.program(vertex_shader=RIG + """
out vec2 projected;
void main(){
    vec4 p=projectPoint(uv);
    projected=(p.xy/p.w*vec2(.5,-.5)+.5)*size;
    gl_Position=p;
}
""", varyings=["projected"])
        # Table portrait coordinates, normalized to the same crop as Shot.landmarks.
        self.loc = ctx.buffer(np.array([213./720.,278./1280.], "f4"))
        self.point = ctx.vertex_array(self.shader, [(self.loc, "2f", "uv")])
        self.result = ctx.buffer(reserve=8)
        self.keys = [k for k in self.shader if k in cam.program and k != "uv"]

    def sample(self):
        import moderngl as gl
        for key in self.keys:
            self.shader[key].value = self.cam.program[key].value
        self.point.transform(self.result, mode=gl.POINTS, vertices=1)
        x, y = np.frombuffer(self.result.read(), "f4")
        if not (148. < x < 250. and 200. < y < 347.):
            raise ValueError("Không xác định được vị trí tai Linh.")
        return float(x), float(y)

# All surfaces share the phone's projection and depth buffer. Thumb and
# palm have separate depth so the device can pass between them.
HAND_VERTEX = """
#version 330
in vec2 uv;
out vec2 st;
out float shade;
uniform vec4 box, grip, digits;
uniform vec3 tip;
uniform vec2 angles;
uniform int layer;
mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
void main(){
    st=uv;
    vec2 src=uv*vec2(640.,896.);
    float progress=grip.x, wrist=grip.y, signX=grip.z;
    vec3 local;
    if(layer==0) {
        // Forearm, MCP and distal index joint. The stroke is a contact
        // constraint in object coordinates, not a path in image pixels.
        vec2 delta=(src-vec2(530.,136.))/289.;
        float pad=1.-smoothstep(.015,.18,length(delta));
        float bend=smoothstep(.07,.36,delta.y);
        delta=rot(-.09+.19*(1.-wrist)+.11*bend*digits.x)*delta;
        float palm=smoothstep(.45,.91,delta.y);
        delta+=palm*vec2(-.04*digits.z,.022*digits.w);
        delta.y*=1.-.13*(1.-progress);
        delta*=1.+.029*pad*progress;
        vec2 at=(tip.xy-.5)*box.zw;
        at+=box.z*vec2(-2.87*(1.-progress),1.82*(1.-wrist));
        local=vec3(at+delta*box.z,box.z*(tip.z+.032+.14*smoothstep(.0,.64,length(delta))));
        shade=1.-.054*palm-.04*progress;
    }else{
        // Palm and four digits wrap behind the phone. The opposing thumb
        // bears on the visible rail. Preload precedes the other hand's exit.
        vec2 q=(src-vec2(253.,599.))/290.;
        float thumb=smoothstep(341.,382.,src.x)*(1.-smoothstep(378.,497.,src.y));
        float curl=grip.w;
        float distal=(1.-smoothstep(212.,438.,src.y))*(1.-thumb);
        vec4 weights=exp(-pow(abs((vec4(src.x)-vec4(241.,165.,106.,90.))/57.),vec4(2.)));
        float spread=dot(weights,digits)/max(.01,dot(weights,vec4(1.)));
        q.x+=distal*(.20*curl+.065*spread);
        q.y+=distal*(.10*curl+.035*spread);
        vec2 pivot=vec2(.517,-.54);
        float pad=1.-smoothstep(288.,449.,src.y);
        q=mix(q,pivot+rot((.14-.31*curl)*pad)*(q-pivot),thumb);
        // Carry the thumb web around the rail before it joins the palm.
        q.x+=thumb*.086*smoothstep(285.,372.,src.y);
        float z=mix(-.142+distal*(.064*curl-.11*spread),.066+.075*(1.-curl),thumb);
        float forearm=smoothstep(527.,726.,src.y);
        q.x+=forearm*.15*(1.-wrist);
        float lengthwise=max(0.,dot(src-vec2(404.,548.),vec2(.71,.704)))/190.;
        // Continue along the radius past the bottom crop. No clipped
        // rectangular end, including the shorter projection during overlap.
        q+=lengthwise*lengthwise*vec2(.16,1.03);
        // Offset the two wrists vertically when both are loaded.
        q.y+=signX*.132+.39*(1.-progress);
        q.x+=2.52*(1.-progress);
        q.x*=signX;
        local=vec3(q*box.z+vec2(0.,box.w*.5),z*box.z);
        shade=1.-.063*forearm-.047*(1.-progress)-.028*signX;
    }
    local.xz=rot(angles.x)*local.xz;
    local.xy=rot(angles.y)*local.xy;
    vec2 screen=box.xy+local.xy/(1.-local.z/2100.);
    gl_Position=vec4(screen/vec2(360.,-640.)+vec2(-1.,1.),clamp(-local.z/500.,-.95,.95),1.);
}
"""
HAND_FRAGMENT = """
#version 330
in vec2 st;
in float shade;
uniform sampler2D skin;
out vec4 color;
void main(){
    vec4 c=texture(skin,st);
    if(c.a<.01) discard;
    color=vec4(c.rgb*shade,c.a);
}
"""


class ActionHands:
    def __init__(self, cam, event):
        self.event = event
        self.ctx = ctx = cam.ctx
        self.shader = ctx.program(vertex_shader=HAND_VERTEX, fragment_shader=HAND_FRAGMENT)
        self.shader["skin"] = 9
        self.mesh = ctx.vertex_array(self.shader, [(cam.vertices,"2f","uv")],cam.indices)
        self.layers = {}
        for name in (("swipe",) if event["action"] in SCREEN else ("hand",)):
            tex = ctx.texture((640,896),4,surfaces()[name])
            tex.repeat_x = tex.repeat_y = False
            tex.build_mipmaps()
            self.layers[name] = tex

    def draw(self, rig, tr, t):
        import moderngl as gl
        rig.buffer.use()
        self.ctx.enable_only(gl.DEPTH_TEST)
        p = self.shader
        p["box"] = tr[:4]
        p["angles"] = tr[5:7]
        if self.event["action"] in SCREEN:
            x, y, height, arm, wrist, digits = swipe(t,self.event["vector"])
            p["tip"] = x, y, height
            p["layer"] = 0
            p["grip"] = arm,wrist,1.,0.
            p["digits"] = tuple(digits)
            self.layers["swipe"].use(9)
            self.mesh.render()
        else:
            rig.buffer.clear()
            for sign, (arm,wrist,*digits) in zip((1.,-1.),hands(t)):
                if arm <= 0.:
                    continue
                curl = step(arm,.74,1.)
                p["grip"] = arm,wrist,sign,curl
                p["digits"] = tuple(digits)
                p["layer"] = 1
                self.layers["hand"].use(9)
                self.mesh.render()
        rig.limb.build_mipmaps()
