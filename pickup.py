"""Real hand motion conditioned on the shape, constrained at contact on an articulated mesh."""
import re
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from PIL import Image
from everyday import TableStage, QUAD, pulse, interval
from motion import Shot
import phone_grip
from reach_model import POINTS, trajectory
from gesture_timing import enabled
import reach_timing

PROFILES = {
    # measured grasp proxy, extent, depth change, rotation about vertical axis
    "phone": ("plank", (265,530), .145, .33),
    "beauty": ("bottle", (237,484), .205, .17),
    "bottle": ("bottle", (232,516), .155, .17),
    "compact": ("box", (274,404), .127, .21),
    "watch": ("bar", (262,510), .17, .21),
    "case": ("box", (292,365), .145, .24),
    "handle": ("bar", (365,412), .085, .11),
}


def category(group,title):
    s=title.casefold()
    if group=="tech" and re.search(r"\b(điện thoại|smartphone|iphone|galaxy|phone)\b",s):
        return "phone"
    if group=="beauty":
        return "beauty"
    if group in ("accessory","tech") and re.search(r"\b(đồng hồ|watch|smartwatch)\b",s):
        return "watch"
    if group=="bag" and not re.search(r"va li|ba lô|balo|vali",s):
        return "handle" if "ví" not in s else "case"
    if group in ("accessory","tech") and re.search(r"\b(hộp|pin sạc|sạc dự phòng|ốp lưng)\b",s):
        return "case"
    return ""


def grasp_family(group, title, piece):
    """Map an uploaded object to a grip proxy, never to a new product identity.

    A silhouette alone cannot distinguish a fridge from a charger. Require a
    small-object cue as well, and defer all contact checks to plan_grasp.
    """
    if piece is None:
        return ""
    text = " ".join(title.casefold().split())
    if group in {"furniture","appliance","shoes","top","bottom","outfit","headphones"}:
        return ""
    if re.search(r"\b(tủ|máy tính bảng|tablet|laptop|chân máy|giá đỡ|dây|kệ|tivi|máy in|balo|ba lô)\b", text):
        return ""
    if group == "bag":
        return category(group, title)
    h_over_w = piece.height / max(1, piece.width)
    if re.search(r"\b(ốp|bao da|phone case|hộp|ví|pin sạc|sạc dự phòng|power bank|bộ sạc|charger|thẻ|hũ|lọ kem|bảng phấn|sổ tay)\b", text):
        return "compact" if h_over_w >= 1.28 else "case"
    if group in {"tech","accessory","other"} and re.search(
            r"\b(điện thoại|smartphone|iphone|galaxy|phone|di động thông minh)\b", text):
        return "phone"
    if group in {"kitchen","beauty","food","sports","other","stationery"} and re.search(
            r"\b(chai|lọ|bình nước|bình giữ nhiệt|tuýp|bottle|tumbler|tube|bình mực)\b", text):
        return "bottle" if h_over_w > 1.1 else "case"
    if group == "beauty" and re.search(r"\b(lược|cọ|kéo|gương|túi)\b", text):
        return ""
    return category(group,title)


def geometry(piece,kind):
    alpha=np.array(piece.getchannel("A").resize((160,200)))>160
    bounds=PROFILES[kind][1]
    factor=min(bounds[0]/piece.width,bounds[1]/piece.height)
    w,h=piece.width*factor,piece.height*factor
    if min(piece.size)<100 or w<132 or h<156:
        return None
    if kind=="handle":
        # Require an enclosed opening beneath a continuous handle.
        from PIL import ImageDraw
        im=Image.fromarray((alpha*255).astype("uint8"))
        from PIL import ImageOps
        canvas=ImageOps.expand(im,1)
        ImageDraw.floodfill(canvas,(0,0),110)
        hole=np.asarray(canvas)[1:-1,1:-1]==0
        if hole[16:74,56:104].mean()<.45:
            return None
        rows=np.flatnonzero(alpha[:60,68:92].mean(1)>.8)
        if len(rows)<6:
            return None
        return w,h, float(np.median(rows)/200)
    if kind=="phone" and not 1.22<h/w<2.56:
        return None
    if alpha[79:122,28:132].mean()<.88 or alpha.mean()<.30:
        return None
    return w,h,.5


def shot_for(piece,kind,grasp=None):
    if not geometry(piece,kind):
        return None
    if phone_grip.is_wrap(grasp):
        return Shot(phone_grip.backdrop(),overlay=piece,pickup=kind)
    trajectory(PROFILES[kind][0])
    with Image.open(Path(__file__).with_name("assets")/"minh_desk.png") as im:
        return Shot(im.convert("RGB"),overlay=piece, pickup=kind)


@lru_cache(maxsize=6)
def profile(kind):
    return trajectory(PROFILES[kind][0])


_INTENSITY = {"low": .64, "natural": 1., "expressive": 1.23}
_PHASES = dict(approach=0., contact=.205, grip=.254, lift=.267, present=.449,
               rotate=.488, **{"return": .607}, release=.779, rest=.994)


def plan_grasp(piece, kind, intensity="natural"):
    """Estimate usable support in the alpha matte. Confidence is a geometry score."""
    if intensity not in _INTENSITY:
        raise ValueError("Mức chuyển động không hợp lệ.")
    plan = dict(kind=kind, intensity=intensity, phases=_PHASES.copy(),
                geometry={}, confidence=0., accepted=False)

    def reject(message):
        return dict(plan, reason=message)

    if kind not in PROFILES:
        return reject("Loại sản phẩm này chưa có tư thế tay phù hợp.")
    if piece is None or piece.mode != "RGBA":
        return reject("Thiếu đường viền trong suốt để chọn điểm cầm.")
    geo = geometry(piece, kind)
    if not geo:
        return reject("Không thấy quai khép kín đủ rộng." if kind == "handle" else
                      "Kích thước hoặc đường viền không phù hợp để kẹp an toàn.")
    w, h, pivot = geo
    # Evaluate a bounded matte. A second detached object cannot move rigidly
    # with this grasp. Exclude isolated antialiasing specks from the check.
    from PIL import ImageDraw
    alpha = np.asarray(piece.getchannel("A").resize((160, 200), Image.Resampling.BOX))
    mask = alpha >= 170
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return reject("Ảnh không có vùng sản phẩm đủ rõ.")
    matte = Image.fromarray(mask.astype("uint8")).copy()
    i = len(rows)//2
    ImageDraw.floodfill(matte, (int(cols[i]), int(rows[i])), 2)
    support = np.asarray(matte) == 2
    purity = float(support.sum()/len(rows))
    if purity < .965:
        return reject("Ảnh có nhiều vùng rời nhau, không thể giữ như một vật.")
    if kind == "handle":
        # Locate both strap legs below the crown. The thumb must have a
        # solid left leg to bear on, the fingertips need space through it.
        candidates = []
        for row in range(round(pivot*200)+7, 81):
            indexes = np.flatnonzero(support[row])
            if not len(indexes):
                continue
            left, right = indexes[indexes < 80], indexes[indexes >= 80]
            if len(left) and len(right) and right[0]-left[-1] >= 32:
                candidates.append((row, left[-1], right[0]))
        if len(candidates) < 17 or np.max(np.diff(np.array(candidates)[:,0])) > 2:
            return reject("Khoảng trống dưới quai quá hẹp hoặc bị đứt.")
        leg = float(np.median(np.array(candidates)[:, 1])) / 160.
        span = float(np.median([r-l for _, l, r in candidates])) * w / 160.
        gap = len(candidates) * h / 200.
        if not 95. < span < 221. or gap < 68. or abs(.5-leg) > .32:
            return reject("Khoảng trống dưới quai chưa đủ để luồn tay.")
        # Oppose the near strap with the thumb. The other fingertips hook
        # down into the opening from behind the crown. Solve the atlas-space
        # offset by inverting the measured thumb-pad rotation about the wrist.
        scale = min(.73, max(.68, gap / 180.), span / 139.)
        ax, ay = (leg-.5)*w/scale-4., min(.3*gap,31.)/scale
        c, s = math.cos(.96), math.sin(.96)
        anchor = [c*ax+s*ay+52., -s*ax+c*ay-91.]
        fit = min(1., gap/100., span/124.)
    else:
        # Search for a continuous cross-section near a product-specific
        # target. Prefer aligned edges over the cap, strap or a thin corner.
        target = {"phone": .58, "beauty": .56, "watch": .51, "case": .556,
                  "bottle": .63, "compact": .59}[kind]
        # Estimate printed or structured regions from local RGB edges inside
        # the silhouette. This avoids specifying the position of any logo.
        rgb = np.asarray(piece.convert("RGB").resize((160,200)), dtype="f4")
        dx = np.abs(rgb[:,2:]-rgb[:,:-2]).max(2)
        dy = np.abs(rgb[2:]-rgb[:-2]).max(2)
        detail = np.zeros_like(support)
        detail[1:-1,1:-1] = np.maximum(dx[1:-1],dy[:,1:-1]) > 29.
        detail &= support
        best = None
        slender = kind in ("phone","compact","beauty","bottle") and h/w >= 1.28
        flat = kind in ("phone", "compact")
        radius = (24 if flat else 33) if slender else 15
        for row in range(round(target*200)-radius, round(target*200)+radius+1):
            band = support[row-12:row+13]
            if not band[:, 80].all():
                continue
            lo = int(np.percentile(band.argmax(axis=1), 90))
            hi = 160-int(np.percentile(band[:, ::-1].argmax(axis=1), 90))
            if hi-lo < 96 or band[:, lo:hi].mean() < .965:
                continue
            fit = (hi-lo)/160. - 1.7*abs(row/200.-target)
            # The thumb touches above the anchor in a side grip. Favor a
            # continuous wall there, not a narrow cap, hole or flared rim.
            high = round(200*(hi-lo)*w/(160*h)*.59)
            start, end = (row-high,row+4) if slender else (row,row+high)
            end = min(end,200)
            near = support[max(0,start):end,lo+4:lo+18]
            if slender and (start < 0 or near.mean() < .84):
                continue
            reach = (32 if flat else 47) if slender else 77
            busy = detail[max(0,start):end,lo+10:lo+reach]
            clutter = float(busy.mean()) if busy.size else 0.
            location_cost = .60 if slender else 1.7
            rank = (hi-lo)/160. - location_cost*abs(row/200.-target) - 3.7*clutter
            if not best or rank > best[0]:
                best = rank, fit, row, lo, hi, clutter
        if not best:
            return reject("Không tìm thấy hai cạnh đủ liền để kẹp.")
        _, fit, row, lo, hi, clutter = best
        pivot = row/200.
        span = w*(hi-lo)/160.
        scale = min(1., span/332., h/307.)
        if scale < .47:
            return reject("Vùng kẹp quá nhỏ so với bàn tay.")
        # Atlas-space offset of the thumb base from the selected local
        # midline. It is applied before perspective and wrist rotation.
        anchor = [(lo/160.-.5)*w/scale + 196., 0.]
        plan["detail_fraction"] = round(clutter, 4)
        if slender:
            # Transform the whole wrist and fingers about the contact seam.
            # Values are in the calibrated hand atlas, not product pixels.
            taper = float(np.clip((h/span-1.28)/1.22,0.,1.))
            anchor[0] -= 9. if flat else 3.
            plan["rim"] = dict(thumb=(1.87 if flat else 1.71)+.035*taper,
                               flex=.12+.06*taper, wrist=.02 if flat else .06)
    score = float(np.clip(.45*purity + .55*fit, 0., 1.))
    plan.update(confidence=round(score, 4), geometry=dict(
        width=w, height=h, pivot=pivot, scale=scale, anchor=anchor, span=span))
    if score < .78:
        return reject("Đường viền chưa đủ chắc chắn để cầm, nên dùng cận cảnh.")
    return dict(plan, accepted=True, reason="Có quai kín và đủ khoảng luồn tay." if kind == "handle"
                else "Đã tìm thấy hai cạnh liền, đủ chỗ đặt ngón tay.")


def _step(u, a, b):
    t = min(1., max(0., (u-a)/(b-a)))
    return t*t*t*(10. + t*(-15.+6.*t))


def _travel(u, a, b):
    """C2 time warp with a constant-speed middle for the measured reach."""
    t = min(1., max(0., (u-a)/(b-a)))
    ramp = .18
    d = min(t, 1.-t)
    r = d/ramp
    s = (ramp*r**3*(1.-.5*r) if d < ramp else d-.5*ramp)/(1.-ramp)
    return s if t < .5 else 1.-s


# Bernstein blending of learned positions preserves monotone reach and
# gives smooth digit velocities instead of a kink at each sample.
_ORDER = np.arange(len(POINTS))
_BINOM = np.array([math.comb(len(POINTS)-1, int(i)) for i in _ORDER], float)


def _loaded_digits(grasp, u, tr):
    """Small elastic squeeze of supporting digits after full contact only.

    This is a load response for the atlas, not a learned force prediction.
    Keep aperture.x fixed: the shader couples it to the opposing thumb.
    """
    digits = tr[13:]
    if (not grasp or grasp["kind"] == "phone" or tr[11] < 1. or tr[12] <= 0.
            or max(abs(tr[8]), abs(tr[9])) > 1.e-7):
        return digits
    p = grasp["phases"]
    lift = tr[12]
    yaw, roll = tr[5:7]
    # Smooth load proxy over the same takeoff/landing window as the object.
    # Squaring it also makes acceleration continuous at both ends.
    a,b = ((p["lift"], p["present"]) if u < p["present"]
           else (p["return"], p["release"]-.008))
    t = min(1., max(0., (u-a)/(b-a)))
    speed = (4.*t*(1.-t))**2 * min(1.25, .18/(b-a))
    tilt = yaw*yaw + roll*roll
    twist = tilt/(tilt+.035)
    strain = .012*lift + .014*speed*speed + .012*twist
    # Index/thumb stay pinned. In atlas space this contracts the other
    # fingers by <2 px, with less travel at the little finger.
    first, middle, ring, little = digits
    return first, middle-strain, ring-strain*(.89+.1*twist), little-.55*strain


def _planned_pose(kind, geo, u, grasp):
    if not grasp["accepted"] or kind != grasp["kind"]:
        raise ValueError("Không thể dựng với điểm cầm chưa xác nhận.")
    if phone_grip.is_wrap(grasp):
        tr=phone_grip.pose(geo,u,grasp)
        if grasp.get("event") and "anchor" in grasp["event"]:
            import phone_actions
            start,end=grasp["cut"]
            t=start+u*(end-start)-grasp["event"]["anchor"]
            # Use the actual scale at the middle of this specific stroke.
            # A generic speech accent must not enlarge the screen under a pad.
            lock_width=None
            if enabled() and grasp["event"]["action"] in phone_actions.SCREEN:
                at=(grasp["event"]["anchor"]+.43-start)/(end-start)
                lock_width=phone_grip.pose(geo,at,grasp)[2]
            tr=phone_actions.adjust(tr,grasp["event"],t,False,lock_width=lock_width)
        return tr
    w, h, _ = geo
    shape, p = grasp["geometry"], grasp["phases"]
    pivot = shape["pivot"]
    strength = _INTENSITY[grasp["intensity"]]
    enter = _travel(u, p["approach"], p["contact"])
    # Begin easing the wrist away as the grip opens, only after the
    # object has settled. Preserve time for deceleration at the end.
    delay=.017 if enabled() else .045
    exit_ = _travel(u, p["release"]+delay, p["rest"])
    t = min(1., max(0., enter-exit_))
    coeff = _BINOM * t**_ORDER * (1.-t)**_ORDER[::-1]
    enhanced = enabled()
    curve = profile(kind)
    if enhanced:
        curve = reach_timing.adapt(PROFILES[kind][0], curve)
    advance, wrist, *digits = (coeff @ curve).tolist()
    if enhanced:
        # Keep learned finger closure and stagger. The measured empty hand
        # is much faster at the edge of the crop than the loaded wrist.
        # Mix a C2 reference before applying the shared wrist transform.
        guide = (_step(u,p["approach"],p["contact"])
                 - _step(u,p["release"]+delay,p["rest"]))
        advance += .28*(guide-advance)
        wrist += .28*(guide-wrist)
    close = _step(u, p["contact"]-.043, p["grip"])*(1.-_step(u, p["release"], p["release"]+.069))
    if enhanced and "seconds" in grasp:
        from flight import progress
        def stroke(a,b):
            if u<=a or u>=b:
                return float(u>=b)
            # Keep part of the loaded object's minimum-jerk trajectory.
            wrist=progress((u-a)/(b-a),grasp["seconds"]*(b-a))
            return .65*wrist+.35*_step(u,a,b)
        lift=stroke(p["lift"],p["present"])*(1.-stroke(p["return"],p["release"]-.008))
    else:
        lift = _step(u, p["lift"], p["present"])*(1.-_step(u, p["return"], p["release"]-.008))
    inspect = _step(u, p["lift"]+.063, p["rotate"]+.05)*(1.-_step(u, p["return"]-.048, p["release"]-.06))
    turn = _step(u, p["present"]-.06, p["rotate"]+.068)*(1.-_step(u, p["return"]-.029, p["release"]-.031))
    rotation = .17 if grasp.get("hold_only") else 1.
    if grasp.get("no_rotate"):
        rotation = inspect = turn = 0.
    # Advance, load the wrist, inspect and settle; move on a shallow arc.
    _, _, zoom, amplitude = PROFILES[kind]
    z = 1. + zoom*strength*inspect
    yaw = rotation*amplitude*strength*(turn-.245*lift)
    roll = rotation*(.062*lift-.179*turn)*strength*(.43 if kind == "handle" else 1.)
    x = 391. + strength*(-35.*lift+18.*inspect+11.*turn)
    base = 920.-h*(1.-pivot)
    y = base - lift*(base-(551.+(pivot-.5)*h)) - strength*(15.*inspect+6.*turn)
    scale = shape["scale"]*z
    dx = -(x+286.)*(1.-advance)
    dy = (-69.*math.sin(math.pi*wrist) + (20.*(1.-enter)-43.*exit_))*strength
    flex = .58*roll + .126*(1.-wrist) + .18*(advance-wrist) + .056*lift
    if "rim" in grasp:
        flex -= .19 + .15*lift
    if kind == "handle":
        flex += .365
    return (x, y, w*z, h*z, pivot, yaw, roll, scale, dx, dy, flex, close, lift, *digits)


def pose(kind, geo, u, grasp=None):
    if grasp is not None:
        return _planned_pose(kind, geo, u, grasp)
    w,h,pivot=geo
    _,_,zoom,turn=PROFILES[kind]
    # Learn the approach. Retreat follows the same spatial path with a
    # different time law. The load is rigid from preload through set-down.
    phase=interval(u,.014,.231) if u<.5 else 1.-interval(u,.816,.995)
    advance,wrist,*digits=[float(np.interp(phase,POINTS,v)) for v in profile(kind).T]
    close=pulse(u,.145,.253,.79,.86)
    lift=pulse(u,.269,.441,.635,.775)
    inspect=pulse(u,.335,.532,.532,.738)
    z=1.+zoom*inspect
    yaw=turn*(inspect-.27*lift)
    roll=(.054*lift-.144*inspect)*(.5 if kind=="handle" else 1.)
    # The pivot stays on the extracted handle or at the graspable torso.
    x=391.-36.*lift+25.*inspect
    base=920.-h*(1.-pivot)
    y=base-(base-(539.-(.5-pivot)*h))*lift
    scale=min(1.09,max(.63,w/295.)) if kind!="handle" else .69
    dx=-(x+286.)*(1.-advance)
    dy=-90.*math.sin(math.pi*wrist)+(18. if u<.5 else -32.)*(1.-wrist)
    flex=.62*roll+.17*(1.-wrist)+.14*(advance-wrist)
    return (x,y,w*z,h*z,pivot,yaw,roll,scale*z,dx,dy,flex,close,lift,*digits)


COMPOSE= """
#version 330
uniform sampler2D desk, product, skin, handDepth;
uniform vec4 box;
uniform vec4 orient;
uniform float contact;
uniform bool diagnostic, planned, handheld, host;
uniform float handed, passing;
uniform vec2 touch;
in vec2 st;
out vec4 color;
void main(){
    vec2 p=vec2(st.x,1.-st.y)*vec2(720.,1280.);
    float pivot=orient.x,roll=orient.y,yaw=orient.z,lift=orient.w;
    vec2 d=p-box.xy;
    vec2 q=mat2(cos(roll),-sin(roll),sin(roll),cos(roll))*d;
    // Inverse perspective on the rigid product face, never synthesize a back.
    float x=q.x/(cos(yaw)+q.x*sin(yaw)/2100.);
    float z=x*sin(yaw);
    vec2 coord=vec2(x,q.y*(1.-z/2100.))/box.zw+vec2(.5,pivot);
    vec4 item=texture(product,coord);
    if(any(lessThan(coord,vec2(0.)))||any(greaterThan(coord,vec2(1.))))item.a=0.;
    vec4 hand=texture(skin,st);
    float handZ=(.5-texture(handDepth,st).r)*1000.;
    float nearSide=smoothstep(-3.,3.,handZ-z);
    float front=hand.a*nearSide;
    if(diagnostic){
        // The bottom row is below the device in both calibrated views.
        // Check all five pads just outside the projected rails, not just
        // aggregate coverage (which can pass with an absent thumb).
        if(handheld && gl_FragCoord.y<1. && gl_FragCoord.x<6.){
            int i=min(4,int(gl_FragCoord.x));
            float pads[5]=float[5](1.31,1.01,.73,.50,1.04);
            vec2 at=vec2((i==4?.529:-.529)*box.z,.5*box.w-pads[i]*box.z);
            if(host && i==3) at.x=-.567*box.z;
            at.x*=handed;
            if(passing!=0.) {
                // The four distal fingers wrap behind the opaque phone.
                // Probe the visible load-bearing thumb along the outer rim.
                at=vec2(.512*passing*box.z,.5*box.w-(.85-.132*passing+.025*i)*box.z);
            }
            bool glass=gl_FragCoord.x>=5.;
            if(glass) at=(touch-.5)*box.zw;
            vec2 xy=mat2(cos(roll),sin(roll),-sin(roll),cos(roll))*
                    vec2(at.x*cos(yaw),at.y)/(1.-at.x*sin(yaw)/2100.)+box.xy;
            vec2 sampleUV=vec2(xy.x/720.,1.-xy.y/1280.);
            // Integrate a small pad footprint, including the antialiased
            // contour where an arriving finger crosses the holding hand.
            vec2 dUV=vec2(.009*box.z/720.,.009*box.z/1280.);
            float pad=textureLod(skin,sampleUV,0.).a;
            for(int j=0;j<4;j++){
                vec2 d=vec2(j<2?-1.:1.,j%2==0?-1.:1.);
                pad+=textureLod(skin,sampleUV+d*dUV,0.).a;
            }
            if(glass && touch.x>0.){
                float fingerZ=(.5-textureLod(handDepth,sampleUV,0.).r)*1000.;
                if(fingerZ<=at.x*sin(yaw)) pad=0.;
            }
            color=vec4(.2*pad);
            return;
        }
        color=vec4(item.a,item.a*front,item.a*hand.a*(1.-nearSide),item.a*(1.-front));
        return;
    }
    vec3 rgb=texture(desk,vec2(st.x,1.-st.y)).rgb;
    vec2 shadow=(p-vec2(box.x+7.+lift*35.,920.+lift*16.))/vec2(box.z*.46,12.+lift*51.);
    if(!handheld) rgb*=1.-(.34-.235*lift)*exp(-dot(shadow,shadow));
    if(planned && !handheld){
        // A tight footprint at rest, followed by a softer penumbra at
        // maximum elevation. Their centres use the table coordinate system.
        vec2 foot=(p-vec2(box.x,921.))/vec2(box.z*.38,4.);
        rgb*=1.-.44*exp(-dot(foot,foot)-19.*lift);
        vec2 far=(p-vec2(box.x+26.+lift*41.,932.+lift*9.))/vec2(box.z*.62,19.+lift*38.);
        rgb*=1.-.19*exp(-dot(far,far))/(1.+lift);
    }
    float shade=textureLod(skin,st+vec2(-.019,.041),5.).a;
    if(!handheld) rgb*=1.-.12*shade;
    float ao=textureLod(skin,st+vec2(-.008,.008),3.1).a;
    if(planned){
        // Contact shadow from the thumb only. The depth texture is sampled
        // at the occluder so rear fingers do not darken the product.
        vec2 site=st+vec2(-.006,.005);
        float blocker=(.5-texture(handDepth,site).r)*1000.;
        float penumbra=textureLod(skin,site,3.25).a;
        item.rgb*=1.-contact*penumbra*.20*smoothstep(-3.,3.,blocker-z);
    }else item.rgb*=1.-contact*ao*.13*nearSide;
    if(host){
        // Premultiplied coverage over the live presenter framebuffer.
        float alpha=hand.a*mix(1.,nearSide,item.a);
        color=vec4(mix(item.rgb*item.a,hand.rgb,alpha),mix(item.a,1.,alpha));
        return;
    }
    rgb=mix(rgb,item.rgb,item.a);
    rgb=mix(rgb,hand.rgb,hand.a*mix(1.,nearSide,item.a));
    color=vec4(rgb,1.);
}
"""


class Pickup:
    def __init__(self,cam,shot):
        self.grasp=shot.grasp
        self.wrap=phone_grip.is_wrap(self.grasp)
        self.host=self.wrap and shot.gesture==12
        self.kind="phone" if self.host else shot.pickup
        self.cam=cam
        self.geo=geometry(shot.overlay,self.kind)
        if self.grasp and (not self.grasp["accepted"] or self.grasp["kind"]!=self.kind):
            raise ValueError("Chưa xác nhận được điểm cầm sản phẩm.")
        self.left=self.host and bool(self.grasp.get("left"))
        self.rig=phone_grip.PhoneHand(cam,self.host,self.left) if self.wrap else TableStage(cam)
        self.event=self.grasp.get("event") if self.wrap else None
        self.extra=self.tracker=None
        if self.event and "anchor" in self.event:
            import phone_actions
            if self.host and self.event["action"]=="ear" and shot.portrait=="table":
                self.tracker=phone_actions.EarAnchor(cam)
            if not self.host and self.event["action"] in ("transfer", *phone_actions.SCREEN):
                self.extra=phone_actions.ActionHands(cam,self.event)
        if not self.wrap:
            self.rig.holding_item=True
        if self.grasp and not self.wrap:
            rim=self.grasp.get("rim",{})
            self.rig.grip_local=(*self.grasp["geometry"]["anchor"],
                                 .96 if self.kind=="handle" else rim.get("wrist",0.))
            if rim:
                self.rig.rim_grip=(rim["thumb"],rim["flex"])
        ctx=cam.ctx
        self.obj=ctx.texture(shot.overlay.size,4,shot.overlay.tobytes())
        self.obj.repeat_x=self.obj.repeat_y=False
        self.obj.build_mipmaps()
        self.pass_=ctx.program(vertex_shader=QUAD,fragment_shader=COMPOSE)
        self.screen=ctx.vertex_array(self.pass_,[])
        self.pass_["handheld"]=self.wrap
        self.pass_["host"]=self.host
        self.pass_["handed"]=-1. if self.left else 1.
        self.pass_["passing"]=0.
        self.pass_["touch"]=(0.,0.)
        self.check=ctx.simple_framebuffer((180,320) if self.host else (90,160),components=4)
        for name,slot in (("desk",0),("product",1),("skin",2),("handDepth",3)):
            self.pass_[name]=slot

    def draw(self,f,beat=0.):
        import moderngl as gl
        if self.host:
            start,end=self.grasp["cut"]
            tr=phone_grip.pose(self.geo,(f-start)/(end-start),self.grasp,wide=True,beat=beat)
            track=getattr(self.cam,"follow",None)
            if hasattr(track,"carried_pose"):
                angles=tr[5:7]
                tr=track.carried_pose(tr,f,self.left,self.grasp.get("hold_only",False))
                if self.grasp.get("no_rotate"):
                    tr=(*tr[:5],*angles,*tr[7:])
        else:
            tr=pose(self.kind,self.geo,f,self.grasp)
        if self.event and "anchor" in self.event:
            import phone_actions
            start,end=self.grasp["cut"]
            t=(f if self.host else start+f*(end-start))-self.event["anchor"]
            if self.host:
                ear=self.tracker.sample() if self.tracker and -.14<t<2.45 else None
                tr=phone_actions.adjust(tr,self.event,t,True,ear)
        x,y,w,h,pivot,yaw,roll,s,dx,dy,flex,close,lift,*digits=tr
        # The handle passes between the curled fingertips and thumb, above
        # the palm's centre. Rotate this offset together with the object.
        offset = 88*s if self.kind=="handle" and not self.grasp else 0.
        grip = (x-offset*math.sin(roll),y+offset*math.cos(roll))
        if self.wrap:
            if self.extra and self.event["action"]=="transfer":
                self.pass_["passing"]=1. if t<=.23 else -1.
            else:
                self.rig.draw((x,y,w,h),yaw,roll,flex,digits)
            if self.extra:
                self.extra.draw(self.rig,tr,t)
                if self.event["action"] in phone_actions.SCREEN:
                    touch=phone_actions.swipe(t,self.event["vector"])[:2] if .12<=t<=.79 else (0.,0.)
                    self.pass_["touch"]=touch
        else:
            if enabled():
                digits = _loaded_digits(self.grasp, f, tr)
            self.rig.draw_hand(True,grip,s,(dx,dy),(close,yaw,roll,flex),close,tuple(digits))
        self.cam.ctx.enable_only(0)
        for i,tex in enumerate((self.cam.rgb,self.obj,self.rig.limb,self.rig.depth)):
            tex.use(i)
        self.pass_["box"]=(x,y,w,h)
        self.pass_["orient"]=(pivot,roll,yaw,lift)
        self.pass_["contact"]=close
        self.pass_["planned"]=bool(self.grasp)
        self.pass_["diagnostic"]=True
        self.check.use()
        self.screen.render(vertices=3)
        buf=np.frombuffer(self.check.read(components=4),np.uint8).reshape(-1,4)
        if self.wrap:
            if buf[:5,0].min()<128:
                raise ValueError("Ngón tay không bám đúng hai cạnh điện thoại. Hãy chọn ảnh thẳng máy.")
            if self.extra and self.event["action"] in phone_actions.SCREEN and .12<=t<=.79 and buf[5,0]<128:
                raise ValueError("Đầu ngón trỏ chưa chạm vùng màn hình.")
            buf=buf[6:]
        area,front,back,visible=buf.sum(0)/255.
        if area<26 or visible<area*.37 or (lift>.001 and min(front,back)<2):
            raise ValueError("Mất tiếp xúc hoặc che quá nhiều sản phẩm. Hãy chọn ảnh rõ cạnh hoặc chế độ liền cảnh.")
        self.cam.fbo.use()
        self.pass_["diagnostic"]=False
        if self.host:
            self.cam.ctx.enable_only(gl.BLEND)
            self.cam.ctx.blend_func=gl.ONE,gl.ONE_MINUS_SRC_ALPHA
        self.screen.render(vertices=3)
        if self.host:
            for slot,tex in enumerate((self.cam.rgb,self.cam.depth,self.cam.mouth,self.cam.eyes)):
                tex.use(slot)
        self.cam.ctx.enable_only(gl.DEPTH_TEST)
        return [float(v) for v in (area,front,back,visible/area,lift)]
