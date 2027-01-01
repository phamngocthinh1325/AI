"""Articulated tabletop performance. Coordinates use a 720 x 1280 stage."""
from dataclasses import dataclass
from functools import lru_cache
from math import exp, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from motion import Shot, ease, drive, Action
from presentation import grounded, original, isolate
from gesture_timing import enabled

BASE = Path(__file__).resolve().parent
ASSETS = BASE/"assets"
CREDIT = ("Voice: vi_VN-diemdam-medium / vnhellboy, Piper, VAIS-1000 (CC BY 4.0). "
          "https://huggingface.co/vnhellboy/vietnamese-piper-voices")


@lru_cache(maxsize=1)
def speaker():
    from speech import PiperVoice
    path = BASE/"models/minh.onnx"
    from prepare_models import MINH_FILES, verify
    if not all(verify(path.parent/name,size,digest) for name,(_,size,digest) in MINH_FILES.items()):
        raise RuntimeError("Thiếu hoặc hỏng giọng Minh. Chạy python prepare_models.py --minh để cài lại.")
    return PiperVoice.load(path,include_alignments=True)


def host(layer=None, target=(0.,0.)):
    with np.load(ASSETS/"minh_face.npz",allow_pickle=False) as data:
        return Shot(Image.open(ASSETS/"minh.png").convert("RGB"),
                    tuple(data["mouth"]),tuple(data["eyes"]),11,portrait="minh",
                    overlay=layer,contact=target)


def review(images, size):
    from scenes import predict
    piece = isolate(images[0],predict)
    masked = piece is not None
    if not masked:
        piece = images[0].convert("RGBA")
    bounds = (253,198)
    width,height = ImageOps.contain(piece,bounds).size
    image = grounded(piece,444,1152,bounds,size)
    # Follow the visible edge even for a hollow object or a diagonal silhouette.
    alpha = np.asarray(piece.getchannel("A").resize((width,height)))
    y,x = np.where(alpha>65)
    if len(x):
        hit = np.argmin((x+.075*width)**2+(y-.23*height)**2)
        target = (444-width//2+int(x[hit])-26,1152-height+int(y[hit])-15)
    else:
        target = (444-width//2-26,1152-height-15)
    first = host(image,target)
    if masked:
        desk = ImageOps.fit(Image.open(ASSETS/"minh_desk.png").convert("RGB"),size)
        product = grounded(piece,360,920,(588,670),size)
        desk.paste(product,mask=product.getchannel("A"))
        close = Shot(desk)
    else:
        close = original(images[0],True,size)
    return [first,*[original(im,size=size) for im in images],close,first],masked


def interval(t,a,b):
    return ease((t-a)/(b-a))


def pulse(t,a,b,c,d):
    return interval(t,a,b)*(1.-interval(t,c,d))


@dataclass(frozen=True)
class Reach:
    start: float
    span: float

    intent: bool | None = None

    @classmethod
    def for_speech(cls,words,start,end,*,captions=()):
        if enabled():
            from action_plan import cue
            hit = cue(words or captions, ("point",), start, end)
            length = end-start
            if hit is None or length < 1.45:
                return cls(0., 1., False)
            # Reserve an eye lead and a full return to rest before the cut.
            span = min(2.94, length-.28, max(1.15, (hit-start+.48)/.395),
                       max(1.15, (end-hit+.42)/.605))
            onset = max(.19, min(hit-start-.395*span, length-span-.08))
            if abs(onset+.395*span-(hit-start)) > .82:
                return cls(0., 1., False)
            return cls(onset, span, True)
        # Seconds relative to the current take. Prefer the demonstrative word.
        target = (end-start)*.46
        marks = [(a+b)*.5-start for a,b,w in words if start<=a<end and
                 w.strip(".,!?").casefold() in ("này","đây","chỗ","nhìn","tròn","xem")]
        hit = min(marks,key=lambda p:abs(p-target),default=target)
        span = min(2.94,(end-start)*.89)
        return cls(max(.02,min(hit-.37*span,end-start-span-.025)),max(.01,span))

    def take(self,index,first_end):
        point = index==0 and first_end>=1.45 if self.intent is None else self.intent
        return "photo" if point else "return"

    def frame(self,t):
        u = (t-self.start)/self.span
        if self.intent is False:
            return u,0.,0.,0.,0.
        if self.intent:
            from flight import progress
            if u <= 0. or u >= 1.:
                reach = 0.
            elif u < .35:
                reach = progress(u/.35, .35*self.span)
            elif u > .655:
                reach = 1.-progress((u-.655)/.345, .345*self.span)
            else:
                reach = 1.
            # Finger extension is not trained on wrist data.
            extend = pulse(u,.06,.395,.61,.94)
            focus = pulse(u,-.18/self.span,-.05/self.span,.46,.68)
            transfer = pulse(u,-.035/self.span,.39,.64,.995)
            return u,reach,extend,focus,transfer
        reach = pulse(u,.0,.35,.655,1.)
        extend = pulse(u,.06,.395,.61,.94)
        focus = pulse(u,.045,.24,.46,.68)
        transfer = pulse(u,.02,.39,.64,.995)
        return u,reach,extend,focus,transfer


@dataclass(frozen=True)
class Grasp:
    x: float
    y: float
    height: float
    close: float
    roll: float
    yaw: float
    dx: float
    dy: float
    wrist: float


def grip(t):
    # Approach, slow before contact, preload, lift, examine, return,
    # unload, withdraw. Both loads share one rigid pivot during contact.
    enter = .87*interval(t,.25,1.26)+.13*interval(t,1.22,1.74)
    exit_ = interval(t,5.56,6.78)
    near = enter-exit_
    lift = pulse(t,2.03,3.12,4.31,5.23)
    hold = pulse(t,1.65,1.98,5.33,5.72)
    inspect = pulse(t,2.55,3.64,3.76,4.97)
    settle = exp(-((t-5.245)/.048)**2)
    height = 217*lift+7*pulse(t,2.51,3.02,3.08,3.64)
    return Grasp(397-40*lift+30*inspect+14*interval(t,4.45,5.18),766-height,
                 height,hold,.125*lift-.345*inspect,.54*inspect-.13*lift,
                 -654*(1.-near)-28*exit_,
                 -104*(1.-near)-110*pulse(t,.33,1.16,1.27,1.87)
                 -126*pulse(t,5.36,5.96,6.,6.86)+1.3*settle,
                 .152*(1.-hold)-.094*pulse(t,.5,1.02,1.16,1.52))


def camera_motion(t):
    # Low-amplitude operator drift shared by all layers, with no per-frame jitter.
    return (2.6*sin(1.21*t)+.92*sin(2.39*t+.4)+.24*sin(5.7*t),
            2.1*sin(1.63*t+.31)+1.18*sin(2.16*t+.74)+.18*sin(6.4*t),
            .0022*sin(1.37*t+.52)+.0007*sin(4.1*t),1.022+.003*sin(.84*t))


# Texture samples are lifted onto separate forearm, palm and digit surfaces.
# All angles are in radians. Depth is positive toward the viewer.
HAND = """
#version 330
in vec2 uv;
uniform bool grasp;
uniform vec4 aperture;
uniform bool holdingItem;
uniform vec3 gripLocal;
uniform vec2 rimGrip;
uniform bool planned;
uniform vec2 anchor;
uniform vec4 jointPose;
uniform vec3 motion;
uniform float scale, proximity;
out vec2 texUV;
out float light;
out float depth;
const vec2 stage=vec2(720.,1280.);
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
void main(){
    vec2 xy = uv*vec2(1254.,627.);
    if(grasp) xy.y+=627.;
    texUV=xy/1254.;
    float curl=jointPose.x, twist=jointPose.y, roll=jointPose.z, flex=jointPose.w;
    float x=xy.x,y=xy.y;
    vec3 v=vec3(xy,0.);
    vec2 centre;
    float palm=smoothstep(446.,660.,x);
    float digit=0.;
    if(grasp){
        centre=vec2(1007.,1009.);
        float thumb=smoothstep(923.,1025.,y)*smoothstep(702.,851.,x);
        float fingers=smoothstep(912.,1070.,x)*(1.-smoothstep(932.,1002.,y));
        float tip=smoothstep(1044.,1165.,x)*fingers;
        float joint=smoothstep(806.,954.,x)*thumb;
        // Thumb opposition and two finger hinges close before lift.
        vec2 base=vec2(806.,1012.);
        v.xy=mix(v.xy,base+rot(.28*(1.-curl)-.047*curl)*(v.xy-base),thumb);
        v.xy+=vec2(-19.,5.)*(1.-curl)*joint;
        vec2 knuckle=vec2(971.,781.);
        v.xy=mix(v.xy,knuckle+rot(-.29*(1.-curl)+.103*curl)*(v.xy-knuckle),fingers);
        vec2 hinge=vec2(1099.,822.);
        v.xy=mix(v.xy,hinge+rot(-.27*(1.-curl)+.126*curl)*(v.xy-hinge),tip);
        // Residual opening for index, middle, ring and little finger.
        float indexMix=smoothstep(1090.,1175.,x);
        float outerMix=smoothstep(985.,1090.,x);
        float opening=mix(mix(aperture.w,aperture.z,outerMix),
                          mix(aperture.y,aperture.x,indexMix),smoothstep(1010.,1110.,x));
        v.y-=38.*opening*fingers;
        v.x+=15.*opening*tip;
        v.y+=20.*aperture.x*joint;
        v.z=123.*thumb-82.*fingers+24.*palm;
        if(holdingItem) {
            // The four fingertips wrap behind the far face. Only the opposing
            // thumb can move over the near face, even during wrist rotation.
            v.z=mix(-96.,119.,smoothstep(922.,1012.,y));
        }
        digit=thumb+fingers;
    }else{
        centre=vec2(1188.,526.);
        float index=smoothstep(829.,1028.,x)*smoothstep(95.,236.,y);
        float distal=smoothstep(1058.,1167.,x);
        vec2 hinge=vec2(905.,251.);
        v.xy=mix(v.xy,hinge+rot(.43*(1.-curl))*(v.xy-hinge),index);
        hinge=vec2(1086.,422.);
        v.xy=mix(v.xy,hinge+rot(.19*(1.-curl))*(v.xy-hinge),distal);
        float loose=(1.-smoothstep(820.,1045.,x))*smoothstep(291.,430.,y);
        v.y+=18.*(1.-curl)*loose;
        v.z=54.*index+42.*loose;
        digit=index;
    }
    if(planned) {
        // Measure the thumb and finger bases in the same local frame as
        // the grasp point. Bring the distal joints behind the near plane
        // before rotating the common assembly about the object.
        centre-=gripLocal.xy;
        // At the web of the thumb the skin curves around the edge.
        // Cap the depth gradient before the nail and the finger bases.
        float thumb=smoothstep(959.,1020.,y+clamp(.86*(847.-x),-12.,43.));
        float fingers=(1.-thumb)*smoothstep(886.,1006.,x);
        float distal=max(0.,v.x-1067.);
        // The outer pads extend past the far edge of an upright object.
        // A rounded bottle requires more curl than a flat display.
        float bend=rimGrip.x>0. ? mix(.52,.35,smoothstep(1.74,1.87,rimGrip.x))
                               : mix(.78,1.04,gripLocal.z);
        float wrap=curl*bend;
        v.x-=distal*(1.-cos(wrap))*fingers;
        v.z=mix(-37.,24.,thumb)-distal*sin(wrap)*fingers*.44;
        // Begin with the thumb opposed, then close at the metacarpal
        // joint. Both rotations are local, with no scaling of the nail.
        if (rimGrip.x > 0.) {
            float angle=-rimGrip.x*(1.112-.112*curl);
            vec2 kn=vec2(796.,1004.);
            float hinge=smoothstep(693.,853.,x)*thumb;
            v.xy=mix(v.xy,kn+rot(angle)*(v.xy-kn),hinge);
            vec2 bridge=vec2(846.,940.);
            v.xy=mix(v.xy,bridge+rot(rimGrip.y)*(v.xy-bridge),fingers);
        }
    }
    vec3 arm=v-vec3(centre,0.);
    if(planned) arm.xy=rot(gripLocal.z)*arm.xy;
    arm.xz=rot(twist)*arm.xz;
    arm.xy=rot(roll)*arm.xy;
    // Wrist flexion is independent of the angle made by the forearm.
    vec3 wrist=vec3(vec2(529.,grasp?888.:213.)-centre,0.);
    if(planned) wrist.xy=rot(gripLocal.z)*wrist.xy;
    wrist.xz=rot(twist)*wrist.xz;
    wrist.xy=rot(roll)*wrist.xy;
    vec3 forearm=vec3(x-529.,y-(grasp?888.:213.),0.);
    forearm.xy=rot(flex)*forearm.xy;
    forearm.z-=max(0.,529.-x)*.20;
    arm=mix(wrist+forearm,arm,palm);
    // Match the object's projection exactly while grasping. Preserve
    // the previous camera transform for static and Standard shots.
    float perspective=planned ? scale/2100. : .00023;
    vec2 screen=anchor+motion.xy+arm.xy*scale/(1.-arm.z*perspective);
    depth=arm.z*scale;
    light=1.-.064*twist-.043*digit*curl+.028*roll-.068*proximity;
    gl_Position=vec4(screen/stage*vec2(2.,-2.)+vec2(-1.,1.),clamp(-depth/500.,-.95,.95),1.);
}
"""

SKIN = """
#version 330
in vec2 texUV;
in float light,depth;
uniform sampler2D skin;
out vec4 color;
void main(){
    vec4 px=texture(skin,texUV);
    if(px.a<.06)discard;
    color=vec4(px.rgb*vec3(1.,1.006,1.028)*light,px.a);
}
"""
QUAD = """
#version 330
out vec2 st;
void main(){
    st=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(st*2.-1.,0.,1.);
}
"""
FILM = """
#version 330
uniform sampler2D source, limbs, distances;
uniform vec4 lens, prop;
uniform vec3 angles;
uniform float press, exposure;
uniform bool showHand, closeup;
in vec2 st;
out vec4 color;
const vec2 stage=vec2(720.,1280.);
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
float grain(vec2 v){
    vec3 q=fract(vec3(v.xyx)*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
vec2 uv(vec2 pos){return vec2(pos.x/720.,1.-pos.y/1280.);}
float armAlpha(vec2 p,float lod){
    if(p.x<0. || p.y<0. || p.x>720. || p.y>1280.) return 0.;
    return textureLod(limbs,uv(p),lod).a;
}
void main(){
    vec2 p=stage*(vec2(st.x,1.-st.y)-.5);
    p=rot(lens.z)*p/lens.w+stage*.5+lens.xy;
    vec2 sampleUV=uv(p);
    vec3 rgb=texture(source,sampleUV).rgb;
    float h=prop.w;
    float table=closeup?1.:smoothstep(924.,937.,p.y);
    vec4 hand=showHand?texture(limbs,sampleUV):vec4(0.);
    float handZ=(.5-texture(distances,sampleUV).r)*1000.;
    if(showHand && table>.0){
        vec2 shift=vec2(31.+.23*h,64.+.51*h);
        float shadow=armAlpha(p-shift,5.1);
        float near=armAlpha(p-shift*.7,4.3);
        rgb*=1.-(.125*shadow+.064*near)*table*vec3(.81,1.,1.15);
    }
    float radius=prop.z;
    if(radius>0.){
        vec2 q=(p-prop.xy)/radius;
        // Contact and broad penumbra are projected onto the table, not
        // parented to the object's vertical screen position.
        vec2 delta=q-vec2(0.,(closeup?.86:.955)+h/radius);
        vec2 contact=delta/vec2(.76,.212);
        vec2 far=(delta-vec2(.47+.32*h/radius,.015+.12*h/radius))/
                      (vec2(1.,.37)+.15*h/radius);
        float soft=.47*exp(-dot(far,far)*1.25)/(1.+.006*h);
        float sharp=.58*exp(-dot(contact,contact)*1.43)*exp(-h*.082);
        rgb*=1.-(soft+sharp)*table*vec3(.89,1.,1.17);
        float r=length(q);
        if(r<1.02){
            // Orthographic sphere intersection and normals in local space.
            vec3 normal=vec3(q,sqrt(max(0.,1.-r*r)));
            vec3 axis=normalize(vec3(-.35,-.59,.81));
            axis.xz=rot(-angles.y)*axis.xz;
            axis.xy=rot(angles.x)*axis.xy;
            vec3 local=normal;
            local.xy=rot(-angles.x)*local.xy;
            local.xz=rot(angles.y)*local.xz;
            float fleck=grain(floor((local.xy+local.z*.24)*256.))-.5;
            float stamp=length(normal-axis);
            float rim=smoothstep(.052,.083,stamp)*(1.-smoothstep(.086,.123,stamp));
            vec3 n=normalize(normal-2.4*rim*(normal-axis));
            vec3 sun=normalize(vec3(-.71,-.86,.58));
            float light=max(0.,dot(n,sun));
            float window=pow(max(dot(n,normalize(sun+vec3(0.,0.,1.))),0.),13.);
            vec3 base=vec3(.135,.359,.423);
            vec3 paint=base*(.48+.68*light)+vec3(.032,.043,.045)+.123*window;
            paint+=vec3(.098,.057,.031)*pow(max(n.y,0.),2.);
            paint*=1.-.50*(1.-smoothstep(.071,.093,stamp));
            paint+=.024*fleck+.06*pow(1.-normal.z,3.);
            paint*=1.-.21*smoothstep(.57,1.,normal.y)*exp(-h*.05);
            if(showHand){
                float cover=armAlpha(p+vec2(-11.,-16.),4.1);
                float tight=armAlpha(p+vec2(-4.,-6.),2.55);
                paint*=1.-press*(.19*cover+.18*tight);
            }
            float alpha=1.-smoothstep(.993,1.006,r);
            rgb=mix(rgb,paint,alpha);
            if(closeup && handZ<0.) hand.a*=1.-alpha;
        }
    }
    if(showHand){
        // The hand and table share the same camera transform.
        rgb=mix(rgb,hand.rgb,hand.a);
    }
    vec2 d=st-.5;
    float edge=1.025-.124*dot(d,d);
    color=vec4(rgb*edge*exposure,1.);
}
"""


class TableStage:
    """Render the character, the articulated hand and a shared optical pass."""
    def __init__(self,cam):
        import moderngl as gl
        ctx = cam.ctx
        size = cam.size
        self.cam = cam
        self.ctx = ctx
        self.scene = ctx.texture(size,4)
        self.main = ctx.framebuffer(self.scene,ctx.depth_renderbuffer(size))
        self.limb = ctx.texture(size,4)
        self.depth = ctx.depth_texture(size)
        self.depth.compare_func = ""
        self.depth.filter = gl.NEAREST,gl.NEAREST
        self.buffer = ctx.framebuffer(self.limb,self.depth)
        skin = Image.open(ASSETS/"minh_hands.png").convert("RGBA")
        self.skin = ctx.texture(skin.size,4,skin.tobytes())
        self.skin.build_mipmaps()
        for texture in (self.skin,self.limb,self.scene,self.depth):
            texture.repeat_x = texture.repeat_y = False
        self.hand = ctx.program(vertex_shader=HAND,fragment_shader=SKIN)
        self.hand["skin"] = 9
        self.mesh = ctx.vertex_array(self.hand,[(cam.vertices,"2f","uv")],cam.indices)
        self.post = ctx.program(vertex_shader=QUAD,fragment_shader=FILM)
        for key,slot in (("source",10),("limbs",11),("distances",12)):
            self.post[key] = slot
        self.screen = ctx.vertex_array(self.post,[])

    def draw_hand(self,grasp,anchor,s,offset,rotation,pressure,aperture=(0.,)*4):
        import moderngl as gl
        self.buffer.use()
        self.buffer.clear(0.,0.,0.,0.)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.skin.use(9)
        self.hand["grasp"] = grasp
        self.hand["aperture"] = aperture
        self.hand["holdingItem"] = getattr(self,"holding_item",False)
        self.hand["gripLocal"] = getattr(self,"grip_local",(0.,0.,0.))
        self.hand["rimGrip"] = getattr(self,"rim_grip",(0.,0.))
        self.hand["planned"] = hasattr(self,"grip_local")
        self.hand["anchor"] = anchor
        self.hand["scale"] = s
        self.hand["motion"] = (*offset,0.)
        self.hand["jointPose"] = rotation
        self.hand["proximity"] = pressure
        self.mesh.render()
        self.limb.build_mipmaps()

    def draw(self,kind,t,pose,ex,reach,contact=(0.,0.),clock=None):
        import moderngl as gl
        cam = self.cam
        clock = t if clock is None else clock
        self.main.use()
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.main.clear()
        p = cam.program
        # Only use the speaking muscles here. Prop-specific offsets are
        # evaluated on this same clock rather than the stock clothing actions.
        drive(p,clock,0.,0,pose,ex,None,cam.gesture,Action(-5.,-4.,.2,.2))
        p["camera"] = (0.,0.,0.)
        p["screenShift"] = (0.,0.)
        closeup = kind=="lift"
        pointing = kind in ("talk","photo") and reach.intent is not False
        u,hand,extension,focus,lean = reach.frame(t)
        if not pointing:
            hand=extension=focus=lean=0.
        if kind=="turn":
            head = interval(t,.99,1.80)
            gaze = interval(t,.87,1.035)
            settle = interval(t,1.46,2.64)
            blink = exp(-((t-1.155)/(.064 if t<1.155 else .095))**2)
            blink += exp(-((t-3.46)/.073)**2)
            p["beat"] = 0.
            p["blink"] = min(1.,blink)
            p["gaze"] = (-3.4*(1.-gaze)+1.15*(gaze-head),5.1*(1.-gaze)+.83*blink)
            p["turn"] = (-.174*(1.-head)+.049*head-.051*settle+.018*sin(3.2*t),
                         -.206*(1.-head)+.036*head-.05*settle,-.066+.108*head-.048*settle)
            p["posture"] = (-.51+.98*settle,.53+.27*sin(t*2.9),0.)
            p["carry"] = -.096+.17*head-.047*settle
            p["affect"] = (.27*head,.4*settle)
            p["warmth"] = .43*settle
        elif not closeup:
            p["beat"] = pulse(u,0.,.27,.68,1.) if pointing else 0.
            p["gaze"] = (1.7*focus-.65*ex.yaw,5.3*focus-.42*ex.brow)
            look = pulse(u,-.065/reach.span,.18,.50,.77) if pointing and reach.intent else focus
            pitch,yaw,roll = .69*ex.pitch-.062*ex.nod,.78*ex.yaw,.76*ex.roll
            p["turn"] = (pitch-.108*look,yaw+.081*look,roll-.027*lean)
            p["posture"] = (-.28*lean+.092*ex.breath,ex.breath,ex.nod)
            p["carry"] = ex.carry+.038*lean
            if enabled() and kind in ("photo","return") and getattr(cam,"follow",None) is not None:
                sample = cam.follow.sample(clock)
                x,y,z = sample["turn"]
                chest = sample["chest"]
                p["turn"] = (.55*x+.45*pitch-.108*look,
                             .55*y+.45*yaw+.081*look,.55*z+.45*roll-.027*lean)
                p["posture"] = (-.28*lean+.092*ex.breath+.5*chest[1],ex.breath,ex.nod)
                p["carry"] = ex.carry+.038*lean+.2*chest[0]
        cam.mesh.render()
        prop=(0.,0.,0.,0.)
        roll=twist=pressure=0.
        if closeup:
            m=grip(t)
            prop=(m.x,m.y,148.,m.height)
            roll,twist,pressure=m.roll,m.yaw,m.close
            self.draw_hand(True,prop[:2],148./158.,(m.dx,m.dy),
                           (m.close,-.67*m.yaw,m.roll,.46*m.roll+m.wrist),pressure)
        if kind=="talk":
            prop=(438.,1078.,83.,0.)
            contact=(388.,980.)
        if pointing and hand>.001:
            pressure=extension*.43
            arc=4.*hand*(1.-hand)
            flick=0. if reach.intent else exp(-((u-.429)/.073)**2)
            sway=0. if reach.intent else extension
            # The fingertip rises from the lap, then follows a lower path
            # back to the elbow. Keep the endpoint relative to the item.
            down=interval(u,.51,.72)
            lift=126.-74.*down
            offset=(-(contact[0]+37.)*(1.-hand)+6.*flick,
                    (1156.-contact[1])*(1.-hand)-lift*arc+11.*flick+5.*sin(11.*u)*sway)
            roll=-.095+.118*(1.-extension)+.042*sin(10.*u)*sway
            self.draw_hand(False,contact,.411,offset,
                           (extension,.048*lean,roll,-.27-.19*arc+.038*down),pressure)
        cam.fbo.use()
        self.ctx.enable_only(0)
        self.scene.use(10)
        self.limb.use(11)
        self.depth.use(12)
        self.post["lens"] = camera_motion(clock)
        self.post["exposure"] = 1.+.003*sin(1.07*clock)
        self.post["prop"] = prop
        self.post["angles"] = (roll,twist,0.)
        self.post["press"] = pressure
        self.post["showHand"] = bool(closeup or (pointing and hand>.001))
        self.post["closeup"] = closeup
        self.screen.render(vertices=3)
        self.ctx.enable_only(gl.DEPTH_TEST)
