"""Real hand motion conditioned on the shape, constrained at contact on an articulated mesh."""
import re
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from PIL import Image
from everyday import TableStage, QUAD, pulse, interval
from motion import Shot
from reach_model import POINTS, trajectory

PROFILES = {
    # measured grasp proxy, extent, depth change, rotation about vertical axis
    "phone": ("plank", (265,530), .145, .33),
    "beauty": ("bottle", (237,484), .205, .17),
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


def shot_for(piece,kind):
    if not geometry(piece,kind):
        return None
    trajectory(PROFILES[kind][0])
    with Image.open(Path(__file__).with_name("assets")/"minh_desk.png") as im:
        return Shot(im.convert("RGB"),overlay=piece, pickup=kind)


@lru_cache(maxsize=6)
def profile(kind):
    return trajectory(PROFILES[kind][0])


def pose(kind, geo, u):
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
uniform bool diagnostic;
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
        color=vec4(item.a,item.a*front,item.a*hand.a*(1.-nearSide),item.a*(1.-front));
        return;
    }
    vec3 rgb=texture(desk,vec2(st.x,1.-st.y)).rgb;
    vec2 shadow=(p-vec2(box.x+7.+lift*35.,920.+lift*16.))/vec2(box.z*.46,12.+lift*51.);
    rgb*=1.-(.34-.235*lift)*exp(-dot(shadow,shadow));
    float shade=textureLod(skin,st+vec2(-.019,.041),5.).a;
    rgb*=1.-.12*shade;
    float ao=textureLod(skin,st+vec2(-.008,.008),3.1).a;
    item.rgb*=1.-contact*ao*.13*nearSide;
    rgb=mix(rgb,item.rgb,item.a);
    rgb=mix(rgb,hand.rgb,hand.a*mix(1.,nearSide,item.a));
    color=vec4(rgb,1.);
}
"""


class Pickup:
    def __init__(self,cam,shot):
        self.kind=shot.pickup
        self.cam=cam
        self.geo=geometry(shot.overlay,self.kind)
        self.rig=TableStage(cam)
        self.rig.holding_item=True
        ctx=cam.ctx
        self.obj=ctx.texture(shot.overlay.size,4,shot.overlay.tobytes())
        self.obj.repeat_x=self.obj.repeat_y=False
        self.obj.build_mipmaps()
        self.pass_=ctx.program(vertex_shader=QUAD,fragment_shader=COMPOSE)
        self.screen=ctx.vertex_array(self.pass_,[])
        self.check=ctx.simple_framebuffer((90,160),components=4)
        for name,slot in (("desk",0),("product",1),("skin",2),("handDepth",3)):
            self.pass_[name]=slot

    def draw(self,f):
        import moderngl as gl
        x,y,w,h,pivot,yaw,roll,s,dx,dy,flex,close,lift,*digits=pose(self.kind,self.geo,f)
        # The handle passes between the curled fingertips and thumb, above
        # the palm's centre. Rotate this offset together with the object.
        offset = 88*s if self.kind=="handle" else 0.
        grip = (x-offset*math.sin(roll),y+offset*math.cos(roll))
        self.rig.draw_hand(True,grip,s,(dx,dy),(close,yaw,roll,flex),close,tuple(digits))
        self.cam.ctx.enable_only(0)
        for i,tex in enumerate((self.cam.rgb,self.obj,self.rig.limb,self.rig.depth)):
            tex.use(i)
        self.pass_["box"]=(x,y,w,h)
        self.pass_["orient"]=(pivot,roll,yaw,lift)
        self.pass_["contact"]=close
        self.pass_["diagnostic"]=True
        self.check.use()
        self.screen.render(vertices=3)
        buf=np.frombuffer(self.check.read(components=4),np.uint8).reshape(-1,4)
        area,front,back,visible=buf.sum(0)/255.
        if area<26 or visible<area*.37 or (lift>.001 and min(front,back)<2):
            raise ValueError("Mất tiếp xúc hoặc che quá nhiều sản phẩm. Hãy chọn ảnh rõ cạnh hoặc chế độ liền cảnh.")
        self.cam.fbo.use()
        self.pass_["diagnostic"]=False
        self.screen.render(vertices=3)
        self.cam.ctx.enable_only(gl.DEPTH_TEST)
        return [float(v) for v in (area,front,back,visible/area,lift)]
