"""One continuous take with Linh. Cue selection and pose sampling in seconds."""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import sin,exp
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from motion import Action, drive, ease
from presentation import with_host, isolate, studio
from speech import envelope

# The forearm is a separate textured mesh. The inner elbow joint is shared
# with the stationary upper arm. Source coordinates are on the 627 x 1254 plate.
OUTLINE = [(353,746),(364,734),(376,721),(388,711),(399,705),(419,701),
    (432,698),(449,691),(464,683),(482,671),(493,668),(505,660),(519,658),
    (536,659),(544,662),(554,666),(568,670),(582,676),(587,680),(585,685),
    (580,687),(573,687),(560,684),(545,680),(555,688),(567,697),(581,704),
    (600,718),(609,724),(615,730),(615,737),(613,738),(615,745),(612,748),
    (600,743),(597,745),(581,742),(574,742),(552,738),(539,733),(524,728),
    (513,723),(496,715),(487,710),(472,720),(452,735),(430,753),(414,763),
    (396,770),(369,779),(361,779),(355,772)]


@lru_cache(maxsize=1)
def separate():
    plate=studio(False).copy()
    matte=Image.new("L",plate.size)
    ImageDraw.Draw(matte).polygon(OUTLINE,fill=255)
    hand=plate.convert("RGBA")
    hand.putalpha(matte.filter(ImageFilter.GaussianBlur(.82)))
    # Reconstruct only the narrow strip of curtain hidden behind the moving
    # forearm. Preserve the crease of the elbow and every visible table pixel.
    mask=np.array(matte.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(1.2)))
    rgb=np.array(plate,dtype=float)
    for x in range(404,622):
        y=np.flatnonzero(mask[:,x]>0)
        if not len(y): continue
        d=(y-y[0]+1)/(y[-1]-y[0]+2)
        cover=mask[y,x,None]/255*ease((x-404)/11)
        column=(1-d[:,None])*rgb[y[0]-1,x]+d[:,None]*rgb[y[-1]+1,x]
        rgb[y,x]+=cover*(column-rgb[y,x])
    return Image.fromarray(rgb.clip(0,255).astype("uint8")),hand.crop((345,635,625,790))


def prepare(image,size):
    from scenes import predict
    return from_piece(image,isolate(image,predict),size)


def from_piece(image,piece,size):
    masked=piece is not None
    host=with_host(piece if masked else image.convert("RGBA"),"table" if masked else "photo",size)
    clean,_=separate()
    return replace(host,image=clean,gesture=12),masked


@dataclass(frozen=True)
class Beat:
    time: float
    weight: float
    hold: float
    detail: float
    side: float


def pulse(t,a,b,c,d):
    return ease((t-a)/(b-a))*(1.-ease((t-c)/(d-c)))


def gauss(x,s):
    return exp(-(x/s)**2)


class Performance:
    def __init__(self,speech):
        power=envelope(speech.samples,speech.rate)
        energy=power/max(.001,float(np.percentile(power,94)))
        # Predicted mouth openings from the two local neural nets distinguish
        # a vowel emphasis from a loud consonant or an instrumental transient.
        jaw=speech.lips[:,0]*(1.-speech.lips[:,3])
        window=np.hanning(17)
        phrase=np.convolve(np.pad(jaw,8),window/window.sum(),"valid")
        salience=.61*energy.clip(0,1.45)+.39*np.clip(phrase/.52,0,1.25)
        self.duration=speech.duration
        self.beats=[]
        self.glances=[]
        self.blinks=[]
        self.rest=[]
        # Stable variation for this performance. Subtitle wrapping alone
        # cannot move a hand or produce new blinks.
        seed=round(sum((j+1)*v for j,v in enumerate(energy[::7]))*997)%2**32
        rng=np.random.default_rng(seed)
        words=speech.words
        events=[]
        last=-5.
        for i,(a,b,w) in enumerate(words):
            word=re.sub(r"[^\w]","",w.casefold())
            lo=max(0,int(a*100))
            segment=energy[lo:max(lo+1,int(100*b))]
            if not segment.size or segment.max()<.08: continue
            keys=salience[lo:lo+len(segment)]
            if np.max(keys)<.105 or np.max(jaw[lo:lo+len(segment)])<.035: continue
            stress=int(np.argmax(keys))
            center=min(b-.01,max(a+.01,.45*(a+b)*.5+.55*(lo+stress)/100))
            detail=word in ("viền","đệm","quai","khóa","đáy","mép","cúc","vải","mặt","nắp","nút","màu")
            action=word in ("nhìn","xem","đây","này","gần","phần","chiếc","điểm","chỗ","nổi","cầm")
            ask=word in ("bạn","thích","chọn","sao","không","nhỉ")
            weight=min(1.,.46*float(keys.max())+.21*float(keys.mean()))
            # Content words compete with acoustic stresses. Suppress small
            # accents in the same breath instead of gesturing for each word.
            score=1.39*detail+1.14*action-.62*ask+weight
            if word in ("và","hay","để","khi","với","thì","là","của","mình","sẽ"): score-=.66
            if a-last>.26 and last >= 0:
                self.rest.append((a,last))
            last=b
            if center>.42 and center<speech.duration-.54:
                events.append((score,center,weight,float(detail),action))
        for score,t,w,detail,action in sorted(events,reverse=True):
            if score<.54 or any(abs(t-e.time)<2.32+.55*w for e in self.beats): continue
            if not (action or detail) and self.beats and score<.8: continue
            s=1 if detail else -1
            level=min(.92,.38+.29*w+.17*detail+.10*action)
            if len(self.beats)%3==1:
                level*=.68
            self.beats.append(Beat(t,level,rng.uniform(.32,.71),detail,s))
        self.beats.sort(key=lambda e:e.time)
        # A hand rarely goes back to exactly the same resting point after
        # every accent. Carry a fraction of the last lift through the breath.
        self.links=[]
        for first,second in zip(self.beats,self.beats[1:]):
            resting = any(first.time < a < second.time and a-b > .65 for a,b in self.rest)
            if second.time-first.time<4.8 and not resting:
                self.links.append((first.time,second.time,rng.uniform(.105,.21),first.side))
        for i,e in enumerate(self.beats):
            if i and e.time-self.glances[-1][0]<3.65: continue
            self.glances.append((e.time,rng.uniform(.27,.61)))
        if not self.glances and self.duration>1.32 and events:
            self.glances=[(max(events)[1],.21)]
        # Prefer pauses without blinking on every turn. Closing and opening
        # are asymmetric. Keep both eyes on the same physical blink.
        target=rng.uniform(1.25,2.35)
        while target<speech.duration-.16:
            span=np.arange(max(.24,target-.40),min(speech.duration-.13,target+.42),.01)
            if not len(span):break
            e=energy[np.minimum(len(energy)-1,(span*100).astype(int))]
            penalty=sum(np.exp(-((span-v.time)/.22)**2) for v in self.beats)
            pos=span[np.argmin(e+.65*abs(span-target)+.75*penalty)]
            self.blinks.append((pos,rng.uniform(.046,.067),rng.uniform(.087,.123)))
            target=pos+rng.uniform(2.28,4.62)
        t=.31
        self.fix=[]
        while t<speech.duration:
            self.fix.append((t,rng.uniform(-.8,.8),rng.uniform(-.39,.35),rng.uniform(.23,.68)))
            t+=rng.uniform(.76,1.85)

        # Distribute small shifts of balance across the sentence. Smooth
        # overlapping transitions keep the head moving while a hand is held.
        self.balance=[]
        at=-.63
        old=np.zeros(3)
        side=rng.choice([-1.,1.])
        while at<self.duration:
            span=rng.uniform(1.08,1.74)
            part=salience[max(0,int(at*100)):int((at+span)*100)]
            level=min(1.,.37+.81*float(part.mean())) if len(part) else .44
            goal=level*np.array([side*rng.uniform(.061,.103),rng.uniform(-.055,.055),
                                 side*rng.uniform(.023,.046)])
            self.balance.append((at,span*1.51,goal-old))
            at+=span
            side*=-1.
            old=goal

    def sample(self,t,ex):
        gaze=head=lean=reach=roll=wrist=touch=0.
        for e in self.beats:
            z=t-e.time
            if not -1.1<z<1.8: continue
            # Clavicle, elbow, wrist and fingers have different inertia.
            start=max(-e.time,-.84)
            end=min(self.duration-e.time,1.46)
            hold=min(e.hold,end*.49)
            lean+=e.weight*pulse(z,start,-.085,hold,end)
            reach+=e.weight*pulse(z,start*.87,.015,hold*.93,end*.965)
            wrist+=e.weight*(.76+.22*e.detail)*pulse(z,start*.64,.12,hold*.99,end*.92)
            touch+=e.weight*(.58+.42*e.detail)*pulse(z,start*.47,.16,hold+.055,end*.82)
            roll+=e.side*e.weight*(gauss(z-.16,.325)-.19*gauss(z+.32,.22))
        for a,b,strength,direction in self.links:
            pause=pulse(t,a+.45,a+1.34,b-.85,b-.16)*strength
            reach+=pause
            wrist+=.69*pause
            roll+=direction*.95*pause
        for marker,stay in self.glances:
            d=t-marker
            gaze+=pulse(d,-min(marker,.54),-min(marker*.69,.40),stay,stay+.19)
            head+=pulse(d,-.41,.04,stay+.02,stay+.61)
        blink=max((gauss(t-at,up if t<at else down) for at,up,down in self.blinks),default=0.)
        dx=dy=0.
        for start,x,y,length in self.fix:
            d=t-start
            if 0<=d<=length+.16:
                dx+=x*pulse(d,0.,.071,length,length+.16)
                dy+=y*pulse(d,0.,.073,length,length+.15)
        breath=.28+.22*sin(1.61*t+.24*sin(1.1*t))+.22*ex.breath+.095*ex.intake
        for onset,previous in self.rest:
            breath+=.125*gauss(t-onset+.18,.29)
        sway,dip,tilt=np.zeros(3)
        for start,length,change in self.balance:
            if start>=t: break
            move=ease((t-start)/length)
            sway+=change[0]*move
            dip+=change[1]*move
            tilt+=change[2]*move
        turn=(dip+.57*ex.pitch-.048*ex.nod-.101*head+.008*sin(1.65*t),
              .35*sway+.51*ex.yaw-.061*head+.015*ex.incline+.007*sin(2.16*t),
              tilt+.47*ex.roll+.018*ex.incline+.021*roll-.018*head)
        eyes=(-1.66*gaze+dx-6.8*turn[1]+.60*ex.refocus,
              4.18*gaze+dy-.47*ex.brow-.22*ex.attention)
        return dict(gaze=eyes,turn=turn,blink=min(1.,blink),beat=lean,
                    posture=(sway+.125*lean+.046*sin(t*.91),breath,.46*ex.nod),
                    affect=(min(.87,.68*ex.brow+.18*ex.attention),.68*ex.smile),
                    carry=.58*sway+.50*ex.carry-.032*lean+.022*sin(1.13*t),
                    warmth=.73*ex.smile,attention=.65*ex.attention,
                    hand=(reach,wrist,touch,roll))



ARM_VERTEX = """
#version 330
in vec2 uv;
out vec2 st;
out float light;
uniform vec4 hand;
uniform float restPalm;
uniform float time;
mat2 turn(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
void main(){
    st=uv;
    vec2 xy=vec2(345.,635.)+uv*vec2(280.,155.);
    vec3 p=vec3(xy,0.);
    float reach=hand.x, settle=hand.y, tip=hand.z, accent=hand.w;
    // Digit weights follow the actual fan of fingers on this open hand.
    float x=xy.x;
    float y=xy.y;
    float crossY=y-.405*(x-552.);
    float thumb=1.-smoothstep(679.,693.,y);
    thumb*=smoothstep(526.,555.,x);
    float flex=smoothstep(532.,566.,x)*(1.-thumb);
    float index=1.-smoothstep(702.,709.,crossY);
    float middle=smoothstep(701.,709.,crossY)*(1.-smoothstep(711.,718.,crossY));
    float ring=smoothstep(711.,718.,crossY)*(1.-smoothstep(721.,729.,crossY));
    float little=smoothstep(721.,729.,crossY);
    float curl=(index*.021+middle*.044+ring*.061+little*.082)*(1.-tip);
    curl+=.018*accent*middle+.012*sin(time*2.7)*ring;
    vec2 knuckle=vec2(544.,crossY-3.);
    p.xy=mix(p.xy,knuckle+turn(-curl)*(p.xy-knuckle),flex);
    p.z+=flex*(.08+.18*tip)*(x-544.);
    vec2 root=vec2(535.,675.);
    p.xy=mix(p.xy,root+turn(-.105*tip+.042*accent)*(p.xy-root),thumb);
    p.z+=thumb*6.*tip;
    // Rotate the wrist in depth about its own pivot before transporting
    // the whole chain around the elbow. The forearm never scales in 3D.
    vec3 wrist=vec3(478.,695.,0.);
    float palm=smoothstep(451.,500.,x);
    vec3 h=p-wrist;
    float curlW=.107-.28*settle+.082*accent;
    h.xz=turn(curlW)*h.xz;
    h.yz=turn(.118*settle-.065*accent)*h.yz;
    // Share the downward turn between the elbow and wrist. Keep the
    // distal palm short of the edge of the frame at rest.
    h.xy=turn(-.082-.139*settle-.19*accent+.024*sin(1.9*time)-.27*restPalm)*h.xy;
    p=mix(p,wrist+h,palm);
    vec3 elbow=vec3(390.,741.,0.);
    vec3 q=p-elbow;
    float swing=.26+.86*reach-.068*accent+.045*sin(.92*time);
    // Lower the open hand as a single forearm about the elbow. The
    // presentation pose and the inferred time law are independent.
    swing+=.27*restPalm;
    q.xz=turn(swing)*q.xz;
    q.xy=turn(.075-.21*reach+.105*accent+.024*sin(1.71*time)+.39*restPalm)*q.xy;
    float joint=smoothstep(394.,443.,x);
    vec3 projected=elbow+q/(1.-q.z*.00081);
    p=mix(p,projected,joint);
    light=1.+.028*reach-.048*settle*palm-.035*p.z/195.;
    vec2 screen=(p.xy-vec2(0.,69.66667))/vec2(627.,1114.66667);
    gl_Position=vec4(screen*vec2(2.,-2.)+vec2(-1.,1.),-p.z/450.,1.);
}
"""
ARM_FRAGMENT = """
#version 330
uniform sampler2D handMap,product;
in vec2 st;
in float light;
out vec4 color;
void main(){
    vec4 pixel=texture(handMap,st);
    if(pixel.a<.01) discard;
    vec2 pos=gl_FragCoord.xy/vec2(textureSize(product,0));
    float mask=texture(product,vec2(pos.x,1.-pos.y)).a;
    color=vec4(pixel.rgb*light,pixel.a*(1.-mask));
}
"""


class Presenter:
    def __init__(self,cam,speech,track=None):
        self.track=track or Performance(speech)
        self.linked=track is not None
        self.cam=cam
        self.shader=cam.ctx.program(vertex_shader=ARM_VERTEX,fragment_shader=ARM_FRAGMENT)
        self.shader["handMap"]=9
        self.shader["product"]=6
        _,hand=separate()
        self.skin=cam.ctx.texture(hand.size,4,hand.tobytes())
        self.skin.repeat_x=self.skin.repeat_y=False
        self.skin.build_mipmaps()
        self.mesh=cam.ctx.vertex_array(self.shader,[(cam.vertices,"2f","uv")],cam.indices)

    def draw(self,t,pose,ex,*,free_hand=True):
        import moderngl as gl
        cam=self.cam
        params=self.track.sample(t) if self.linked else self.track.sample(t,ex)
        hand=params.pop("hand")
        cam.fbo.use()
        cam.fbo.clear()
        cam.ctx.enable_only(gl.DEPTH_TEST)
        p=cam.program
        drive(p,t,0.,0,pose,ex,None,12,Action(-3.,-2.,.2,.2))
        p["camera"]=(0.,0.,0.)
        p["screenShift"]=(0.,0.)
        for name,value in params.items():
            p[name]=value
        cam.mesh.render()
        if not free_hand:
            return
        self.shader["time"]=t
        self.shader["hand"]=hand
        self.shader["restPalm"]=self.track.palm_rest(t) if hasattr(self.track,"palm_rest") else 0.
        self.skin.use(9)
        cam.ctx.enable_only(gl.BLEND)
        cam.ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        self.mesh.render()
        cam.ctx.enable_only(gl.DEPTH_TEST)
