"""Foreground arm rig for close-ups of user-supplied clothes and accessories."""

from functools import lru_cache
from math import dist

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from prepare_models import ROOT
from motion import RIG


# Texture coordinates are measured in the two studio sheets. These contours include
# the spaces between the fingers so the actual product remains visible through them.
REGIONS = {
    "point": ("headphones", (176, 1134, 408, 1536), [
        (184,1536),(192,1434),(207,1386),(195,1353),(192,1332),
        (199,1316),(210,1311),(216,1293),(226,1287),(239,1288),
        (242,1272),(251,1263),(262,1262),(293,1280),(309,1262),
        (333,1217),(359,1163),(369,1150),(375,1147),(383,1147),
        (388,1154),(387,1168),(371,1212),(349,1262),(337,1308),
        (335,1340),(311,1397),(277,1461),(270,1536)]),
    "collar": ("cardigan", (470, 1290, 728, 1672), [
        (470,1553),(479,1525),(494,1502),(501,1496),(524,1430),(529,1426),
        (539,1430),(575,1341),(582,1333),(603,1326),(633,1304),(650,1304),
        (676,1309),(695,1314),(699,1319),(694,1327),(686,1330),(671,1329),
        (697,1343),(716,1357),(711,1364),(703,1366),(692,1363),(688,1389),
        (683,1394),(677,1390),(672,1381),(656,1391),(609,1458),(614,1464),
        (595,1503),(584,1532),(567,1612),(558,1672),(470,1672)]),
    "ear": ("headphones", (0, 275, 196, 764), [
        (18,677),(24,644),(44,592),(83,508),(109,448),(118,437),(119,422),
        (106,375),(108,368),(114,356),(118,329),(123,325),(139,292),
        (143,290),(148,304),(143,317),(154,316),(170,318),(168,325),
        (159,329),(150,328),(170,343),(166,348),(157,348),(149,343),
        (149,374),(153,383),(164,386),(170,365),(179,348),(189,352),
        (185,375),(177,421),(165,438),(159,446),(132,546),(120,608),
        (116,664),(109,699),(87,733),(66,749),(50,751),(30,741),(22,729)])
}


@lru_cache(maxsize=2)
def texture(kind):
    name, box, contour = REGIONS[kind]
    with Image.open(ROOT / "assets" / (name + ".png")) as sheet:
        rgba = sheet.crop(box).convert("RGBA")
    mask = Image.new("L", rgba.size)
    ImageDraw.Draw(mask).polygon([(x-box[0], y-box[1]) for x, y in contour], fill=255)
    if kind=="ear":
        # The source thumb disappears under the earpad. Round off the
        # two occluded fingertips before the moving hand enters frame.
        yy,xx=np.mgrid[:mask.height,:mask.width]
        aa=np.array(mask)
        for x,y,r in ((142,26,6),(178,86,12)):
            cap=(abs(xx-x)<r+4)&(yy<y)&(yy>y-r-7)
            aa[cap&((xx-x)**2+(yy-y)**2>r*r)]=0
        mask=Image.fromarray(aa)
    rgba.putalpha(mask.filter(ImageFilter.GaussianBlur(.95)))
    return rgba


VERTEX = RIG + """
uniform vec2 skinSize, anchor;
uniform float follow, pressure;
uniform bool collar, shadow, point;
out float shade;
void main() {
    vec2 px = uv*skinSize;
    vec2 wrist = collar ? vec2(101.,150.) : vec2(143.,156.);
    vec2 fingertip = collar ? vec2(246.,68.) : vec2(169.,45.);
    float scale = collar ? 1.39 : (gesture==13 ? 2.48 : 2.15);
    if(point) {
        wrist=vec2(60.,310.);
        fingertip=vec2(200.,14.);
        scale=1.28;
    }
    // Project the contact point with exactly the same joints, depth and camera
    // as the garment or ear. Keep the finger planted during the hold.
    vec4 target=projectPoint(anchor/size);
    vec2 contact=(target.xy/target.w*vec2(1.,-1.)+1.)*size*.5;
    // The elbow sweeps out first. Rotate the palm around the wrist and
    // solve back from the fingertip, which is constrained for the entire hold.
    float reach=beat;
    float liftArc=4.*reach*(1.-reach);
    vec2 tip=(fingertip-wrist)*scale;
    vec3 p=vec3((px-wrist)*scale,0.);
    if(collar) {
        p.y+=2.05*max(0.,px.y-wrist.y);
        p.x-=.46*max(0.,px.y-210.);
    }
    if(point) {
        p.y+=max(0.,px.y-306.)*4.15;
        p.x-=max(0.,px.y-306.)*1.40;
    }
    // The index fingertip is the fixed contact. Curl the remaining fingers
    // from the knuckles as the wrist settles, allowing the thumb to oppose.
    float tuck=follow+.14*pressure;
    if (point) {
        float fingers=1.-smoothstep(110.,146.,px.x);
        p.y+=9.*tuck*fingers*(1.-smoothstep(116.,215.,px.y));
    } else if (collar) {
        float fingers=smoothstep(84.,101.,px.y)*(1.-smoothstep(110.,151.,px.y));
        p.x-=9.*fingers*tuck;
        p.z-=8.*fingers*tuck;
    } else {
        float thumb=smoothstep(58.,86.,px.y)*(1.-smoothstep(110.,150.,px.y));
        p.x+=9.*thumb*tuck;
        p.y-=8.*thumb*tuck;
        if (gesture==13) {
            // Lay the thumb under the cup and the raised index against
            // its outer edge. The other two fingertips touch its face.
            float index=(1.-smoothstep(145.,157.,px.x))*(1.-smoothstep(35.,73.,px.y));
            p.x+=13.*index*tuck-16.*thumb*tuck;
            p.y+=6.*thumb*tuck;
        }
    }
    float hand=1.-smoothstep(wrist.y-18.,wrist.y+20.,px.y);
    float flex=.46*(reach-follow)+.023*pressure;
    float swing=-.34*(1.-reach)-.10*liftArc;
    // Point across the body from the presenter's free elbow, rather than
    // extending another vertical forearm from the bottom of the frame.
    bool fittedPoint=point && coordinatedWear && framing.x>0.;
    if(fittedPoint){
        // Keep the forearm behind the left edge until the index enters.
        // The elbow leads the wrist, which rolls into the same final pose.
        swing=mix(-.13,.52,reach)-.065*liftArc;
    } else if(point) swing+=.52*reach;
    float tilt=.16*(1.-follow)+.018*pressure;
    vec3 tip3=vec3(tip,0.);
    tip3.xy=spin(flex)*tip3.xy;
    tip3.yz=spin(tilt)*tip3.yz;
    p.xy=spin(flex*hand)*p.xy;
    p.yz=spin(tilt*hand)*p.yz;
    p-=tip3;
    p.xy=spin(swing)*p.xy;
    float palm=sin(3.14159*clamp(uv.x,0.,1.));
    p.z-=18.*palm*hand*smoothstep(0.,110.,length(p.xy));
    float drop=point ? 660. : (collar ? 530. : 570.);
    vec2 path=vec2(point ? -490. : -330.,drop)*(1.-reach)+vec2(-34.,-46.)*liftArc;
    if(fittedPoint){
        // The collar is already near the left edge in this close-up. Travel
        // from just outside that edge instead of traversing an entire torso.
        // End both arcs exactly on the moving projected cloth anchor.
        float run=max(54.,contact.x+54.);
        float fall=clamp(.83*run,190.,385.);
        path=vec2(-run,fall)*(1.-reach);
        path+=vec2(-.04,.045+.22*(follow-reach))*run*liftArc;
    }
    vec2 screen=contact+path+p.xy/(1.+p.z/1940.);
    if(shadow) screen+=vec2(7.,13.)*(1.6-.95*reach);
    gl_Position=vec4((screen-vec2(360.,640.))/vec2(360.,-640.),0.,1.);
    coords=uv;
    shade=.954+.046*reach-.014*pressure;
}
"""

FRAGMENT = """
#version 330
uniform sampler2D skin;
uniform float beat;
uniform bool collar, shadow;
uniform vec3 sleeve;
in vec2 coords;
in float shade;
out vec4 color;
void main(){
    vec4 pixel=texture(skin,coords);
    if(shadow){
        color=vec4(.15,.055,.035,(.055+.185*beat)*textureLod(skin,coords,3.).a);
        return;
    }
    if(collar){
        // Carry the garment's colour onto the raised sleeve, retaining rib shadows.
        vec2 xy=coords*vec2(258.,382.);
        float knit=smoothstep(-2.,3.,xy.y-140.-.39*(xy.x-68.));
        float relief=dot(pixel.rgb,vec3(.30,.59,.11))/.55;
        pixel.rgb=mix(pixel.rgb,sleeve*clamp(relief,.38,1.52),knit);
    }
    color=vec4(shade*pixel.rgb,pixel.a);
}
"""


class Arm:
    def __init__(self, ctx, vertices, indices, kind, shot):
        self.ctx = ctx
        self.trace = shot.trace
        self.distance = dist(*self.trace) if self.trace else 0.
        self.prog = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.mesh = ctx.vertex_array(self.prog, [(vertices, "2f", "uv")], indices)
        image = texture("point" if kind == "neckline" else kind)
        self.skin = ctx.texture(image.size, 4, image.tobytes())
        self.skin.repeat_x = self.skin.repeat_y = False
        self.skin.build_mipmaps()
        self.prog["skin"] = 4
        self.prog["skinSize"] = image.size
        self.prog["depth_map"] = 1
        self.prog["headMap"] = 8
        self.prog["gesture"] = shot.gesture
        self.prog["lips"] = shot.landmarks(shot.mouth)
        self.prog["collar"] = kind == "collar"
        self.prog["point"] = kind in ("point", "neckline")
        x, y, width, _ = shot.landmarks(shot.mouth)
        if kind == "collar":
            self.prog["anchor"] = x-.83*width, y+1.94*width
            w, h = shot.image.size
            swatch = shot.image.crop((int(w*.24),int(h*.53),int(w*.41),int(h*.66)))
            self.prog["sleeve"] = tuple(np.median(np.asarray(swatch), axis=(0, 1))/255.)
        elif kind == "neckline":
            self.prog["anchor"] = x-.87*width, y+1.95*width
        elif kind == "point":
            self.prog["anchor"] = shot.contact
        else:
            self.prog["anchor"] = shot.contact if shot.gesture==13 else (x-1.92*width,y-1.13*width)

    def track(self, u, duration):
        if self.trace:
            start, stop = self.trace
            u *= min(1., 250*duration/max(1., self.distance))
            self.prog["anchor"] = tuple(a + (b-a)*u for a, b in zip(start, stop))

    def draw(self):
        import moderngl as gl
        self.skin.use(4)
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        for shadow in (True, False):
            self.prog["shadow"] = shadow
            self.mesh.render()
        self.ctx.enable_only(gl.DEPTH_TEST)
