"""Pose landmarks on Linh's virtual set. Coordinates refer to the original plates."""

from dataclasses import dataclass, replace
from math import sin, pi

import numpy as np
from PIL import Image

from prosody import head_track
from gesture_timing import enabled


@dataclass(frozen=True)
class Shot:
    image: Image.Image
    mouth: tuple = (0, 0, 0, 0)
    eyes: tuple = (0, 0, 0, 0)
    gesture: int = 0
    interaction: str = ""
    contact: tuple = (0., 0.)
    portrait: str = ""
    overlay: Image.Image | None = None
    trace: tuple = ()
    surface: str = ""
    source_id: int = 0
    detail_view: tuple = ()
    pickup: str = ""
    grasp: dict | None = None
    direction: dict | None = None

    @property
    def coordinated_wear(self):
        return bool(self.direction and self.gesture == 1 and self.mouth[2] and
                    (not self.portrait or (self.portrait=="body" and self.direction.get("wardrobe"))))

    def crop(self, box, interaction="", contact=(0., 0.)):
        def shift(p):
            return p[0]-box[0], p[1]-box[1], p[2], p[3]
        shot = replace(self, image=self.image.crop(box), source_id=self.source_id or id(self.image), mouth=shift(self.mouth),
                       eyes=shift(self.eyes), interaction=interaction)
        return replace(shot, contact=shot.landmarks(shift((*contact, 0., 0.)))[:2])

    def landmarks(self, point):
        # Same centre crop as ImageOps.fit, expressed in 720 x 1280 screen coordinates.
        w, h = self.image.size
        s = max(720/w, 1280/h)
        x, y, width, angle = point
        return (x-w/2)*s+360, (y-h/2)*s+640, width*s, angle


def wearer(frame, group, name):
    if group in {"bottom", "outfit"}:
        return Shot(frame, (474, 248, 44, -.02), (472, 194, 59, -.03), 1, portrait="body")
    if group == "accessory" and "kính" in name.lower():
        return Shot(frame, (497, 561, 104, -.055), gesture=1)
    if group in {"top", "headphones"} or (group == "accessory" and "mũ" in name.lower()):
        return Shot(frame, (497, 561, 104, -.055), (488, 426, 136, -.05), 6 if group=="headphones" else 1)
    return Shot(frame, (342, 574, 112, -.062), (329, 455, 132, -.047), 2, portrait="palm")


def example(frames, sample):
    # Each source cell is trimmed by two pixels on all sides before the portrait crop.
    a, b, c, d = frames
    if sample == "cardigan":
        return [Shot(a, (234,223,44,-.02), (230,173,58,-.02), 3, surface="cardigan0"), Shot(b, gesture=4),
                Shot(c, (269,207,43,-.16), (258,159,50,-.22), 1, portrait="cardigan2"),
                Shot(d, (267,400,83,-.18), (241,311,108,-.18), 5, portrait="cardigan3")]
    return [Shot(a, (278,344,68,-.18), (260,270,80,-.18), 5, surface="headphones0"),
            Shot(b, (286,335,70,-.04), (277,258,100,-.04), 7, portrait="headphones1"),
            Shot(c, gesture=8), Shot(d, (227,208,51,.20), gesture=6, surface="headphones3")]


@dataclass(frozen=True)
class Expression:
    nod: float = 0.
    blink: float = 0.
    brow: float = 0.
    smile: float = 0.
    breath: float = 0.
    attention: float = 0.
    incline: float = 0.
    intake: float = 0.
    refocus: float = 0.
    pitch: float = 0.
    yaw: float = 0.
    roll: float = 0.
    carry: float = 0.


def spoken_phrases(speech, rms):
    """Resegmentation for motion only. Keep SRT/PCM/visemes untouched."""
    # Word alignment can span wrapped subtitles or multiple sentences in
    # one caption. Ignore padded silence using the recorded-voice gate.
    active = rms > max(.002, float(np.percentile(rms, 94))*.055)
    parts = []
    for a, b, word in speech.words or speech.captions:
        word = word.strip().rstrip('"”’»')
        if not word:
            continue
        if parts and (parts[-1].endswith((".", "?", "!", "…")) or a-stop >= .22):
            yield from _voiced_span(active, start, stop, parts)
            parts = []
        if not parts:
            start = a
        stop = b
        parts.append(word)
    if parts:
        yield from _voiced_span(active, start, stop, parts)


def _voiced_span(active, start, stop, parts):
    left = max(0, round(start*100))
    ticks = np.flatnonzero(active[left:round(stop*100)])
    if len(ticks) >= 3:
        yield (left+int(ticks[0]))/100, (left+int(ticks[-1])+1)/100, " ".join(parts)


def performance(speech, fps, tone="friendly", *, expressive=False, blink_schedule=None):
    """Sample the voice before mixing in music. Times are in seconds."""
    time = np.arange(int(np.ceil(speech.duration*fps))) / fps
    nod = np.zeros_like(time)
    blink = np.zeros_like(time)
    brow = np.zeros_like(time)
    smile = np.zeros_like(time)
    breath = np.zeros_like(time)
    attention = np.zeros_like(time)
    incline = np.zeros_like(time)
    intake = np.zeros_like(time)
    refocus = np.zeros_like(time)
    # Combine voice power and articulation. A wide but quiet vowel is not
    # necessarily a stressed syllable. Each track has one sample per 10 ms.
    edges = np.arange(len(speech.lips)+1)*speech.rate//100
    power = np.cumsum(np.r_[0., speech.samples.astype("f8")**2])
    edges = edges.clip(max=len(speech.samples))
    energy = np.sqrt(np.diff(power[edges]))
    phrases, onsets = speech.captions, speech.cuts
    if expressive:
        rms = energy / np.sqrt(np.maximum(1, np.diff(edges)))
        phrases = list(spoken_phrases(speech, rms))
        onsets = [a for a, _, _ in phrases]
    energy /= max(.001, np.percentile(energy, 95))
    stress = np.convolve(energy**.55 * speech.lips[:, 0], np.ones(15)/15, "full")[7:7+len(energy)]
    amount = {"elegant": .74, "lively": 1.17, "friendly": 1.}[tone]
    last = -2.
    for phrase, (start, end, text) in enumerate(phrases):
        left, right = round(100*start), round(100*end)
        if right <= left:
            continue
        peak = left + int(stress[left:right].argmax())
        # Shift focus a fraction before an accented word. Let a question hang
        # briefly before the gaze returns, independent of the current shot.
        questioning = text.endswith("?")
        surprised = text.lstrip().casefold().startswith(("ồ", "ơ ", "à ", "ôi", "wow"))
        sign = 1 if phrase%2 == 0 else -1
        if surprised or questioning:
            pivot = start+.07 if surprised else end-.42
            if expressive:
                # Short questions still start with the eyes, never a head
                # tilt deep into the preceding pause.
                pivot = max(pivot, start+.055)
            u = time-pivot
            attention += (.97 if surprised else .64)*np.exp(-(u/np.where(u<0,.16,.43))**2)
            width = np.where(u < .16, .19, .32) if expressive else .48
            incline += sign*.84*np.exp(-((u-.16)/width)**2)
            refocus += sign*(np.tanh((u+.115)/.038)-np.tanh((u-.17)/.078))*.5
        else:
            u = time-peak/100
            attention += .24*np.exp(-((u+.11)/.20)**2)
            width = np.where(u < .16, .20, .39) if expressive else .47
            incline += sign*.39*np.exp(-((u-.16)/width)**2)
            refocus += sign*.22*(np.tanh((u+.12)/.04)-np.tanh((u-.06)/.07))
        if text.endswith(("?", "!", ".")):
            # Lift the brows before a question; let a smile linger past the last sound.
            ending = time-(max(start+.08, end-.26) if expressive else end-.26)
            if text.endswith("?"):
                brow += .82*np.exp(-((ending+.11)/.28)**2)
                nod -= .48*np.exp(-(ending/.29)**2)
            smile += (.72 if text.endswith(("?", "!")) else .30)*np.exp(-((ending-.12)/.38)**2)
        if peak/100-last < 1.22/amount or stress[peak] < .12:
            continue
        last = peak/100
        dt = time-last
        strength = min(1., stress[peak]*1.65)*amount
        brow += .55*strength*np.exp(-((dt+.105)/.155)**2)
        nod += strength*(np.exp(-((dt-.07)/.175)**2) - .32*np.exp(-((dt+.16)/.16)**2)
                         - .16*np.exp(-((dt-.34)/.21)**2))

    # A quick inhale in a phrase break, followed by a longer, quieter exhale.
    last = -3.
    for index, onset in enumerate(onsets):
        dt = time-onset
        # A short sentence still permits the lips to relax independently
        # of the longer breathing cycle of the shoulders.
        if index and onset-onsets[index-1] >= .55:
            intake += np.exp(-((dt+.115)/.103)**2)
        if onset-last < 1.65:
            continue
        breath += np.exp(-(dt/np.where(dt < 0, .24, 1.22))**2)
        last = onset

    # Blink at meaningful pauses or a low-energy part of the speech.
    # Derive intervals from this recording instead of cycling four fixed gaps.
    blink_rng = np.random.default_rng(int(1000 * np.sum(stress[::7])) % 2**32)
    target = blink_rng.uniform(1.33, 1.84)
    pauses = [start-.16 for start in speech.cuts[1:] if start < speech.duration-.1]
    if expressive and blink_schedule is not None:
        # A cut between a worn-product shot and the shared presenter must
        # not restart a blink or interrupt one half way through.
        for center, closing, opening in blink_schedule:
            active = (center-.18 < time) & (time < center+.32)
            dt = time[active]-center
            value = np.exp(-(dt/np.where(dt < 0, closing, opening))**2)
            blink[active] = np.maximum(blink[active], value)
        target = speech.duration
    while target < speech.duration-.22:
        nearby = [p for p in pauses if abs(p-target) < .40]
        window = np.arange(max(0, int(100*target)-24), min(len(energy),int(100*target)+24))
        quiet = (window[np.argmin(energy[window]+.55*abs(window/100-target)
                                    + np.interp(window/100,time,attention))]/100
                 if window.size else target)
        center = min(nearby, key=lambda p: abs(p-target)) if nearby else quiet
        dt = time-center
        duration = 1.18 if nearby else .93
        blink += np.exp(-(dt / (duration*np.where(dt < 0, .054, .094)))**2)
        target = center + blink_rng.uniform(2.45, 4.24)/amount**.32
    return map(Expression, nod.clip(-.65, 1.15), blink.clip(0, 1), brow.clip(0, 1),
               smile.clip(0, 1), breath.clip(0, 1), attention.clip(0,1),
               incline.clip(-1,1), intake.clip(0,1), refocus.clip(-1,1),
               *head_track(speech, time, energy, stress, amount))


def ease(x):
    # Minimum jerk trajectory, zero speed and acceleration at either end.
    x = min(1., max(0., x))
    return x*x*x*(10.+x*(6.*x-15.))


@dataclass(frozen=True)
class Action:
    contact: float
    release: float
    lift: float
    lower: float

    def trace_progress(self, time):
        duration = max(self.release-self.contact, .001)
        u = (time-self.contact)/duration
        if enabled() and 0. < u < 1.:
            from flight import progress
            return progress(u, duration)
        return ease(u)

    def hold(self, time, lead=0., rise=None, fall=None):
        # Only unconstrained hand travel uses the measured wrist clock.
        # Eyes, neck and posture retain their independent anticipation.
        if rise is None and fall is None and enabled():
            from flight import progress
            t = time+lead
            if t <= self.contact-self.lift or t >= self.release+self.lower:
                return 0.
            if t < self.contact:
                return progress(1.+(t-self.contact)/self.lift, self.lift)
            if t > self.release:
                return 1.-progress((t-self.release)/self.lower, self.lower)
            return 1.
        return (ease(1.+(time+lead-self.contact)/(rise or self.lift)) *
                ease(1.-(time+lead-self.release)/(fall or self.lower)))


def action_for(shot, start, end, captions, tone):
    """Pick a word to land on, leaving room to approach and withdraw."""
    length = end-start
    tempo = {"friendly": 1., "elegant": 1.16, "lively": .85}[tone]
    speed = min(tempo, length/2.05)
    lift = (.49 if shot.interaction else .64)*speed
    lower = .62*speed
    cues = {"ear": ("đeo", "chỉnh", "tai"), "collar": ("cổ", "chạm", "vải"),
            "neckline": ("cổ", "áo"), "point": ("đây", "xem", "nhìn", "mép", "viền", "phần", "tiết", "quai", "thân", "nắp", "đệm", "nút")}
    words = cues.get(shot.interaction, ("nhìn", "thử", "xoay", "đệm", "thích"))
    preferred = start + min(1.35, length*.39)
    landmarks = []
    for a, b, text in captions:
        if b <= start or a >= end:
            continue
        tokens = text.casefold().split()
        for i, token in enumerate(tokens):
            if token.strip(",.!?…") in words:
                landmarks.append(a+(i+.5)*(b-a)/len(tokens))
    target = min(landmarks, key=lambda t: abs(t-preferred), default=preferred)
    contact = max(start+lift+.18*speed, min(target, end-lower-.64*speed))
    release = min(end-lower-.08*speed, contact+min(1.46*tempo, length*.33))
    return Action(contact, release, lift, lower)


def scheduled_action(shot, start, end, speech, tone):
    """Use the same contact, release and reach clocks for pose and rendering."""
    entries = speech.words or speech.captions
    action = action_for(shot, start, end, entries, tone)
    duration = end-start
    if shot.gesture == 13 and shot.interaction == "ear":
        event = next((a for a,b,w in speech.words if start <= a < end and
                      w.casefold().strip(".,!?") in ("đệm","ôm","đeo","chạm","chỉnh")), action.contact)
        speed = min(1., duration/2.72)
        hit = max(start+.86*speed, min(event, end-1.57*speed))
        action = Action(hit, min(end-.80*speed,hit+1.15), .71*speed, .72*speed)
    kinds = {"ear": ("wear","touch"), "point": ("point",),
             "collar": ("touch","wear"), "neckline": ("touch","wear")}.get(shot.interaction)
    # Allow the same safe arrival and departure on worn shots opened
    # directly from the upload form without the optional Motion 3 preset.
    worn=bool(getattr(shot,"direction",None) and shot.direction.get("wardrobe"))
    if (not enabled() and not worn) or not kinds:
        return action
    from action_plan import cue, forbidden
    if forbidden(entries, kinds, start, end):
        return Action(start-4., start-3., .5, .5)
    target = cue(entries, kinds, start, end)
    if target is None:
        target = action.contact
    if duration < 1.45:
        return action
    # Match the rate of the spoken phrase within bounded travel times.
    spans = [(b-a)/len(w.split()) for a,b,w in entries
             if w.strip() and b>a and a <= target+.65 and b >= target-.65]
    tempo = min(1.14, max(.88, .76+float(np.median(spans)))) if spans else 1.
    lift = min(.86, max(.65, action.lift*tempo), duration*.26)
    lower = min(.88, max(.70, action.lower*tempo), duration*.28)
    if worn and shot.interaction=="neckline":
        # Reserve a short still interval after the camera settles and before
        # the next move. The visible arc is shorter than the full arm travel.
        lift = min(.84,max(.70,.76*tempo),duration*.305)
        lower = min(.91,max(.74,.81*tempo),duration*.32)
    earliest = start+max(.55, lift+.10)
    latest = end-lower-.08-min(.45,duration*.18)
    contact = max(earliest, min(target, latest))
    release = min(end-lower-.08, contact+min(1.15*tempo,duration*.32))
    return Action(contact, release, lift, lower)


def drive(program, seconds, phase, index, pose, expression, arm, gesture, action):
    jaw, roundness = pose[:2]
    spread, seal, teeth, tuck = pose[2:] if len(pose)==6 else (0.,0.,.26,0.)
    # Inhalation lifts the chest only. A silent syllable keeps a closed mouth.
    program["attention"] = expression.attention
    program["lipDetail"] = (spread,seal,teeth,tuck)
    program["warmth"] = expression.smile
    t = seconds
    direction = 1 if index % 2 == 0 else -1
    toward = direction
    if gesture == 9:
        toward = -.16
    elif gesture in (2, 10):
        toward = 1
    elif arm or gesture == 5:
        toward = -1

    # Separate fixations, neck rotation, weight transfer and fingertip contact.
    # Real-time offsets prevent long sentences from slowing a reach to a crawl.
    reach = action.hold(t)
    glance = action.hold(t, .39, .115, .14)
    look = action.hold(t, .14, .37, .43)
    lean = action.hold(t, .02, .51, .67)
    settle = np.exp(-((t-action.contact-.105)/.119)**2)
    focus = 1. if arm or gesture in (2, 4, 5, 7, 8, 9, 10) else .50
    if index > 0 and not arm and gesture in (2, 9, 10):
        # The sign-off returns to the viewer, without repeating the first full reach.
        focus *= .48
        reach *= .45
    downward = .36 if gesture == 6 else 1.
    program["blink"] = expression.blink
    # Short fixations settle before the jaw and neck, with a softer return to camera.
    fixation = .44*(ease((phase-.06)/.07)-ease((phase-.29)/.10))
    # A brief eye shift leads the head. Product fixation has priority.
    shift = (2.15*expression.refocus-10.*expression.yaw)*(1.-glance)
    program["gaze"] = (toward*focus*(4.9*glance-1.75*look)+direction*fixation+shift,
                       downward*focus*(3.9*glance-.85*look)-.63*expression.brow-.64*expression.attention)
    # A product insert is already moving as it comes on screen. Keep
    # velocity through the cut so the first and last frames do not linger.
    blend = .25 if gesture == 0 else .75
    travel = blend*ease(phase)+(1.-blend)*phase
    pan = direction*(1.-2.*travel)
    # Smooth saturation keeps the silhouette within the available portrait.
    pitch = expression.pitch-.092*expression.nod-.105*focus*downward*look+.010*settle
    yaw = expression.yaw*(1.-.48*focus*look)+toward*.143*focus*look+.036*expression.incline
    roll = expression.roll+.036*expression.incline+toward*(.033*look-.016*expression.nod)
    turn = (.227*np.tanh(pitch/.227), .238*np.tanh(yaw/.238), .218*np.tanh(roll/.218))
    if arm:
        arm.track(action.trace_progress(t), action.release-action.contact)
        arm.prog["follow"] = action.hold(t, -.055)
        arm.prog["pressure"] = settle
    rigs = (program, arm.prog) if arm else (program,)
    for rig in rigs:
        rig["mouthPose"] = (min(1., jaw), roundness)
        rig["time"] = t
        rig["beat"] = reach
        rig["turn"] = turn
        rig["carry"] = expression.carry
        rig["posture"] = (toward*lean*focus, min(1.1,expression.breath+.16*expression.intake), expression.nod)
        rig["affect"] = (min(1.15,expression.brow+.45*expression.attention), expression.smile)
        zoom = {0: .94, 2: .40, 9: .49, 10: .27}.get(gesture, 1.)
        # Keep the product plane parallel to the sensor, including logos.
        if gesture==0:
            rig["camera"] = (0.,0.,(.19-.080*pan) if arm else (.128-.095*pan))
        else:
            rig["camera"] = (.059*pan*zoom, .021*sin(pi*travel)*zoom, (.112-.049*pan)*zoom)


RIG = """
#version 330
in vec2 uv;
uniform sampler2D depth_map, headMap;
uniform vec3 ear;
uniform float carry;
uniform vec3 chest, cervical, framing;
uniform bool coordinatedWear;
uniform bool registeredHead;
uniform vec3 fabric;
uniform vec4 lag;
uniform vec3 camera, turn, posture;
uniform vec4 supportMove;
uniform vec2 affect;
uniform vec4 lips;
uniform float time, beat;
uniform vec2 mouthPose;
uniform int gesture;
out vec2 coords;
const vec2 aspect = vec2(0.5625, -1.);
const vec2 size = vec2(720., 1280.);
mat2 spin(float a) {
    float c=cos(a), s=sin(a);
    return mat2(c,s,-s,c);
}
vec3 rest(vec2 tex) {
    float z = gesture==0 ? 2.1 : 2.5 - .62*textureLod(depth_map, tex, 0.).r;
    return vec3((tex*2.-1.)*aspect*z,z);
}
vec3 joint(vec3 point, vec3 pivot, vec3 angle, float influence) {
    vec3 p = point-pivot;
    p.yz = spin(angle.x)*p.yz;
    p.xz = spin(angle.y)*p.xz;
    p.xy = spin(angle.z)*p.xy;
    return mix(point,p+pivot,clamp(influence,0.,1.));
}
vec4 projectPoint(vec2 uv) {
    vec3 p = rest(uv), original=p;
    float person = 1.-smoothstep(2.27,2.46,p.z);
    if(gesture==15){
        // Keep finger contact and the earpad rigid in the same shot space.
        vec3 mid=rest(vec2(.59,.54));
        p=joint(p,mid,vec3(.16*turn.x,.21*turn.y,.32*turn.z+.22*cervical.z),1.);
        p.xy+=vec2(.56*chest.z,.18*chest.x);
    } else if (gesture>0) {
        bool linked=coordinatedWear || (gesture>=12 && gesture<=15);
        float wave=sin(2.26*time);
        if (gesture==12) {
            // Both table contacts stay pinned. The moving forearm is a
            // separate surface joined to the elbow, in front of the curtain.
            person*=1.-smoothstep(.50,.65,uv.y);
            person*=1.-smoothstep(.44,.56,uv.y)*smoothstep(.48,.61,uv.x);
            person*=1.-smoothstep(.42,.60,uv.y)*(1.-smoothstep(.16,.24,uv.x));
        }
        if (gesture==11) person*=1.-smoothstep(.65,.725,uv.y);
        if (gesture==9) person*=1.-smoothstep(.61,.72,uv.y);
        if (gesture==10) person*=1.-smoothstep(.62,.86,uv.y);
        float lean=posture.x, breath=posture.y, accent=posture.z;
        vec3 root=rest(vec2(.50,.86));
        float torso=person*(1.-smoothstep(.65,1.05,uv.y));
        float sway = .0025*sin(1.23*time)+.026*carry;
        // Carry the shoulders from the pelvis. One clavicle rises before
        // the wrist reaches the prop. The head uses its own pivot below.
        float shoulder=smoothstep(.03,.30,abs(uv.x-.5))*(1.-smoothstep(.20,.43,abs(uv.y-.52)));
        float side=uv.x<.5 ? -1.:1.;
        p.y+=shoulder*person*(.012*breath+.024*max(0.,lean*side));
        p=joint(p,root,vec3(.012*breath-.024*abs(lean)-.008*accent,
                            .065*lean+.014*sin(1.18*time)+.052*carry,sway-.020*lean),torso);
        p.y+=.009*breath*torso;
        if (coordinatedWear && any(notEqual(fabric,vec3(0.)))) {
            // Rotate the trunk and head together. Lift the outer sleeve and
            // attached arm from the clavicle. Keep the print off the strain field.
            p=joint(p,rest(vec2(.51,.62)),vec3(0.,fabric.z,0.),torso);
            float dx=uv.x-.52;
            float rise=mix(fabric.x,fabric.y,smoothstep(-.07,.07,dx));
            float arm=person*smoothstep(.37,.47,uv.y)*smoothstep(.145,.32,abs(dx));
            arm*=1.-smoothstep(.70,1.,uv.y);
            p=joint(p,rest(vec2(.52+side*.16,.46)),vec3(0.,0.,side*rise),arm);
            // Move the existing side folds towards the elevated armpit.
            float folds=person*smoothstep(.16,.23,abs(dx))*(1.-smoothstep(.25,.31,abs(dx)));
            folds*=smoothstep(.51,.66,uv.y)*(1.-smoothstep(.73,.86,uv.y));
            p.y+=folds*.22*rise;
            p.z-=folds*.07*abs(rise);
        }
        if (gesture==12) {
            float upper=person*(1.-smoothstep(.39,.535,uv.y));
            float sleeve=upper*smoothstep(.44,.625,uv.x);
            p=joint(p,rest(vec2(.50,.45)),vec3(.016*beat,-.043*beat,.026*beat),sleeve);
            p.y+=sleeve*.019*beat;
            p.z-=upper*.009*breath;
        } else if (gesture==11) {
            // Raise the right shoulder ahead of the reaching hand.
            float sleeve=(1.-smoothstep(.095,.31,uv.x))*smoothstep(.31,.48,uv.y)*person;
            p=joint(p,rest(vec2(.17,.42)),vec3(-.085*beat,-.042*beat,.071*beat),sleeve);
            p.y-=.033*beat*sleeve;
        } else if (gesture==2 || gesture==14) {
            // Work in the original studio coordinates, even for a tight crop.
            // The planar load and supporting hand have a common pivot and
            // depth so the estimated torso cannot bend a logo or box edge.
            vec2 plate=(uv*size-lips.xy)*112./lips.z+vec2(342.,574.);
            float load=smoothstep(522.,584.,plate.x)*smoothstep(414.,530.,plate.y)*
                       (1.-smoothstep(1038.,1244.,plate.y));
            vec3 palm=vec3((uv*2.-1.)*aspect*2.1,2.1);
            vec2 center=(lips.xy+vec2(292.,411.)*lips.z/112.)/size;
            vec3 wrist=vec3((center*2.-1.)*aspect*2.1,2.1);
            palm=joint(palm,wrist,vec3(.024*beat,.012*lean,.029*beat+.003*wave),1.);
            palm.xy+=vec2(-.012*beat,.041*beat+.009*breath);
            if(gesture==14 && any(notEqual(supportMove,vec4(0.)))) {
                // IK in the calibrated plane of the palm plate. Blend bone
                // displacements along the forearm, carry the prop rigidly.
                vec2 shoulder=vec2(535.,857.), elbow=vec2(565.,1264.);
                vec2 wristPx=vec2(657.,1000.);
                vec2 top=shoulder+spin(supportMove.z)*(plate-shoulder)-plate;
                vec2 low=wristPx+supportMove.xy+spin(supportMove.w)*(plate-wristPx)-plate;
                float sleeve=smoothstep(470.,556.,plate.x)*smoothstep(874.,1050.,plate.y)
                    *(1.-smoothstep(1303.,1400.,plate.y))*person;
                float radius=1.-smoothstep(54.,113.,abs(plate.x-657.+.35*(plate.y-1000.)));
                float forearm=smoothstep(905.,983.,plate.y)*(1.-smoothstep(1258.,1340.,plate.y))*radius;
                vec2 offset=mix(top,low,forearm);
                float held=smoothstep(542.,591.,plate.x)*smoothstep(402.,548.,plate.y)
                    *(1.-smoothstep(1020.,1100.,plate.y));
                offset=mix(offset,supportMove.xy,held);
                vec3 aligned=vec3((uv*2.-1.)*aspect*2.1,2.1);
                aligned.xy+=offset*vec2(1.,-1.)*(lips.z/112.)*(2.1/640.);
                p=mix(p,aligned,max(held,max(sleeve,forearm)));
            } else {
                p=mix(p,palm,load);
            }
        } else if (gesture==9 || gesture==10) {
            // Open-palm presentation from the elbow, followed by the wrist.
            vec2 elbow=gesture==9 ? vec2(.58,.53) : vec2(.35,.37);
            vec2 wrist=gesture==9 ? vec2(.76,.50) : vec2(.51,.32);
            float zone=1.-smoothstep(.066,.15,abs(uv.y-wrist.y));
            float arm=person*zone*smoothstep(elbow.x-.10,elbow.x+.10,uv.x);
            float fingers=smoothstep(wrist.x-.07,wrist.x+.06,uv.x);
            p=joint(p,rest(elbow),vec3(.035*beat,.016*lean,.123*beat-.009*wave),arm);
            p=joint(p,rest(wrist),vec3(.039*beat,0.,-.080*beat+.015*wave),arm*fingers);
        } else if (gesture==3) {
            float arm=smoothstep(.12,.34,abs(uv.x-.5))*smoothstep(.44,.73,uv.y);
            p=joint(p,rest(vec2(.5+side*.38,.58)),vec3(.12*beat,0.,side*.088*beat),arm*person);
        } else if (gesture==4) {
            float grasp=smoothstep(.34,.75,uv.x)*(1.-smoothstep(.17,.38,abs(uv.y-.56)));
            p=joint(p,rest(vec2(.95,.52)),vec3(.115*beat,.10*beat,-.075*beat),grasp);
            // The cuff yields under the fingers and follows the pull.
            vec2 pinch=(uv-vec2(.67,.53))/vec2(.26,.16);
            p.xy+=vec2(.022,.019)*exp(-dot(pinch,pinch))*beat;
        } else if (gesture==5 || gesture==8) {
            vec2 hand=gesture==8 ? vec2(.69,.63):vec2(.20,.58);
            float touch=1.-smoothstep(.065,.29,length((uv-hand)*vec2(1.,.75)));
            p=joint(p,rest(hand+vec2(-.10,.26)),vec3(.076*beat,.035*beat,.045*beat),touch*person);
            if (gesture==8) {
                // The profile is a listening cutaway. Tilt around the
                // earcup while keeping the fingertip on the control.
                vec3 earcup=rest(vec2(.79,.46));
                float head=1.-smoothstep(.58,.88,uv.y);
                p=joint(p,earcup,vec3(0.,0.,.28*turn.z-.25*turn.x),head*person);
                vec2 pad=(uv-vec2(.76,.50))/vec2(.16,.12);
                p.x-=.018*beat*exp(-dot(pad,pad));
            }
        } else if (gesture==7) {
            float hands=smoothstep(.48,.69,uv.y);
            p=joint(p,rest(vec2(.55,.9)),vec3(.19*beat,.087*beat,.027*lean),hands*person);
            p.y+=.064*beat*hands*person;
        }
        if (lips.z>0.) {
            // Coordinates are in mouth widths. The neutral depth is calibrated
            // per portrait, independently of the depth of clothes and props.
            vec2 face=(uv*size-lips.xy)/lips.z;
            vec2 offset=face-ear.xy;
            float depth=textureLod(headMap,((face+vec2(3.,4.))/6.*191.+.5)/192.,0.).r;
            // The face scan ends at y=-4. Continuing the forehead to the
            // bun shears it on yaw. Transport the crown in the ear plane.
            if(registeredHead && gesture!=11) {
                depth=mix(depth,ear.z,smoothstep(2.48,3.95,-face.y));
            }
            vec3 local=vec3(face.x,-face.y,depth);
            vec3 pivot=vec3(ear.x,-ear.y,ear.z);
            // Keep the bridge and the upper lip fixed during jaw opening.
            float mandible=smoothstep(.10,.62,face.y)*(1.-smoothstep(.76,1.28,face.y));
            mandible*=1.-smoothstep(.48,1.21,abs(face.x));
            vec3 articulated=joint(local,pivot,vec3(-.064*mouthPose.x,0.,0.),mandible);
            vec2 cheek=(vec2(abs(face.x),face.y)-vec2(.56,-.16))/vec2(.43,.39);
            float smile=affect.y*(1.-smoothstep(.12,1.,length(cheek)));
            articulated.xy+=vec2(sign(face.x)*.009,.020)*smile;
            vec2 brow=(vec2(abs(face.x),face.y)-vec2(.63,-1.59))/vec2(.57,.27);
            float arch=(1.-smoothstep(.16,1.,length(brow)))*affect.x;
            articulated.y+=arch*(.047+.013*sign(face.x));
            // Articulate first, then rotate the whole skull. Include the neck
            // below the ears so a tilt carries the crown and hair together.
            vec3 neck=pivot-vec3(0.,.91,0.);
            vec3 head=joint(articulated,neck,turn,1.);
            if(linked){
                float crown=smoothstep(2.6,4.1,-face.y);
                float strand=smoothstep(1.16,1.81,abs(face.x))*(1.-smoothstep(.14,1.48,face.y));
                float ornament=(1.-smoothstep(.11,.31,abs(abs(face.x)-1.37)))
                             *smoothstep(-.61,-.30,face.y)*(1.-smoothstep(-.22,.25,face.y));
                // Carry the skull with the neck. Add only the residual of the
                // spring at the crown, loose hair tips and earlobes.
                vec3 knot=joint(vec3(0.,2.82,pivot.z),neck,turn,1.);
                head=joint(head,knot,vec3(lag.y*.70,0.,lag.x*.88),crown);
                if(!registeredHead && gesture!=13) head.x+=clamp(1.42*lag.z,-.092,.092)*strand*smoothstep(-2.65,-.50,face.y);
                if(gesture!=13) head.x+=ornament*clamp(1.5*lag.w-.22*turn.z,-.065,.065);
            }
            vec2 delta=head.xy-local.xy;
            float z0=rest(lips.xy/size).z;
            vec3 skull=vec3((uv*2.-1.)*aspect*z0,z0);
            skull.xy+=(delta+vec2(carry,-.025*abs(carry)))*lips.z*z0/640.;
            skull=joint(skull,root,vec3(.010*breath-.020*abs(lean)-.006*accent,
                         .050*lean, .48*sway-.017*lean-.025*carry),1.);
            skull.y+=.009*breath;
            // Blend only through the hair fringe and neck. Never use the
            // estimated foreground mask as a per-vertex facial rotation.
            float core=1.-smoothstep(1.44,2.38,abs(offset.x));
            core*=1.-smoothstep(.81,1.68,face.y);
            core*=smoothstep(-4.55,-3.17,face.y);
            float hair=(1.-smoothstep(1.96,3.27,abs(offset.x)))*
                       (1.-smoothstep(.66,1.93,face.y))*smoothstep(-4.86,-3.7,face.y);
            float weight=max(core,hair*person);
            if(linked){
                // The full updo extends past the old 4.55 mouth-width mask.
                // Its pivot is the skull, not the top of the video frame.
                float crown=1.-smoothstep(1.48,2.52,abs(face.x+.15));
                crown*=smoothstep(-6.65,-5.35,face.y)*(1.-smoothstep(-3.36,-1.89,face.y));
                float edgeHair=(1.-smoothstep(1.94,2.98,abs(face.x+.10)))*
                               smoothstep(-5.58,-3.89,face.y)*(1.-smoothstep(.31,1.61,face.y));
                float rigid=(1.-smoothstep(1.65,2.65,abs(face.x)))*
                            (1.-smoothstep(.58,1.65,face.y))*smoothstep(-5.8,-4.63,face.y);
                weight=max(max(weight,crown),max(rigid,edgeHair*person));
                if(gesture==13){
                    // Keep the visible cups on the same rigid segment.
                    float cans=(1.-smoothstep(1.98,2.75,abs(face.x+.14)))*
                         smoothstep(-5.,-4.,face.y)*(1.-smoothstep(.0,.86,face.y));
                    weight=max(weight,cans);
                }
            }
            if(registeredHead) {
                // The stationary room is sampled separately. Carry the
                // entire visible silhouette, including backlit flyaways.
                float cap=(1.-smoothstep(2.11,2.69,abs(face.x+.10)))*
                          (1.-smoothstep(-.48,.68,face.y));
                weight=max(weight,cap);
            }
            if (gesture==2 || gesture==14) weight*=1.-smoothstep(1.54,2.19,face.x);
            p=mix(p,skull,weight);
            if(linked){
                // Travel through the sternal notch and cervical spine. Keep
                // sleeve ends, table, product and arm contacts independent.
                float cm=lips.z*z0/640.;
                vec3 base=vec3((lips.xy/size*2.-1.)*aspect*z0,z0);
                float clavicle=(1.-smoothstep(1.62,3.66,face.y))*person;
                if(gesture==14) clavicle*=1.-smoothstep(1.41,2.16,face.x);
                float neckW=(1.-smoothstep(.44,1.64,face.y))*(1.-smoothstep(.86,1.56,abs(face.x)));
                vec3 thorax=vec3(chest.x,-chest.y,chest.z);
                vec3 nape=vec3(cervical.x,-cervical.y,cervical.z);
                p=joint(p,base+vec3(0.,-2.42*cm,0.),thorax*.51,max(weight,clavicle));
                p=joint(p,base+vec3(0.,-1.13*cm,0.),(nape-thorax)*.49,max(weight,neckW*person));
            }
            if (gesture==11) {
                // The hips stay fixed below the desk. The rib cage follows
                // the turn, then settles back, carrying the neck with it.
                float spine=max(weight,person*(1.-smoothstep(.35,.72,uv.y)));
                float recline=posture.x;
                vec3 seat=rest(vec2(.51,.7));
                p=joint(p,seat,vec3(.074*recline,-.022*recline,.011*recline),spine);
                p.z+=.087*spine*recline;
                p.y+=.012*recline*spine;
                p=mix(p,original,smoothstep(.66,.724,uv.y));
            }
        }
    }
    // Keep the mesh boundary outside the camera frustum, even during a gesture.
    vec2 edge=smoothstep(vec2(0.),vec2(.115,.077),min(uv,1.-uv));
    if(gesture>=12 && gesture<=15) {
        edge.y=smoothstep(.0,.023,min(uv.y,1.-uv.y));
        if (gesture==14 && uv.x>.8) edge.x=smoothstep(0.,.018,1.-uv.x);
    }
    if (gesture==2 && uv.x>.8) edge.x=smoothstep(0.,.018,1.-uv.x);
    if(registeredHead && uv.y<.12) {
        // A horizontal displacement needs no top padding. Reserve only a
        // thin vertical guard for disocclusion, above the first bun pixels.
        p.x=mix(original.x,p.x,edge.x);
        p.yz=mix(original.yz,p.yz,min(edge.x,smoothstep(0.,.010,uv.y)));
    } else {
        p=mix(original,p,min(edge.x,edge.y));
    }
    vec2 plane=p.xy-camera.xy+camera.xy*p.z/2.1;
    vec4 clip=vec4(plane/vec2(.5625,1.),p.z-2.,p.z-camera.z);
    if((gesture==13 || coordinatedWear) && framing.x>0.) clip.xy=clip.xy*framing.x+clip.w*framing.yz;
    return clip;
}
"""

VERT = RIG + """
uniform vec2 screenShift;
uniform bool locksPass;
uniform vec4 lockBox;
uniform vec4 bendLeft, bendRight;
uniform float chainBlend;
void main() {
    coords=uv;
    if(locksPass) {
        // Separate ribbons, attached just above each earring. Project each
        // root through the same skull as the face (including lens and cuts).
        vec2 local=lockBox.xy+lockBox.zw*uv;
        float side=sign(local.x);
        vec2 root=vec2(local.x,-.77);
        vec4 clip=projectPoint((lips.xy+root*lips.z)/size);
        vec2 delta=(local-root)*vec2(1.,-1.);
        if(chainBlend>.5 && delta.y<=0.) {
            // Integrate tangent angles from the ear. Every complete link
            // keeps its arc length. Only the last visible link is partial.
            vec4 angle=vec4(turn.z)+(side<0. ? bendLeft : bendRight);
            float depth=-delta.y;
            vec4 lengths=clamp(depth-vec4(0.,.57,1.14,1.71),0.,.57);
            lengths.w+=max(0.,depth-2.28);
            delta=vec2(dot(lengths,sin(angle)),-dot(lengths,cos(angle)));
        } else {
            float loose=smoothstep(.0,2.28,-delta.y);
            float angle=turn.z*(1.-.76*loose);
            delta=spin(angle)*delta;
            delta.x+=loose*lag.z*(1.+.10*side);
        }
        float zoom=((gesture==13 || coordinatedWear) && framing.x>0.) ? framing.x : 1.;
        clip.xy+=delta*2.*lips.z/size*zoom*(clip.w+camera.z);
        // On the left the long lock meets the collar, then continues as
        // a fine strand on the garment. Rejoin the moving shoulder there.
        if(chainBlend>.5 && side<0. && local.y>.96) {
            vec4 contact=projectPoint((lips.xy+local*lips.z)/size);
            clip=mix(clip,contact,smoothstep(.96,1.50,local.y));
        }
        gl_Position=clip;
    } else {
        gl_Position=projectPoint(uv);
    }
    gl_Position.xy+=screenShift*gl_Position.w;
}
"""

FRAG = """
#version 330
uniform sampler2D scene, displayLayer, depth_map;
uniform int gesture;
uniform bool hasItem, splitActor;
uniform sampler2D actorRoom, looseLocks;
uniform bool locksPass;
uniform vec3 framing;
uniform bool coordinatedWear;
uniform vec3 camera;
uniform sampler2DArray mouthAtlas, eyeAtlas;
uniform vec4 lips, eyes;
uniform vec2 mouthPose;
uniform float blink;
uniform vec2 gaze;
in vec2 coords;
out vec4 color;
vec2 local(vec4 feature, float pixels, float angle) {
    float a=angle-feature.w;
    return mat2(cos(a),sin(a),-sin(a),cos(a))*(coords*vec2(720.,1280.)-feature.xy)*pixels/feature.z;
}
// Work in a coordinate frame attached to the portrait's own lip seam.
// The upper lip exposes the teeth while the lower lip travels with the jaw.
// The teeth stay fixed to the upper jaw throughout the syllable.
uniform vec4 lipDetail;
uniform float warmth, cavity, attention;
uniform sampler2D seam;
vec3 speak(vec2 px) {
    float a=mouthPose.x, roundness=mouthPose.y;
    float wide=lipDetail.x, closed=lipDetail.y, teeth=lipDetail.z, tuck=lipDetail.w;
    float influence=1.-smoothstep(.62,1.,length((px-vec2(0.,3.))/vec2(52.,38.)));
    float accent=-.029+.058*wide+.028*warmth-.085*roundness-.009*closed;
    float x=px.x/(1.+accent*influence);
    float u=abs(x)/32.;
    float corner=smoothstep(.27,1.,u);
    float line=texture(seam,vec2(.5+x/128.,.5)).r;
    float lift=corner*(2.22*warmth+.54*wide-2.55*roundness-1.58-1.24*a-.42*attention);
    float y=px.y-line+lift;
    float openness=max(0.,a-.012);
    if(gesture>=12 && gesture<=15) openness*=.92-.085*smoothstep(.55,.96,a);
    float width=clamp(22.5+4.9*a+3.6*wide-11.5*roundness,12.,30.);
    float curve=pow(max(0.,1.-pow(abs(x)/width,2.48)),.80);
    float top=-((2.85+2.4*roundness)*openness+1.8*teeth+.6*tuck)*curve*(1.-closed);
    float bottom=((13.2+3.2*roundness)*openness-1.45*tuck)*curve;
    bottom=max(top,bottom);
    float aperture=bottom-top;
    float side=smoothstep(-.45,.45,y-(top+bottom)*.5);
    // The outside lip is broader than a small circular vowel. Spread
    // displacement gradually across the lower lip, preserving its contour.
    float travel=smoothstep(.0,7.,y-bottom);
    float outer=pow(max(0.,1.-pow(abs(x)/max(width,29.),2.4)),.94);
    float cushion=max(0.,outer-curve)*travel*openness*5.8;
    float delta=y-mix(top,bottom+cushion,side);
    // Keep the vermilion border defined on narrow sounds and roll in the
    // lower lip for f/v. Fade displacement before it reaches the nose.
    float squeeze=1.+.077*closed+.27*tuck*side-.074*roundness;
    float sourceY=line+delta*mix(squeeze,1.,smoothstep(1.,12.,abs(delta)));
    vec2 q=mix(px,vec2(x,sourceY),influence);
    float rot=lips.w+.053;
    vec2 st=(lips.xy+mat2(cos(rot),sin(rot),-sin(rot),cos(rot))*q*lips.z/65.)/vec2(720.,1280.);
    vec3 skin=texture(scene,st).rgb;
    float inside=smoothstep(-.65,.65,min(y-top,bottom-y))*smoothstep(.0,1.1,aperture);
    if (inside<.001) return skin;
    float h=clamp((y-top)/max(.001,aperture),0.,1.);
    float ratio=clamp(abs(x)/width,0.,1.);
    float light=1.-.58*ratio*ratio;
    float offset=cavity-.006*x*x;
    vec3 enamel=texture(mouthAtlas,vec3((64.+.78*x)/128.,(offset-6.+clamp(y-top,0.,2.8))/92.,4.)).rgb;
    vec3 oral=texture(mouthAtlas,vec3((64.+.67*x)/128.,(offset+1.3*(h-.5))/92.,4.)).rgb;
    // Occlusion from both lips and the cheek sides.
    vec3 dark=mix(vec3(.245,.063,.076),min(oral,vec3(.45,.2,.18)),.52);
    dark+=vec3(.15,.043,.048)*smoothstep(.44,.91,h)*(1.-roundness);
    float edge=clamp(6.1*teeth+2.35*max(0.,a-.13)-1.85*roundness,0.,aperture*.79);
    float reveal=(1.-smoothstep(edge-.68,edge+.68,y-top))*(1.-smoothstep(.63,.98,ratio));
    reveal*=smoothstep(.86,3.7,aperture)*(.68+.20*wide+.14*teeth);
    vec3 color=mix(dark,enamel,clamp(reveal,0.,1.))*light;
    return mix(skin,color,inside);
}
void main() {
    if (locksPass) {
        color=texture(looseLocks,coords);
        return;
    }
    vec2 sampleUV=coords;
    if (eyes.z>0.) {
        vec2 px=local(eyes,90.,-.055);
        // The upper lid follows a downward gaze. Keep both eye corners
        // and the lower lid fixed while the iris moves inside the opening.
        vec2 iris=vec2(abs(px.x)-45.,px.y+.055*px.x);
        float weight=1.-smoothstep(.43,1.,length(iris/vec2(19.,9.)));
        float lid=1.-smoothstep(.30,1.,length((iris+vec2(0.,7.))/vec2(24.,11.)));
        vec2 shift=vec2(gaze.x*weight,gaze.y*max(.82*lid,weight));
        // Express attention with the upper eyelid and soften it on a smile.
        shift.y-=iris.y*(.285*attention-.115*warmth)*lid;
        sampleUV-=shift*(1.-blink)*eyes.z/(90.*vec2(720.,1280.));
    }
    vec3 rgb=texture(scene,sampleUV).rgb;
    if (lips.z>0.) {
        vec2 px=local(lips,65.,-.053);
        if (abs(px.x)<53. && px.y> -37. && px.y<44.) rgb=speak(px);
    }
    if (eyes.z>0. && blink>.005) {
        // Move the upper lid over the iris. A fade between two complete
        // eye images would leave the old pupil visible through the eyelid.
        vec2 px=local(eyes,90.,-.055);
        vec2 q=vec2(abs(px.x)-45.,px.y+.055*px.x);
        float eye=1.-smoothstep(.58,1.,length(q/vec2(40.,24.)));
        float phase=blink;
        if (gesture>=12 && gesture<=15) phase*=1.+.04*sign(px.x)*(1.-blink);
        float progress=smoothstep(.05,.82,phase);
        float span=1.-smoothstep(5.,24.,abs(q.x));
        float openY=-5.8*span-.07*q.x;
        float shutY=6.2*span-.07*q.x;
        float lid=mix(openY,shutY,progress);
        float cover=1.-smoothstep(lid+.4,lid+2.,q.y);
        cover=mix(cover,1.,smoothstep(.68,.96,progress));
        vec2 uv=(px+vec2(98.,43.+(shutY-lid)*smoothstep(-18.,openY,q.y)))/vec2(200.,88.);
        vec3 shut=texture(eyeAtlas,vec3(uv,1.)).rgb;
        rgb=mix(rgb,shut,cover*eye*smoothstep(.01,.25,blink));
    }
    if (splitActor) {
        // The foreground follows the articulated surface. The room is a
        // separate plane in lens coordinates, never a sample of moving UVs.
        vec2 view=gl_FragCoord.xy/vec2(textureSize(scene,0));
        view.y=1.-view.y;
        if ((gesture==13 || coordinatedWear) && framing.x>0.)
            view=.5+(view-.5-.5*vec2(framing.y,-framing.z))/framing.x;
        vec2 base=.5+(view-.5)*(1.-camera.z/2.1);
        float coverage=texture(actorRoom,coords).a;
        rgb=mix(texture(actorRoom,base).rgb, rgb, coverage);
    }
    if (hasItem) {
        // A rigid layer follows the dolly without inheriting body or facial motion.
        vec2 st=gl_FragCoord.xy/vec2(textureSize(displayLayer,0));
        st.y=1.-st.y;
        vec4 item=texture(displayLayer,.5+(st-.5)*(1.-camera.z/2.1));
        if (gesture==10 && coords.y<.43) {
            // Linh's forearm is in front of tall appliances, never cut off at the edge.
            item.a*=1.-smoothstep(.17,.43,texture(depth_map,coords).r);
        }
        rgb=mix(rgb,item.rgb,item.a);
    }
    color=vec4(rgb,1.);
}
"""
