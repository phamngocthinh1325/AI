"""Build one 30 Hz, voice-conditioned performance before rendering any angle."""
from dataclasses import dataclass
import math
import re

import numpy as np

from coupling import spring, selected as body_model
from direction import INTENSITIES
from motion import scheduled_action, spoken_phrases
import gesture_timing
from prosody import fundamental
from speech import envelope


@dataclass(frozen=True)
class Accent:
    time: float
    strength: float
    end: float
    aim: float
    word: str
    intent: str


def step(t, start, stop):
    x=np.clip((t-start)/max(stop-start,.001),0.,1.)
    return x*x*x*(10.+x*(6.*x-15.))


def hold(t,a,b,c,d):
    return step(t,a,b)*(1.-step(t,c,d))


def support_ik(reach,wrist,touch,roll):
    """Two-link IK in the source portrait's pixel plane, fixed elbow branch."""
    sx,sy=535.,857.
    ex,ey=565.,1264.
    wx,wy=657.,1000.
    upper=math.hypot(ex-sx,ey-sy)
    fore=math.hypot(wx-ex,wy-ey)
    # Small working volume: no disocclusion outside the source sleeve.
    dx=2.+6.*reach+2.*roll
    dy=3.-15.*reach-4.*wrist-2.*touch
    tx,ty=wx+dx-sx,wy+dy-sy
    distance=math.hypot(tx,ty)
    if not abs(upper-fore)<distance<upper+fore:
        raise ValueError("Điểm đỡ nằm ngoài tầm tay của nhân vật.")
    cosine=(distance*distance+upper*upper-fore*fore)/(2*distance*upper)
    theta=math.atan2(ty,tx)+math.acos(min(1.,max(-1.,cosine)))
    ax,ay=upper*math.cos(theta),upper*math.sin(theta)
    phi=math.atan2(ty-ay,tx-ax)
    return dx,dy,theta-math.atan2(ey-sy,ex-sx),phi-math.atan2(wy-ey,wx-ex)


def lip_track(speech,total):
    """Sample the existing six phonetic controls within each frame's exposure."""
    t=np.arange(total)/30.
    # Keep 15 ms of the original anticipation after temporal integration.
    controls=np.asarray([speech.pose(sec-.010) for sec in t])
    # Neighbouring phonetic predictions refine rounding/spread. Never average
    # across a /m,b,p/ closure or create activity in an unvoiced pause.
    raw=controls.copy()
    prev=np.vstack((raw[:1],raw[:-1]))
    nxt=np.vstack((raw[1:],raw[-1:]))
    active=(raw[:,0]>.012)&(raw[:,3]<.35)&(prev[:,3]<.35)&(nxt[:,3]<.35)
    controls[active,:3]=(.14*prev+.71*raw+.15*nxt)[active,:3]
    rms=envelope(speech.samples,speech.rate)
    nearby=np.convolve(np.pad((rms>.002).astype(float),5),np.ones(11),"valid")
    silent=nearby[np.minimum(len(rms)-1,np.rint(t*100).astype(int))]==0
    controls[silent]=0.
    # Preserve full closures even when a short consonant spans a frame edge.
    seals=np.asarray([speech.pose(sec)[3] for sec in t])
    contacts=(seals>=.98)&~silent
    controls[contacts,3]=1.
    controls[controls[:,3]>=.94,0]=0.
    controls[:,4]=np.minimum(controls[:,4],3.8*controls[:,0])
    return np.clip(controls,0.,1.)


def damp(values,hz,zeta,limit):
    # Bounded, deterministic response in each channel. The derivative guard
    # only engages on spikes (e.g. a single bad pitch estimate).
    out=spring(np.asarray(values,float),hz,zeta)
    increments=np.diff(out,axis=0)
    if np.any(abs(increments)>limit):
        for i in range(1,len(out)):
            out[i]=out[i-1]+np.clip(out[i]-out[i-1],-limit,limit)
    return out


def pause_blinks(blinks, rms, returns=()):
    """Keep the original cadence, but fit both eyelid phases in actual pauses."""
    edges = np.flatnonzero(np.diff(np.r_[False, rms < .075, False]))
    gaps = edges.reshape(-1, 2)/100.
    previous = -2.
    for at, closing, opening in blinks:
        # A consonant or a single low-energy tick is not a rest. Prefer
        # the existing time if the full closure already fits in silence.
        left, right = gaps[:, 0]+closing, gaps[:, 1]-opening
        candidates = np.clip(at, left, right)
        # Leave time to open the eyes before the last frame. Avoid
        # crowding two blinks when they both move toward the same gap.
        choices = candidates[(left <= right) & (abs(candidates-at) <= .46)
                             & (candidates <= len(rms)/100-.20)
                             & (candidates >= previous+1.9)]
        # Do not return from an insert with the presenter mid-blink.
        # Prefer the original cadence over a pause that straddles the cut.
        for cut in returns:
            choices = choices[(choices < cut-2*opening) | (choices > cut+.15+closing)]
        if len(choices):
            at = float(choices[np.argmin(abs(choices-at))])
        elif any(cut-2*opening <= at <= cut+.15+closing for cut in returns):
            continue
        previous = at
        yield at, closing, opening


class Choreography:
    def __init__(self,speech,plan,observed,tone="friendly"):
        shots,cuts=plan
        opt=shots[0].direction
        level=INTENSITIES[opt["intensity"]]
        style=opt["style"]
        body=level*{"natural":1.,"studio":.74,"casual":1.10,"demonstration":.90}[style]
        t=np.arange(math.ceil(speech.duration*30))/30.
        self.events=[]
        balanced=body_model()=="balanced"
        advanced=gesture_timing.enabled()
        vetoed=set()
        if advanced:
            from action_plan import events
            vetoed={at for at,_,neg in events(speech.words) if neg}
        arm_delta=np.zeros((len(t),2))
        self.beats=[]
        amplitude=envelope(speech.samples,speech.rate)
        rms=amplitude/max(.002,float(np.percentile(amplitude,94)))
        returns = [cuts[i] for i in range(1, len(shots))
                   if shots[i].mouth[2] and not shots[i-1].mouth[2]]
        self.blinks=list(pause_blinks(observed.blinks,rms,returns))
        f0=fundamental(speech.samples,speech.rate,len(rms))
        voiced=f0>0
        pitch=np.zeros_like(f0)
        if voiced.any():
            pitch[voiced]=np.clip(np.log2(f0[voiced]/np.median(f0[voiced])),-.64,.64)
        jaw=speech.lips[:,0]*(1.-speech.lips[:,3])
        strength=.43*rms.clip(0,1.3)+.35*jaw+.22*np.abs(pitch)
        nod=np.zeros_like(t)
        lean=np.zeros_like(t)
        target=np.zeros_like(t)
        bearing=np.zeros_like(t)
        focus=np.zeros_like(t)
        reach=np.zeros_like(t)
        wrist=np.zeros_like(t)
        digits=np.zeros_like(t)
        settling=np.zeros_like(t)
        warmth=np.zeros_like(t)
        breath=np.zeros_like(t)
        posture=np.zeros_like(t)
        tilt=np.zeros_like(t)
        ending=np.zeros_like(t)
        phrasing=np.zeros((len(t),3))
        # A spoken question can change both the chin and the shoulders,
        # including during otherwise quiet closing shots. Use measured pitch
        # slopes and phrase accents, independent of the arm's action clock.
        last_peak=-2.
        voiced_indices=np.flatnonzero(voiced)
        if len(voiced_indices):
            contour=np.interp(np.arange(len(pitch)),voiced_indices,pitch[voiced])
            for u,v,text in spoken_phrases(speech,amplitude):
                lo=max(0,round(u*100))
                hi=min(round(v*100),len(strength))
                if hi-lo<15 or not voiced[lo:hi].any():
                    continue
                asking=text.endswith("?")
                # Lead the final spoken stress with the gaze, even if the
                # first word of the question was much louder.
                first=max(lo,hi-42) if asking else lo
                peak=first+int(np.argmax(strength[first:hi]))
                center=peak/100.
                if center-last_peak<.78 and not asking:
                    continue
                last_peak=center
                stress=float(min(1.,strength[peak]))
                curve=contour[lo:hi]
                slope=float(np.clip((curve[-8:].mean()-curve[:8].mean())*1.65,-1.,1.))
                lift=hold(t,center-.31,center+.09,center+.135,center+.49)
                settle=hold(t,center-.38,center+.18,center+.38,center+.95)
                bias=(.035 if asking else -.028)*stress
                phrasing[:,0]+=bias*lift+.031*slope*settle
                phrasing[:,1]+=(.049*slope-.035*asking)*settle
                phrasing[:,2]+=(.039*slope+.043*asking)*settle
                breath+=.12*hold(t,u-.31,u+.04,center+.12,v+.24)
                if asking:
                    warmth+=.20*settle
        last_shift=0.
        last_tilt=0.
        last=-2.
        handover=None
        # Only choose a purposeful gesture where the presenter is in shot.
        # Rank Vietnamese content and 10 ms acoustic peaks jointly.
        for index,(shot,a,b) in enumerate(zip(shots,cuts,cuts[1:])):
            if shot.pickup:
                self.events.append(dict(intent="pickup",start=round(a,3),end=round(b,3)))
                # The load changes hands even if an insert obscures the
                # presenter before the cut. Only gaze needs a visible face.
                if balanced and (shot.grasp or {}).get("event",{}).get("action")=="transfer":
                    at=shot.grasp["event"]["anchor"]
                    handover=round(at,3)
                    arm_delta[:,0]+=.20*hold(t,at-.85,at+.05,at+.65,at+1.61)
                    arm_delta[:,1]-=.20*hold(t,at+.43,at+1.47,b+.07,b+1.)
                continue
            if not shot.coordinated_wear and shot.gesture not in (12,13,14):
                continue
            closing=index==len(shots)-1 and index>0
            hand_allowed=opt["interaction"]!="none" and not closing
            aim={1:-.32,12:.13,13:-.31,14:1.}[shot.gesture]
            if shot.gesture==12 and shot.grasp:
                aim=.56 if shot.grasp.get("left") else -.46
                event=shot.grasp.get("event",{})
                if event.get("action")=="ear" and a<=event["anchor"]<b:
                    at=event["anchor"]
                    listening=hold(t,at+.08,at+.99,at+1.61,at+2.53)
                    if balanced:
                        from phone_actions import ear_contact
                        # Estimate relative elevation from the same learned
                        # reach the renderer actually uses, not a voice beat.
                        ids=np.flatnonzero((t>=at-.14)&(t<=at+2.45))
                        arm_delta[ids,1]=[.39*ear_contact(s-at)[0] for s in t[ids]]
                    tilt-=.046*listening
                    lean+=.16*body*listening
                    self.events.append(dict(intent="listen_phone",at=round(at,3)))
            words=[(u,v,w) for u,v,w in speech.words if a<=(u+v)*.5<b]
            candidates=[]
            if closing:
                ending+=step(t,a+.08,min(b,a+.7))
            for u,v,original in words:
                w=re.sub(r"[^\w]","",original.casefold())
                lo=max(0,int(100*u))
                hi=min(len(strength),max(lo+1,round(100*v)))
                if lo>=hi:
                    continue
                peak=lo+int(np.argmax(strength[lo:hi]))
                center=.64*(peak/100.)+.36*(u+v)*.5
                stress=float(min(1.,strength[peak]))
                if stress<.08:
                    continue
                if original.endswith("?"):
                    warmth+=.27*hold(t,center-.43,center,center+.26,center+.88)
                # Enumerating measurements calls for a quiet hold.
                if any(c.isdigit() for c in w) or w in {"gam","giá","đồng","cm","kg","giờ","inch"}:
                    settling+=hold(t,u-.36,u-.08,v+.07,v+.45)
                if w in {"và","đã","mình","của","để","ở","với","rồi","là","thì","hay"}:
                    continue
                intent="accent"
                bonus=0.
                if w in {"đây","mẫu","chiếc","điện","cầm","đưa","nhìn","xoay","thử","đeo","đệm","chỉnh","túi","hộp","chai","mời"}:
                    intent,bonus="introduce",.8
                if w in {"quai","chụp","khóa","camera","nắp","mép","viền","mặt","nút","chữ","logo","màu","chất","vải"}:
                    intent,bonus="detail",.68
                if closing:
                    intent="return"
                    bonus=.55 if w in {"bạn","thích","chọn","sao","nhé"} else 0.
                if advanced and (u+v)*.5 in vetoed:
                    continue
                if center<a+.53 or center>b-.36:
                    continue
                candidates.append((stress+bonus,center,stress,w,intent,float(pitch[peak])))
            selected=[]
            for row in sorted(candidates,reverse=True):
                if any(abs(item[1]-row[1])<2.55 for item in selected):
                    continue
                if row[0]<.46 or len(selected)>=max(1,int((b-a)/2.75)):
                    continue
                selected.append(row)
            for _,center,stress,word,intent,pitch_here in sorted(selected,key=lambda r:r[1]):
                if center-last<1.15:
                    continue
                last=center
                purposeful=intent in ("introduce","detail") and hand_allowed
                stop=min(b-.04,center+.41+.24*stress)
                weight=body*(.55+.42*stress)
                if intent=="return":
                    weight*=.70
                accent=Accent(center,weight,stop,aim,word,intent)
                self.beats.append(accent)
                event=dict(intent=intent,at=round(center,3),word=word,
                           strength=round(stress,3),gesture=purposeful)
                self.events.append(event)
                # Shift to the next stance from the held pose. Never alternate
                # direction by word index or replay one arm sweep per sentence.
                desired=weight*(.104*aim if purposeful else -.035 if closing else .055*pitch_here)
                posture+=(desired-last_shift)*step(t,center-.68,center+.26)
                last_shift=desired
                angle=weight*(.054*pitch_here+(.034*aim if purposeful else -.026))
                tilt+=(angle-last_tilt)*step(t,center-.41,center+.30)
                last_tilt=angle
                nod+=weight*hold(t,center-.20,center+.05,center+.075,center+.39)
                breath+=.21*hold(t,center-.64,center-.34,center-.26,center+.25)
                if not purposeful:
                    continue
                # Glance precedes head rotation, followed by shoulder, elbow
                # and wrist. Eyes find the camera again ahead of the neck.
                event.update(eye=round(center-.52,3),head=round(center-.385,3))
                gaze=hold(t,center-.52,center-.397,stop-.15,stop+.06)
                head=hold(t,center-.385,center+.045,stop-.035,stop+.49)
                target+=head*aim
                focus+=gaze
                bearing+=gaze*aim
                lean+=weight*hold(t,center-.39,center+.08,stop,stop+.64)
                reach+=weight*hold(t,center-.34,center+.11,stop+.04,stop+.70)
                wrist+=weight*hold(t,center-.25,center+.15,stop+.08,stop+.76)
                digits+=weight*hold(t,center-.17,center+.18,stop+.04,stop+.69)
        # Connect the wide shot to the same pickup clock as the close-up.
        # A look down at a product near the centre doesn't require a yaw.
        down=np.zeros_like(t)
        for index,(shot,a,b) in enumerate(zip(shots,cuts,cuts[1:])):
            if shot.pickup and index and shots[index-1].gesture==12:
                parent=shots[index-1]
                rect=parent.overlay.getbbox() if parent.overlay is not None else None
                if not rect:
                    continue
                cx=(rect[0]+rect[2])*.5/parent.overlay.width
                if parent.grasp:
                    # The stored overlay is now the source, not the screen layout.
                    from phone_grip import pose
                    shape=parent.grasp["geometry"]
                    cx=pose((shape["width"],shape["height"],.5),0.,parent.grasp,wide=True)[0]/720.
                eye_x=parent.landmarks(parent.eyes)[0]/720.
                side=float(np.clip((cx-eye_x)*2.,-.82,.82))
                # Eyes acquire the target before the cut. Settle after the
                # fingers release, then return to eye contact before the neck.
                if balanced and parent.grasp and (shot.grasp or {}).get("event",{}).get("action")=="transfer":
                    # The outgoing glance was previously reused on the return
                    # shot even when the other hand now carries the phone.
                    from phone_actions import adjust
                    tr=pose((shape["width"],shape["height"],.5),1.,parent.grasp,wide=True)
                    event=shot.grasp["event"]
                    at=event["anchor"]
                    right=adjust(tr,event,b-at,True)[0]/720.
                    final=float(np.clip((right-eye_x)*2.,-.82,.82))
                    side=side+(final-side)*step(t,at-.58,at+.86)
                    self.events.append(dict(intent="follow_transfer",at=round(at,3),
                                            exit_side=round(final,3)))
                start=max(cuts[index-1]+.15,a-.64)
                eye=hold(t,start,start+.15,a+.20,a+.50)
                neck=hold(t,start+.13,a-.04,a+.27,a+.73)
                if index+1<len(shots) and shots[index+1].gesture==12:
                    eye+=hold(t,b-.50,b-.28,b+.02,b+.23)*.54
                    neck+=hold(t,b-.48,b-.15,b+.08,b+.49)*.61
                lean+=.38*body*neck
                self.events.append(dict(intent="look_to_grip",eye=round(start,3),
                                        head=round(start+.13,3),at=round(a,3)))
            elif shot.coordinated_wear and shot.interaction in ("neckline","collar"):
                action=scheduled_action(shot,a,b,speech,tone)
                if action.release<a:
                    continue
                if advanced or opt.get("wardrobe"):
                    travel=np.array([action.hold(s) for s in t])
                    arm_delta[:,1]+=.24*travel
                    lean+=.12*body*travel
                    settling=np.maximum(settling,.75*travel)
                start=max(a,action.contact-action.lift-.16)
                stop=min(action.release,action.contact+.34)
                eye=hold(t,start,start+.13,stop,stop+.19)
                neck=hold(t,start+.12,action.contact,stop+.06,stop+.49)
                side=-.30
                self.events.append(dict(intent="look_to_collar",eye=round(start,3),
                                        head=round(start+.12,3),at=round(action.contact,3)))
            elif advanced and shot.gesture==13 and shot.interaction=="ear":
                from filming import pad_motion
                action=scheduled_action(shot,a,b,speech,tone)
                if action.release<a:
                    continue
                start=max(a,action.contact-action.lift-.14)
                at=action.contact
                ids=np.flatnonzero((t>=start)&(t<=b))
                pad=np.zeros_like(t)
                pad[ids]=[pad_motion(action,s)[0] for s in t[ids]]
                arm_delta[:,1]+=.34*pad
                # Tilt towards the pad. Keep looking outwards during the hold.
                glance=hold(t,start,start+.12,at-.15,at+.21)
                bearing=bearing*(1.-glance)-.27*glance
                focus=np.maximum(focus,.16*glance)
                target=target*(1.-pad)-.21*pad
                tilt-=.034*pad
                lean+=.11*body*pad
                settling=np.maximum(settling,.8*pad)
                self.events.append(dict(intent="adjust_pad",eye=round(start,3),
                                        head=round(start+.14,3),at=round(at,3)))
                continue
            else:
                continue
            bearing=bearing*(1.-eye)+side*eye
            focus=np.maximum(focus,eye)
            target=target*(1.-neck)+side*neck
            down=np.maximum(down,neck)

        if "requested" in opt:
            from directed import gaze
            gaze(shots, cuts, t, bearing, focus, target, down, self.events, hold)
        if balanced:
            # The free palm has already returned to a quiet pose as the
            # other hand takes the phone to the ear. Keep gaze off the glass
            # during listening, then briefly reacquire it on the descent.
            for s in shots:
                command=(s.grasp or {}).get("event",{})
                if not s.pickup or command.get("action")!="ear":
                    continue
                at=command["anchor"]
                quiet=hold(t,at-.36,at+.24,at+1.72,at+2.53)
                acquire=hold(t,at-.32,at-.16,at+.09,at+.47)
                release=hold(t,at+1.61,at+1.82,at+2.06,at+2.48)
                glance=acquire+.67*release
                bearing=(1.-quiet)*bearing*(1.-glance)-.43*glance
                focus=np.maximum((1.-quiet)*focus,.67*glance)
                target=(1.-quiet)*target-.23*glance-.32*quiet
                down=(1.-quiet)*down
                reach*=1.-quiet
                wrist*=1.-quiet
                digits*=1.-quiet
                break
        if balanced and opt["interaction"]!="none" and any(s.gesture==12 for s in shots):
            from forearm import relaxed_track
            listen=[e["at"] for e in self.events if e["intent"]=="listen_phone"]
            self.forearm_rest=relaxed_track(t,self.beats,listen)
            # Left palm moves from its desk rest. On the far side of a
            # handover the palm is replaced by the load-bearing phone hand.
            free=1. if handover is None else 1.-step(t,handover-.95,handover-.12)
            arm_delta[:,0]-=.16*free*self.forearm_rest
        if opt.get("wardrobe") in ("top","collared"):
            # One deliberate change of stance; keep the same phase across cuts.
            self.show_turn = np.zeros_like(t)
            detail = {"showcase","worn_detail"}
            if not any(s.direction["angle"] in detail for s in shots):
                detail.add("listen")
            for shot,a,b in zip(shots,cuts,cuts[1:]):
                allow_turn = "turn" not in shot.direction.get("denied", ())
                directed = shot.direction.get("requested")
                if directed is not None and any("turn" in s.direction["requested"] for s in shots):
                    allow_turn &= "turn" in directed
                if allow_turn and shot.direction["angle"] in detail and b-a>2.:
                    duration = b-a
                    turn = hold(t,a-.26,a+.40*duration,a+.57*duration,b+.38)
                    self.show_turn = -.062*body*turn
                    posture += .053*body*turn
                    phrasing[:,1] += .026*turn
                    self.events.append(dict(intent="show_shirt",start=round(a,3),end=round(b,3)))
                    break
        self.arm_delta=arm_delta
        import kinetic
        if balanced and kinetic.enabled():
            # The speech clock continues through cutaways and the closing line.
            self.goals=kinetic.speech_plan(t,strength,self.beats,body,np.clip(settling,0.,1.))
        # Hold the support still during numerical detail. Smooth the pressure
        # independently, so it never snaps to zero at a caption boundary.
        stable=1.-.59*np.clip(settling,0.,1.)
        self.hand=damp(np.column_stack((reach*stable,wrist*stable,digits*stable,
                                      (reach-wrist)*.66)),3.65,.94,.105)
        self.turn=damp(np.column_stack((-.103*body*np.maximum(abs(target),down)-.048*nod,
                                      .134*body*target+.29*posture,
                                      tilt-.014*nod))+body*phrasing,3.15,.88,.021)
        self.gaze=damp(np.column_stack((3.97*bearing,3.56*focus)),8.4,.95,1.65)
        self.balance=damp(np.column_stack((posture,.24*lean,breath)),1.92,.99,.035)
        self.closed=ending
        self.warmth=warmth
        self.nod=nod
        self.body=body
        self.phrasing=damp(phrasing,2.2,.94,.016)

    def sample(self,t,ex):
        i=min(len(self.turn)-1,round(t*30))
        gaze=self.gaze[i]
        head=self.turn[i]
        shift,lean,breath=self.balance[i]
        b=self.body
        soft=self.closed[i]
        # Retain acoustically conditioned residuals and breathing. The
        # alternating pose cycle in the old prosody track is attenuated.
        turn=np.clip(head+b*np.array([.35*ex.pitch-.029*ex.nod,
                                        .30*ex.yaw,.29*ex.roll]),
                     [-.195,-.189,-.099],[.195,.189,.099])
        blink=0.
        for at,up,down in self.blinks:
            if at-.18<t<at+.32:
                blink=max(blink,math.exp(-((t-at)/(up if t<at else down))**2))
        smile=min(.75,.56*ex.smile+.075+.074*soft+self.warmth[i])
        iris=(gaze[0]-5.2*turn[1]+.42*ex.refocus,
              gaze[1]-.38*ex.brow-.18*ex.attention)
        return dict(gaze=iris,turn=tuple(turn),blink=blink,hand=tuple(self.hand[i]),
                    beat=float(self.hand[i,0]),posture=(shift+lean,
                    .22+.42*ex.breath+.17*ex.intake+breath,.56*ex.nod),
                    affect=(min(.88,.58*ex.brow+.19*self.nod[i]),smile),
                    carry=.84*shift+.28*ex.carry-.041*soft+1.05*b*self.phrasing[i,2],
                    warmth=smile,attention=.62*ex.attention+.08*self.nod[i])
