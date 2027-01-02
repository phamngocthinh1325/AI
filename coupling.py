"""Offline upper-body coupling. Runtime inputs are in radians at video rate."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import numpy as np
import continuity
import hair_motion

MODEL=Path(__file__).with_name("assets")/"coupling.npz"
TRIAL=MODEL.with_name("coupling_trial.npz")
BALANCED=MODEL.with_name("coupling_balanced.npz")
BALANCED_SHA256="6cef2934ce92eeb2fb2d33eff06001fee73f63613061869226b08a9cd1c555ec"
TRIAL_SHA256="c783485f5e498580e81371982021df328950a47f06e31554d5dd6419c14c17e5"
OFFSETS=(-10,-5,-2,0,2,5,10)


def features(signal):
    ids=np.arange(len(signal))
    return np.concatenate([signal[np.clip(ids+offset,0,len(ids)-1)] for offset in OFFSETS],1)


def selected():
    name=os.getenv("LINH_BODY_MODEL")
    return name if name in ("trial","balanced") else "base"


def _trial_source(name):
    path,digest=(BALANCED,BALANCED_SHA256) if name=="balanced" else (TRIAL,TRIAL_SHA256)
    # Verify the same bytes we decode, before opening the archive.
    try:
        with path.open("rb") as handle:
            raw = handle.read(16384)
        if len(raw) == 16384 or sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected coupling trial checksum")
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Thiếu hoặc sai tệp assets/{path.name}. Hãy khôi phục đúng tệp "
            "hoặc đặt LINH_BODY_MODEL=base và khởi động lại Linh Studio."
        ) from exc
    return BytesIO(raw)


@lru_cache(maxsize=3)
def weights(name=None):
    name=name or selected()
    if name in ("trial","balanced"):
        source = _trial_source(name)
    else:
        if not MODEL.is_file():
            raise RuntimeError("Thiếu assets/coupling.npz. Hãy khôi phục mô hình chuyển động từ dự án.")
        source = MODEL
    with np.load(source,allow_pickle=False) as z:
        matrix=z["matrix"]
        if matrix.shape!=(len(OFFSETS)*5,6) or not np.isfinite(matrix).all():
            raise RuntimeError("Dữ liệu chuyển động cổ và vai không hợp lệ.")
        return matrix


def follow(head,arms):
    """Predict chest and lower-neck rotations. Taper mesh motion near its limits."""
    signal=np.column_stack((head,arms))
    y=features(signal)@weights(selected())
    limits=np.array([.074,.092,.072,.122,.139,.13])
    return limits*np.tanh(y/limits)


def spring(target,hz,damping=.82):
    # Four substeps per frame. A ponytail, bun and dangling earring have
    # different moments of inertia. Filter absolute motion before subtraction.
    omega=2.*np.pi*hz
    position=np.array(target[0],float)
    velocity=np.zeros_like(position)
    samples=[]
    for goal in target:
        for _ in range(4):
            accel=omega**2*(goal-position)-2.*omega*damping*velocity
            velocity+=accel/120.
            position+=velocity/120.
        samples.append(position.copy())
    return np.asarray(samples)



def lock_motion(head, joint, carry):
    """Displacement relative to the ear, in mouth widths at 30 Hz.

    Positive roll moves a point above the neck to screen left. A loose end
    trails on acceleration but does not keep trailing at constant speed.
    Integrate from the full track so cuts and resumed blocks agree.
    """
    root = carry - .91*head[:,2] - 1.22*joint[:,2] - .94*joint[:,5]
    velocity = np.diff(root, prepend=root[0])
    # A damped tip driven by base acceleration, plus a small rotation drag.
    acceleration = np.diff(velocity, prepend=0.)*900.
    omega = 2*np.pi*2.65
    displacement = spring((-acceleration/omega**2)[:,None], 2.65, .74)[:,0]
    roll = head[:,2] + .25*head[:,1]
    drag = spring(roll[:,None], 3.1, .78)[:,0]-roll
    return .135*np.tanh((displacement+.67*drag)/.135)


class Follow:
    """One continuous track and its inertial response, shared across all angles."""
    def __init__(self,performance,expressions,fps=30):
        self.rate=fps
        self.samples=[performance.sample(i/fps,ex) for i,ex in enumerate(expressions)]
        self.attachments=[]
        # Retarget the learned response at its native 30 fps.
        t=np.arange(len(self.samples))/fps
        base=np.arange(0,len(self.samples)/fps,1/30)
        def convert(values,at,source):
            return np.column_stack([np.interp(at,source,x) for x in np.array(values).T])
        head=convert([item["turn"] for item in self.samples],base,t)
        lift=convert([[.37*item["hand"][0],.08*item["beat"]] for item in self.samples],base,t)
        if selected()=="balanced" and hasattr(performance,"arm_delta"):
            # The two CMU channels are anatomical left and right. Keep the
            # standard track for clips with no asymmetric phone movement.
            lift+=convert(performance.arm_delta,base,t)
        wrists=None
        if hasattr(performance,"goals"):
            import kinetic
            import gesture_timing
            goals=convert(performance.goals,base,t)
            if gesture_timing.enabled():
                head=gesture_timing.retime(head)
            head,lift,wrists=kinetic.perform(head,lift,goals)
        refined=continuity.enabled()
        if refined:
            # Estimate residuals at the native 30 Hz. Retarget the neck,
            # eyes and inertial attachments to this same corrected skull.
            limits=np.array([.195,.189,.099])
            head=np.clip(continuity.correct(head,"head"),-limits,limits)
            if wrists is not None:
                wrists=continuity.correct(wrists,"wrist")
        if wrists is not None or refined:
            for pose,turn in zip(self.samples,convert(head,t,base)):
                old=pose["turn"]
                pose["turn"]=tuple(turn)
                # Counter-rotate the gaze with the revised skull trajectory.
                pose["gaze"]=(pose["gaze"][0]+5.2*(old[1]-turn[1]),pose["gaze"][1])
        if hasattr(performance,"show_turn"):
            import drape
            # Only a visible reaching arm may pull a sleeve. Generic emphasis
            # gestures in the narration track do not move a hand in this rig.
            arms=convert(performance.arm_delta,base,t)
            raise_angles=drape.predict(np.column_stack((head,arms)))
            fabric=np.column_stack((convert(raise_angles,t,base),performance.show_turn))
            for pose,components in zip(self.samples,fabric):
                pose["fabric"]=tuple(map(float,components))
        joint=follow(head,lift)
        if refined:
            limits=np.array([.074,.092,.072,.122,.139,.13])
            joint=np.clip(np.column_stack((continuity.correct(joint[:,:3],"chest"),
                                           continuity.correct(joint[:,3:],"neck"))),-limits,limits)
            continuity.condition_secondary(self.samples)
        # Keep the bun near the crown. Loose strands trail longer and
        # earrings act like small pendulums at the base of each ear.
        slopes=np.column_stack((head[:,2]+.22*head[:,1],head[:,0],head[:,1]))
        bun=spring(slopes,3.7,.80)-slopes
        carry=np.interp(base,t,[p.get("carry",0.) for p in self.samples])
        hair=lock_motion(head,joint,carry)
        if hair_motion.enabled():
            # Store separately from the 17 joint channels. Subframe shutter
            # samples and checkpoint playback use the same absolute clock.
            bend=hair_motion.offsets(head,joint,carry)
            for pose,row in zip(self.samples,convert(bend.reshape(len(head),8),t,base)):
                pose.update(bendLeft=tuple(row[:4]),bendRight=tuple(row[4:]),chainBlend=1.)
        drop=spring(slopes,3.35,.46)-slopes
        secondary=np.column_stack((bun[:,0],bun[:,1],hair,drop[:,0]))
        self.outputs=convert(np.column_stack((joint,secondary)),t,base)
        if selected()=="balanced" and hasattr(performance,"forearm_rest"):
            # Store the optional channel alongside the joints in motion.npz.
            arm=np.interp(t,np.arange(len(performance.forearm_rest))/30.,performance.forearm_rest)
            self.outputs=np.column_stack((self.outputs,arm))

        if wrists is not None:
            # A reserved palm slot keeps hair and all 6 wrist channels
            # at the same offsets on wearing, talking and handheld shots.
            if self.outputs.shape[1]==10:
                self.outputs=np.column_stack((self.outputs,np.zeros(len(t))))
            self.outputs=np.column_stack((self.outputs,convert(wrists,t,base)))

    def carried_pose(self,pose,time,left,steady):
        if self.outputs.shape[1]<17:
            return pose
        from kinetic import carry
        return carry(pose,self.outputs[:,11:17],round(time*self.rate),left,steady)

    def palm_rest(self,time):
        if self.outputs.shape[1]<11:
            return 0.
        i=int(np.clip(round(time*self.rate),0,len(self.outputs)-1))
        return float(self.outputs[i,10])

    def sample(self,time):
        i=int(np.clip(round(time*self.rate),0,len(self.samples)-1))
        if continuity.enabled():
            pose,joint=continuity.at(self.samples,self.outputs,time*self.rate)
        else:
            pose=dict(self.samples[i])
            joint=self.outputs[i]
        pose.update(chest=tuple(joint[:3]),cervical=tuple(joint[3:6]),lag=tuple(joint[6:10]))
        return pose
