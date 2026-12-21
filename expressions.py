"""Build Linh's facial expression textures with local LivePortrait ONNX models."""

from functools import lru_cache
from math import sin, cos
import numpy as np
from PIL import Image

from products import session
from prepare_models import ROOT, prepare


@lru_cache(maxsize=5)
def network(name):
    return session("face_" + name + ".onnx")


def angle(logits):
    prob = np.exp(logits[0] - logits.max())
    return np.deg2rad(np.average(np.arange(66) * 3 - 97.5, weights=prob))


def rotation(pitch, yaw, roll):
    x, y, z = map(sin, (pitch, yaw, roll))
    a, b, c = map(cos, (pitch, yaw, roll))
    return np.array([[b*c, b*z, -y], [c*x*y-a*z, x*y*z+a*c, b*x],
                     [a*c*y+x*z, a*y*z-c*x, a*b]], dtype="f4")


class Face:
    def __init__(self, im):
        pixels = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS), "f4")
        tensor = {"img": np.ascontiguousarray(pixels.transpose(2, 0, 1)[None] / 255)}
        self.volume = network("features").run(None, tensor)[0]
        pitch, yaw, roll, offset, expression, scale, landmarks = network("pose").run(None, tensor)
        self.angles = np.array([angle(data) for data in (pitch, yaw, roll)])
        self.neutral = landmarks.reshape(1, 21, 3) * scale[..., None]
        self.base = self.neutral @ rotation(*self.angles) + expression.reshape(1, 21, 3)*scale[..., None]
        self.base[:, :, :2] += offset[:, None, :2]

    def adjustment(self, name, ratios):
        features = np.concatenate((self.base.ravel(), np.array(ratios, "f4")))
        return network(name).run(None, {"input": features[None]})[0].reshape(1, 21, 3)

    def generate(self, lips=0., blink=0., rounded=0., pitch=0., yaw=0., roll=0.):
        delta = rotation(*(self.angles + np.deg2rad([pitch, yaw, roll]))) - rotation(*self.angles)
        target = self.base + self.neutral @ delta
        if lips:
            target += self.adjustment("lips", (0., lips)) - self.adjustment("lips", (0., 0.))
        if blink:
            target += (self.adjustment("eyes", (.39, .39, .0)) -
                       self.adjustment("eyes", (.39, .39, .39))) * blink
        if rounded:
            target[0, 19, 0] -= .016*rounded
            target[0, 20, 2] -= .009*rounded
        inputs = {"feature_3d": self.volume, "kp_source": self.base, "kp_driving": target}
        result = network("decoder").run(None, inputs)[0][0].transpose(1, 2, 0)
        return Image.fromarray(np.clip(result * 255, 0, 255).astype("uint8"))


POSES = (dict(), dict(lips=.12), dict(lips=.24), dict(lips=.36), dict(lips=.49),
         dict(lips=.32, rounded=-1.35), dict(lips=.29, rounded=1.35),
         dict(blink=.52), dict(blink=1))


def portrait_input(shot):
    """Normalize eye distance and roll for the local portrait model."""
    x, y, width, roll = shot.eyes
    a, b = cos(roll)*width/90, sin(roll)*width/90
    transform = (a, -b, x-a*254+b*263, b, a, y-b*254-a*263)
    return shot.image.transform((512, 512), Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)


def feature_region(frames, shot, landmark, size, origin, pixels, angle):
    """Register each texture back to its own shot, including the three-quarter view."""
    x, y, width, roll = shot.eyes
    u, v, extent, tilt = landmark
    cx = 254+((u-x)*cos(roll)+(v-y)*sin(roll))*90/width
    cy = 263+((v-y)*cos(roll)-(u-x)*sin(roll))*90/width
    scale = (extent/pixels)*(90/width)
    a, b = cos(tilt-roll-angle)*scale, sin(tilt-roll-angle)*scale
    ox, oy = origin
    affine = (a, -b, cx-a*ox+b*oy, b, a, cy-b*ox-a*oy)
    return np.stack([np.asarray(im.transform(size, Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC))
                     for im in frames])


def register_portrait(atlas, shot, frames):
    atlas[shot.portrait+"_mouth"] = feature_region(frames[:7], shot, shot.mouth, (128, 92),
                                                  (64, 39), 65, -.053)
    atlas[shot.portrait+"_eyes"] = feature_region([frames[0], frames[7], frames[8]], shot,
                                                 shot.eyes, (200, 88), (98, 43), 90, -.055)


def studio_portraits():
    from scenes import presented
    from motion import wearer
    from presentation import with_host
    blank=Image.new('RGBA',(40,50))
    yield 'table', with_host(blank,'table')
    yield 'palm', wearer(presented(blank, 'palm', ''), 'palm','')
    yield 'floor', with_host(blank,'floor')
    yield 'body', wearer(Image.open(ROOT/'assets/body.png').convert('RGB').resize((941,1672)), 'outfit','')


def add_studio(atlas, cache=None):
    for name, shot in studio_portraits():
        file = cache / (name+'.npz') if cache else None
        if file and file.exists():
            with np.load(file, allow_pickle=False) as part:
                atlas.update(part)
            continue
        neutral = portrait_input(shot)
        actor = Face(neutral)
        frames = [neutral]
        for params in [dict(lips=.18),dict(lips=.34),dict(lips=.49),dict(blink=.54),dict(blink=1.)]:
            frames.append(actor.generate(**params))
            print(name, params, flush=True)
        closed, small, medium, opened, halfblink, blink = frames
        mouth = feature_region([closed, small, medium, opened], shot, shot.mouth,
                               (128,92),(64,39),65,-.053)
        eyes = feature_region([closed, halfblink, blink], shot, shot.eyes,
                              (200,88),(98,43),90,-.055)
        part = {name+'_mouth': mouth, name+'_eyes': eyes}
        if file:
            np.savez_compressed(file, **part)
        atlas.update(part)


def build_atlas():
    from scenes import sample_shots
    from motion import example

    with Image.open(ROOT/"static"/"linh.png") as source:
        actor = Face(source.crop((90, 12, 898, 820)))
    array = np.stack([np.asarray(actor.generate(**params)) for params in POSES])
    atlas = dict(mouth=array[:7, 306:398, 194:322], eyes=array[[0, 7, 8], 220:308, 156:356])
    for sample in ("cardigan", "headphones"):
        for shot in example(list(sample_shots(sample)), sample):
            if not shot.portrait:
                continue
            neutral = portrait_input(shot)
            actor = Face(neutral)
            frames = [neutral, *(actor.generate(**params) for params in POSES[1:7]),
                      actor.generate(blink=.54), actor.generate(blink=1.)]
            register_portrait(atlas, shot, frames)
    add_studio(atlas)
    np.savez_compressed(ROOT/"assets"/"expressions.npz", **atlas)


if __name__ == "__main__":
    prepare(portrait=True)
    build_atlas()
