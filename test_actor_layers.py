"""Offline checks for scene registration and room reconstruction."""
from dataclasses import replace
from unittest import TestCase

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from actor_layers import _fill, _plate, prepare
from motion import Shot, wearer
from prepare_models import ROOT


def segment(_, image, size):
    x = np.linspace(0., 1., size[0])
    return np.tile((abs(x-.5)<.22).astype("f4"), (size[1],1))


class ActorLayers(TestCase):
    def tearDown(self):
        _plate.cache_clear()

    def test_room_never_pulls_pixels_from_hidden_silhouette(self):
        src = Image.new("RGB", (183, 291), (21,145,190))
        mask = Image.new("L", src.size)
        ImageDraw.Draw(mask).ellipse((28,19,147,240), fill=255)
        src.paste((240,8,97), (0,0,*src.size), mask)
        room = _fill(src, mask)
        self.assertTrue(np.max(abs(np.asarray(room,dtype=int)-[21,145,190])) <= 4)
        self.assertIsNone(_fill(src, Image.new("L",src.size,255)))

    def test_registered_product_and_hole_are_separate_from_room(self):
        with Image.open(ROOT/"assets/hand.png") as f:
            src = f.convert("RGB")
        draw = ImageDraw.Draw(src)
        draw.rectangle((706,586,809,886),fill=(0,255,0))
        draw.rectangle((734,622,778,790),fill=(220,0,255))
        with Image.open(ROOT/"assets/hand.png") as f:
            src.paste(f.crop((734,622,778,790)),(734,622))
        shot = replace(wearer(src,"palm",""),gesture=14)
        im = ImageOps.fit(src, (360,640))
        layer = prepare(im,shot,segment)
        self.assertEqual(layer.mode, "RGBA")
        self.assertEqual(layer.size, im.size)
        alpha = layer.getchannel("A")
        self.assertEqual(alpha.getpixel((290,320)),255)
        self.assertEqual(alpha.getpixel((290,270)),0)
        self.assertEqual(layer.getpixel((345,80))[:3],im.getpixel((345,80)))
        self.assertEqual(alpha.getpixel((180,280)),255)

    def test_worn_product_uses_the_same_landmark_crop_as_camera(self):
        with Image.open(ROOT/"static/linh.png") as f:
            src=f.convert("RGB")
        ImageDraw.Draw(src).rectangle((118,632,191,775), fill=(0,255,0))
        shot = wearer(src,"top","").crop((100,200,800,1444))
        result = prepare(ImageOps.fit(shot.image,(360,640)),shot,segment)
        self.assertEqual(result.getpixel((27,258))[3],255)
        self.assertEqual(result.getpixel((27,120))[3],0)

    def test_missing_calibration_and_invalid_masks_are_rejected(self):
        src = Image.new("RGB",(180,320))
        self.assertIsNone(prepare(src,Shot(src),segment))
        s = Shot(src,mouth=(497,561,104,0.),gesture=1)
        for bad in (0.,1.,np.nan):
            self.assertIsNone(prepare(src,s,lambda *args: np.full((320,320),bad)))
        self.assertIsNone(prepare(src,replace(s,portrait="body"),segment))
        self.assertIsNone(prepare(src,replace(s,mouth=(500,561,104,0.)),segment))
