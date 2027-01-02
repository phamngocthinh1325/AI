"""Calibrated cutout regression tests, no model downloads."""
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
import numpy as np

import wear_catalog as catalog


def cutout(family):
    size = {"pants": (240,600), "skirt": (280,534), "shoes": (250,160),
            "watch": (100,400), "hat": (540,342), "necklace": (200,165)}[family]
    image = Image.new("RGBA",size)
    d = ImageDraw.Draw(image)
    c = (220,31,12,255)
    if family == "pants":
        d.polygon([(34,0),(206,0),(239,120),(209,599),(140,599),(120,125),
                   (99,599),(30,599),(0,120)],fill=c)
    elif family == "skirt":
        d.polygon([(66,0),(214,0),(279,533),(0,533)],fill=c)
    elif family == "shoes":
        for x in (0,140):
            d.polygon([(x+35,0),(x+75,0),(x+89,37),(x+109,121),
                       (x+109,150),(x+98,159),(x+10,159),(x,150),(x,121),(x+20,37)],fill=c)
    elif family == "watch":
        d.rectangle((26,0,74,399),fill=c)
        d.ellipse((0,150,99,249),fill=c)
        d.ellipse((10,160,89,239),fill=(18,27,18))
    elif family == "hat":
        d.ellipse((59,0,481,402),fill=c)
        d.rectangle((59,190,481,302),fill=c)
        d.ellipse((0,241,539,341),fill=c)
    else:
        d.arc((0,-164,199,164),0,180,fill=c,width=7)
        d.ellipse((87,144,112,164),fill=c)
    return image


class CalibratedWardrobeTests(unittest.TestCase):
    def test_type(self):
        for group,title,expected in (
            ("bottom","quần bò","pants"),("bottom","chân váy dài","skirt"),
            ("bottom","chân váy ngắn","unsupported"),("bottom","quần đùi","unsupported"),
            ("shoes","giày thể thao","shoes"),("shoes","giày cao gót","unsupported"),
            ("accessory","đồng hồ đeo tay","watch"),("accessory","mũ lưỡi trai","hat"),
            ("accessory","kính mắt",""),("accessory","dây chuyền","necklace"),
            ("top","Áo thun",""),("outfit","bộ com lê","unsupported"),
            ("tech","smartwatch","watch"),("tech","đồng hồ để bàn",""),
        ):
            with self.subTest(group=group,title=title):
                self.assertEqual(catalog.kind(group,title),expected)

    def test_fitted_master(self):
        for kind,points in {
            "pants":[(400,700),(403,1230),(511,1228)],
            "skirt":[(460,700),(460,1250)],
            "shoes":[(417,1556),(520,1556)],
            "watch":[(290,763)],"hat":[(476,44),(457,258)],
            "necklace":[(496,777)],
        }.items():
            with self.subTest(kind=kind):
                shot = catalog.fit(cutout(kind),kind)
                self.assertIsNotNone(shot)
                self.assertIsNone(shot.overlay)
                self.assertEqual(shot.portrait, "" if kind in ("hat","necklace") else "body")
                for x,y in points:
                    r,g,b = shot.image.getpixel((x,y))
                    self.assertGreater(r-g,80)
                path = catalog.PLATES[shot.portrait or "front"][0]
                with Image.open(catalog.ROOT / path) as original:
                    face = tuple(map(int,shot.mouth[:2]))
                    self.assertEqual(shot.image.getpixel(face),original.convert("RGB").getpixel(face))

    def test_unknown_plate_rejected(self):
        with patch.dict(catalog.PLATES,body=("assets/body.png","0"*64)):
            self.assertIsNone(catalog.fit(cutout("watch"),"watch"))

    def test_no_fabrication(self):
        for kind in catalog.HINTS:
            with self.subTest(kind=kind):
                for image in (None,Image.new("RGBA",(250,600),"red"),Image.new("RGBA",(40,40),"red")):
                    self.assertIsNone(catalog.fit(image,kind))
                self.assertTrue(catalog.hint(kind))
        self.assertIsNone(catalog.fit(cutout("shoes").crop((0,0,110,160)),"shoes"))
        pants = cutout("pants")
        ImageDraw.Draw(pants).rectangle((42,200,64,225),fill=(0,0,0,0))
        self.assertIsNone(catalog.fit(pants,"pants"))