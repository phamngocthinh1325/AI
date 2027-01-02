"""Try-on must stay on the actor through lens changes and checkpoint restores."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import ai
import wardrobe
from checkpoints import Journal
from speech import Speech
from test_eyewear_fit import glasses
from test_garment_fit import tee
from test_wear_catalog import cutout


OPTIONS = dict(mode="enhanced",style="natural",intensity="natural",interaction="auto")


def upload(piece):
    im = Image.new("RGB",piece.size,"white")
    im.paste(piece,mask=piece.getchannel("A"))
    im.info["product_alpha"] = piece.getchannel("A")
    return im


def voice(text="Chạm nhẹ vào cổ áo"):
    return Speech(np.zeros(120000,"f4"),10000,[(3.,5.,text)],[0.,3.,6.,9.],
                  np.zeros((1200,4),"f4"),[])


class LockedOutfit(TestCase):
    def test_defaults_respect_manual_scene_and_policy(self):
        self.assertTrue(ai.options({})["try_on"])
        for form in (dict(try_on="0"),dict(presentation="table"),dict(sample="headphones"),
                     dict(presentation="demo",motion_quality="enhanced",product_interaction="none")):
            self.assertFalse(ai.options(form)["try_on"])

    def test_every_lens_shares_fitted_pixels(self):
        (shots,cuts),labels,_ = wardrobe.arrange([upload(tee())],"top",voice(),OPTIONS)
        self.assertEqual(labels,["listen","adjust","worn_detail","portrait"])
        self.assertEqual(cuts,[0.,3.,6.,9.,12.])
        self.assertEqual(wardrobe.validate(shots,"top")["shots"],4)
        self.assertEqual(len({s.detail_view for s in shots}),4)
        self.assertEqual([s.interaction for s in shots],["","neckline","",""])
        for s in shots:
            self.assertIs(s.image,shots[0].image)
            self.assertIsNone(s.overlay)
            self.assertTrue(s.coordinated_wear)
        for bad in (replace(shots[-1],image=shots[-1].image.copy()),
                    replace(shots[-1],overlay=tee()),replace(shots[-1],direction={}),
                    replace(shots[-1],gesture=0)):
            with self.assertRaises(ValueError):
                wardrobe.validate(shots[:-1]+[bad],"top")

    def test_alternate_input_and_negation(self):
        blank=upload(Image.new("RGBA",(300,300),"black"))
        valid=upload(tee())
        (shots,_),labels,_ = wardrobe.arrange([blank,valid],"top",voice("Đừng chạm cổ áo."),OPTIONS)
        self.assertNotIn("adjust",labels)
        self.assertEqual(wardrobe.validate(shots,"top")["source"],2)
        with self.assertRaisesRegex(ValueError,"tay ngắn"):
            wardrobe.arrange([blank],"top",voice(),OPTIONS)
        (shots,_),labels,_ = wardrobe.arrange([valid],"top",voice(),OPTIONS,fixed=True)
        self.assertEqual(labels,["listen"])
        self.assertEqual(shots[0].detail_view,(1.,0.,0.))

    def test_other_geometry_requires_evidence(self):
        for title in ("Áo hoodie","Áo khoác","Áo dài tay","Áo có mũ"):
            kind=wardrobe.family("top",title)
            with self.assertRaisesRegex(ValueError,"Chưa thể mặc thử"):
                wardrobe.fitted_actor([upload(tee())],kind)
        for title in ("Áo polo","Sơ mi tay ngắn"):
            kind=wardrobe.family("top",title)
            self.assertEqual(kind,"collared")
            with self.assertRaisesRegex(ValueError,"nẹp"):
                wardrobe.fitted_actor([upload(tee())],kind)
        polo=tee()
        draw=ImageDraw.Draw(polo)
        draw.polygon([(88,14),(128,14),(124,63),(95,46)],fill="white")
        draw.polygon([(192,14),(152,14),(156,63),(185,46)],fill="white")
        draw.rectangle((136,52,144,124),fill="white")
        self.assertIsNotNone(wardrobe.fitted_actor([upload(polo)],"collared")[0])

    def test_actor_selection_for_accessories_and_bottoms(self):
        for kind in ["pants","skirt","watch","shoes","hat","necklace","glasses"]:
            with self.subTest(kind=kind):
                piece = glasses() if kind=="glasses" else cutout(kind)
                (shots,_),_,_ = wardrobe.arrange([upload(piece)],kind,voice(),OPTIONS)
                self.assertEqual(wardrobe.validate(shots,kind)["kind"],kind)
                self.assertFalse(any(s.interaction for s in shots))

    def test_checkpoint_roundtrip_and_tamper(self):
        images=[upload(tee())]
        speech=voice()
        plan,labels,notes = wardrobe.arrange(images,"top",speech,OPTIONS)
        with TemporaryDirectory() as tmp, patch("checkpoints.check_ram"):
            job=Journal(Path(tmp),"4"*32)
            job.begin(images,ai.options({}))
            job.script(lambda: ("Áo thun",["Cổ áo"],"top"))
            job.audio(speech,[])
            job.characters(plan,"wear",labels,notes,True)
            again=Journal(tmp,job.key)
            _,options=again.open()
            self.assertTrue(options["try_on"])
            (shots,_),mode,*_=again.plan()
            self.assertEqual(mode,"wear")
            self.assertEqual(wardrobe.validate(shots,"top"),wardrobe.validate(plan[0],"top"))
            again.file("plates.npz").write_bytes(b"broken")
            again.open()
            self.assertFalse(again.has("character"))
            self.assertTrue(again.has("audio"))
