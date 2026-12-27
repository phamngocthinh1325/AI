"""Regressions for uploaded products and independent camera/actor motion."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from choreography import Choreography
from filming import arrange
from motion import Action, Expression, drive, wearer
from movie import motion_tracks
from pickup import grasp_family, plan_grasp
from presentation import isolate
from presenter import Performance
from products import read_image
from scenes import Camera, predict
from test_direction import fixture, options
from test_garment_fit import tee


def upload(piece):
    data = BytesIO()
    piece.save(data, format="PNG")
    return read_image(data.getvalue(), "image/png")


def parcel(w, h, mark=0):
    img = Image.new("RGBA", (w+48, h+48))
    pen = ImageDraw.Draw(img)
    pen.rounded_rectangle((24,24,w+23,h+23), min(w,h)//15, fill="#294064")
    if mark:
        y = int(h*mark)+24
        for i in range(5):
            pen.line((24+w*.07,y+5*i,24+w*.8,y+5*i),fill="white",width=2)
    return img


class Transfer(TestCase):
    def test_new_titles_and_widths_route_by_support(self):
        for group,title,w,h,kind in (
                ("kitchen","Bình giữ nhiệt tím",205,418,"bottle"),
                ("sports","Bình nước 07",165,392,"bottle"),
                ("other","Ốp điện thoại vuông",304,322,"case"),
                ("tech","Pin sạc dã ngoại",214,368,"compact"),
                ("tech","Điện thoại không nhãn",183,400,"phone"),
                ("stationery","Sổ tay giấy kẻ",188,297,"compact"),
                ("accessory","Hộp đựng kính",280,254,"case")):
            with self.subTest(title=title):
                piece = isolate(upload(parcel(w,h)),predict)
                self.assertEqual(piece.size,(w,h))
                self.assertEqual(grasp_family(group,title,piece),kind)
                plan = plan_grasp(piece,kind)
                self.assertTrue(plan["accepted"],plan["reason"])
                size = plan["geometry"]
                self.assertAlmostEqual(size["height"]/size["width"],h/w)
                self.assertEqual("rim" in plan,h/w>=1.28)

    def test_unknown_size_and_unreliable_shape_reject_grip(self):
        for group,title in (("other","Mẫu xanh"),("tech","Giá đỡ điện thoại"),
                            ("appliance","Máy làm nước đóng chai"),("tech","Máy tính bảng")):
            self.assertFalse(grasp_family(group,title,parcel(230,421)))
        piece = isolate(upload(parcel(200,437)),predict)
        ImageDraw.Draw(piece).rectangle((0,189,200,234), fill=(0,0,0,0))
        self.assertFalse(plan_grasp(piece,"bottle")["accepted"])

    def test_rim_contact_responds_to_detail_position(self):
        plans = [plan_grasp(isolate(upload(parcel(252,499,pos)),predict),"phone")
                 for pos in (.31,.51)]
        for plan in plans:
            self.assertTrue(plan["accepted"])
        self.assertGreater(plans[0]["geometry"]["pivot"],plans[1]["geometry"]["pivot"])

    def test_tall_objects_get_a_supported_wide_shot(self):
        image = upload(parcel(186,360))
        _,speech = fixture()
        (shots,cuts),angles,_ = arrange([image],"kitchen","Bình nước mới",speech,
                                      (720,1280),options(product_interaction="demonstrate"))
        self.assertNotIn("palm",angles)
        self.assertIn("table",angles)
        self.assertIn("pickup",angles)
        self.assertEqual(next(s.grasp["kind"] for s in shots if s.grasp),"bottle")
        track = Choreography(speech,(shots,cuts),Performance(speech))
        cue = next(e for e in track.events if e.get("intent")=="look_to_grip")
        self.assertAlmostEqual(cue["head"]-cue["eye"],.13,places=2)
        self.assertLess(cue["head"],cue["at"])
        self.assertGreater(track.gaze[round(30*(cue["at"]-.12)),1],2.)

    def test_front_and_crop_share_head_shoulders_and_fingertip(self):
        _,speech = fixture()
        plan,angles,_ = arrange([upload(tee())],"top","Áo thun",speech,(720,1280),
                                options(product_interaction="demonstrate"))
        cue = Choreography(speech,plan,Performance(speech))
        collar = next(e for e in cue.events if e.get("intent")=="look_to_collar")
        self.assertLess(collar["eye"],collar["head"])
        self.assertLess(collar["head"],collar["at"])
        expr,follow = motion_tracks(plan[0],speech,"friendly",cue)
        self.assertIsNotNone(follow)
        self.assertGreater(np.ptp(follow.outputs[:,0]),1.e-4)
        cam = Camera((360,640))
        self.addCleanup(cam.close)
        cam.follow = follow
        shot = plan[0][angles.index("adjust")]
        self.assertTrue(shot.coordinated_wear)
        cam.load(shot,Action(3.,5.,.3,.35))
        cam.draw(.35,1,4.,(.5,.16),expr[120])
        for uniform in ("chest","cervical","lag","turn","camera","posture"):
            np.testing.assert_allclose(cam.program[uniform].value,cam.arm.prog[uniform].value)
        self.assertAlmostEqual(cam.arm.prog["beat"].value,1.)
        cam.load(replace(shot,direction=None))
        self.assertFalse(cam.program["coordinatedWear"].value)
        self.assertFalse(cam.program["splitActor"].value)

    def test_stationary_room_survives_a_head_turn(self):
        stats = room_motion()
        self.assertGreater(stats["moving_body"],.4)
        self.assertGreater(stats["combined_background"],.25)
        self.assertLess(stats["separated_background"],stats["combined_background"]*.10)


def room_motion():
    # Freeze the lens and all inputs except actor pose. Exclude 30 logical
    # pixels around the silhouette to avoid counting normal occlusion.
    with Image.open(Path(__file__).parent/"static"/"linh.png") as f:
        shot = replace(wearer(f.convert("RGB"),"top",""),direction=options())
    cam = Camera((360,640))
    try:
        cam.load(shot)
        matte = Image.frombytes("RGBA",cam.size,cam.room.read()).getchannel("A")
        safe = np.asarray(matte.filter(ImageFilter.MaxFilter(31))) < 2
        safe[370:] = False
        if safe.sum() < 4000:
            raise ValueError("Not enough exposed background")
        body = np.asarray(matte) > 245
        def render(sign, split):
            cam.fbo.use()
            cam.fbo.clear()
            p = cam.program
            drive(p,0.,0.,0,(.3,.1),Expression(),None,1,Action(2.,3.,.3,.3))
            p["camera"] = (0.,0.,0.)
            p["turn"] = (.07*sign,.135*sign,.064*sign)
            p["chest"] = (.025*sign,.022*sign,.016*sign)
            p["cervical"] = (-.032*sign,.053*sign,.032*sign)
            p["splitActor"] = split
            cam.mesh.render()
            raw = cam.fbo.read(components=3,alignment=1)
            return np.frombuffer(raw,np.uint8).reshape(640,360,3)[::-1].astype(float)
        both = abs(render(-1,False)-render(1,False))
        layers = abs(render(-1,True)-render(1,True))
        return dict(background_pixels=int(safe.sum()),combined_background=float(both[safe].mean()),
                    separated_background=float(layers[safe].mean()),
                    moving_body=float(layers[body].mean()))
    finally:
        cam.close()
