"""Chat commands exercised against the real scene compiler and camera checks."""
import os
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import directed
import filming
import wardrobe
from choreography import Choreography
from everyday import Reach
from movie import shot_plan
from presenter import Performance
from test_direction import fixture, options
from test_garment_fit import tee
from test_wardrobe import upload


def command(*actions, deny=(), scene=None):
    return dict(actions=list(actions), negative_constraints=list(deny),
                product_id="d"*32, scene_actions=scene or {}, sound_effects=True)


def compile_shots(speech, plan, director):
    src, cuts = plan
    shots = [directed.tag(s, i, director) for i,s in enumerate(src)]
    plan = shots, cuts
    cues = Choreography(speech, plan, Performance(speech))
    warnings = []
    rows = directed.storyboard(plan, speech, "friendly", False, director, cues, warnings)
    return shots, rows, warnings


class ChatScenes(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LINH_ACTIONS="3", LINH_BODY_MODEL="balanced"))

    def test_screen_point_compiles_only_on_confirmed_front(self):
        image, voice = fixture()
        d = command("point", "observe", "grip")
        config, _ = directed.configure(dict(options(), director=d), "tech", "Điện thoại", False)
        with patch("phone_cues.side", return_value="front"):
            plan, _, _ = filming.arrange([image], "tech", "Điện thoại", voice, (720,1280), config)
        shots, rows, notes = compile_shots(voice, plan, d)
        self.assertTrue(all(r["product_interaction"]=="grip" for r in rows))
        self.assertTrue(all(r["support_after"]=="right" for r in rows))
        self.assertIn("observe", rows[0]["action_times"])
        index = next(i for i,r in enumerate(rows) if "point" in r["hand_actions"])
        self.assertEqual(shots[index].grasp["event"]["vector"], [0,0])
        self.assertEqual(rows[index]["sound_cue"],"screen_touch")
        self.assertFalse(notes)
        with patch("phone_cues.side",return_value="back"):
            plan, _, warnings = filming.arrange([image], "tech", "Điện thoại", voice, (720,1280), config)
        self.assertTrue(any("màn hình" in w for w in warnings))
        self.assertFalse(any((s.grasp or {}).get("event") for s in plan[0]))

    def test_negation_beats_positive_words_and_large_objects_never_lift(self):
        image, voice = fixture()  # includes 'Mình cầm lên'
        d = command("grip", deny=["grip"])
        config, _ = directed.configure(dict(options(product_interaction="hold"),director=d),
                                       "tech", "Điện thoại", False)
        self.assertEqual(config["interaction"],"none")
        plan, _, _ = filming.arrange([image], "tech", "Điện thoại", voice, (720,1280), config)
        shots, rows, _ = compile_shots(voice, plan, d)
        self.assertFalse(any(s.grasp or s.pickup for s in shots))
        self.assertFalse(any(r["sound_cue"] for r in rows))
        for title, group in [("Tủ lạnh", "appliance"),("Ghế dài", "furniture")]:
            opts, _ = directed.configure(dict(options(),director=command("lift")),group,title,False)
            self.assertEqual(opts["interaction"],"none")
        with self.assertRaises(ValueError):
            directed.configure(dict(options(),director=command("wear")),"tech","Điện thoại",True)

    def test_targeted_collar_and_product_lock(self):
        _, voice = fixture()
        d = command("wear", scene={"3":["collar"]}, deny=["turn"])
        opt, _ = directed.configure(dict(options(),director=d), "top", "Áo thun", True)
        plan, labels, _ = wardrobe.arrange([upload(tee())],"top",voice,opt)
        self.assertEqual(labels[2],"adjust")
        shots, rows, _ = compile_shots(voice, plan, d)
        wardrobe.validate(shots, "top")
        self.assertTrue(all(r["product_interaction"]=="wear" for r in rows))
        self.assertEqual(rows[2]["hand_actions"],["collar"])
        self.assertNotIn("turn",[r["body_pose"] for r in rows])
        shots[2].direction["product_id"]="e"*32
        with self.assertRaisesRegex(ValueError,"không khớp"):
            directed.storyboard((shots, plan[1]), voice, "friendly", False, d, None, [])

    def test_minh_uses_same_reach_for_metadata_and_playback(self):
        import everyday
        image, voice = fixture()
        shots, _ = everyday.review([image],(720,1280))
        shots, cuts = shot_plan(shots, voice, None)
        for d, expect in ((command("point"),True), (command("none"),False)):
            marked = [directed.tag(s,i,d) for i,s in enumerate(shots)]
            rows = directed.storyboard((marked,cuts),voice,"friendly",True,d,None,[])
            reach = directed.minh_reach(marked[0], Reach(0.,1.,False), 0., cuts[1], 0)
            self.assertEqual(reach.intent, expect)
            self.assertEqual("point" in rows[0]["hand_actions"],expect)

    def test_foley_at_contact_only_with_ducking(self):
        _, voice = fixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"voice.wav"
            def compare(level):
                voice.samples[:] = level
                voice.save(path)
                with wave.open(str(path),"rb") as f:
                    x = np.frombuffer(f.readframes(f.getnframes()),"<i2")
                directed.add_contacts(path,voice,[dict(sound_cue="set_down",sound_time=3.,
                    scene_id=2,end_time=4.)])
                with wave.open(str(path),"rb") as f:
                    y = np.frombuffer(f.readframes(f.getnframes()),"<i2")
                np.testing.assert_array_equal(x[:3*voice.rate],y[:3*voice.rate])
                np.testing.assert_array_equal(x[4*voice.rate:],y[4*voice.rate:])
                return abs(x-y).max()
            loud = compare(.18)
            self.assertGreater(loud,0)
            self.assertGreater(compare(.004),loud)

    def test_spoken_actions_cannot_override_negative_controls(self):
        image, voice = fixture()
        for op, line in (("transfer","Đổi tay"), ("ear","Đưa điện thoại lên tai"),
                         ("swipe","Vuốt màn hình sang trái")):
            voice.words = [(4.,4.9,line)]
            d = command("grip", deny=[op])
            self.assertEqual(directed.phone_request(d,voice,voice.cuts),("",0.))
        d = command("wear", deny=["touch","collar"])
        voice.words = [(4.,4.9,"Chạm lên cổ áo")]
        opt, _ = directed.configure(dict(options(),director=d), "top", "Áo thun", True)
        plan, labels, _ = wardrobe.arrange([upload(tee())],"top",voice,opt)
        self.assertNotIn("adjust",labels)
        self.assertTrue(all(not s.interaction for s in plan[0]))
        self.assertEqual(wardrobe.validate(plan[0],"top")["shots"],len(labels))
        d = command("none")
        opt, try_on = directed.configure(dict(options(),director=d),"top","Áo thun",True)
        self.assertFalse(try_on)
        self.assertEqual(opt["interaction"],"none")

    def test_deny_invalidates_conflicting_stored_action(self):
        image, voice = fixture()
        d = command("grip", "transfer")
        opt, _ = directed.configure(dict(options(),director=d),"tech","Điện thoại",False)
        plan, _, _ = filming.arrange([image],"tech","Điện thoại",voice,(720,1280),opt)
        shots, rows, _ = compile_shots(voice,plan,d)
        self.assertEqual(rows[0]["support_after"],"right")
        self.assertEqual(rows[-1]["support_after"],"left")
        self.assertEqual(sum("transfer" in row["hand_actions"] for row in rows),1)
        with self.assertRaisesRegex(ValueError,"bị cấm"):
            directed.storyboard((shots,plan[1]),voice,"friendly",False,
                                command("grip",deny=["transfer"]),None,[])
