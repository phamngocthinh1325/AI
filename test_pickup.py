"""Exercise object selection, rigid attachment and real GL hand occlusion."""
import unittest

import numpy as np
from PIL import Image, ImageDraw

from pickup import Pickup, category, geometry, pose, shot_for
from scenes import Camera


CASES = {
    "phone": ("tech", "Điện thoại Mint", (226, 454)),
    "watch": ("accessory", "Đồng hồ đeo tay", (230, 472)),
    "beauty": ("beauty", "Serum", (192, 390)),
    "case": ("tech", "Hộp sạc", (312, 246)),
    "handle": ("bag", "Túi xách", (360, 400)),
}


def silhouette(kind):
    piece = Image.new("RGBA", CASES[kind][2])
    draw = ImageDraw.Draw(piece)
    w, h = piece.size
    green = (7, 247, 14, 255)
    if kind == "watch":
        draw.rectangle((62, 0, 167, h - 1), fill=green)
        draw.ellipse((0, 121, w - 1, 350), fill=green)
    elif kind == "beauty":
        draw.rectangle((45, 0, 146, 87), fill=green)
        draw.rounded_rectangle((0, 80, w - 1, h - 1), 34, fill=green)
    elif kind == "handle":
        draw.rounded_rectangle((80, 0, 279, 208), 56, outline=green, width=25)
        draw.rounded_rectangle((0, 150, w - 1, h - 1), 22, fill=green)
    else:
        draw.rounded_rectangle((0, 0, w - 1, h - 1), 22, fill=green)
    return piece


class PickupTests(unittest.TestCase):
    def test_categories_and_geometry(self):
        for kind, (group, title, size) in CASES.items():
            with self.subTest(kind=kind):
                self.assertEqual(category(group, title), kind)
                piece = silhouette(kind)
                w, h, pivot = geometry(piece, kind)
                self.assertAlmostEqual(w / h, size[0] / size[1])
                self.assertGreater(piece.getpixel((size[0] // 2, int(pivot * size[1])))[3], 160)
                if kind == "handle":
                    self.assertLess(pivot, .13)

    def test_reject_unsafe_handles(self):
        solid = Image.new("RGBA", CASES["handle"][2], "green")
        broken = silhouette("handle")
        ImageDraw.Draw(broken).rectangle((165, 0, 195, 54), fill=(0, 0, 0, 0))
        for label, piece in (("solid", solid), ("open", broken)):
            with self.subTest(label=label):
                self.assertIsNone(geometry(piece, "handle"))
                self.assertIsNone(shot_for(piece, "handle"))
        self.assertFalse(category("bag", "Ba lô"))
        self.assertEqual(category("bag", "Ví nhỏ"), "case")

    def test_held_pose_follows_object_until_set_down(self):
        for kind in CASES:
            with self.subTest(kind=kind):
                geo = geometry(silhouette(kind), kind)
                track = np.array([pose(kind, geo, u) for u in np.linspace(0., 1., 121)])
                self.assertTrue(np.isfinite(track).all())
                held = track[track[:, 12] > .001]
                self.assertGreater(len(held), 30)
                np.testing.assert_allclose(held[:, 8:10], 0., atol=1.e-5)
                np.testing.assert_allclose(held[:, 11], 1.)
                np.testing.assert_allclose(track[:, 2] / track[:, 3], geo[0] / geo[1])
                np.testing.assert_allclose(track[0, :8], track[-1, :8])
                self.assertGreater(track[0, 1] - held[:, 1].min(), 80.)
                self.assertGreater(held[:, 2].max(), track[0, 2])

    def test_real_gl_pickup(self):
        cam = Camera((720, 1280))
        self.addCleanup(cam.close)
        for kind in CASES:
            with self.subTest(kind=kind):
                shot = shot_for(silhouette(kind), kind)
                self.assertIsNotNone(shot)
                cam.load(shot)
                pickup = Pickup(cam, shot)
                held = 0
                for t in (0., .13, .205, .26, .28, .35, .42, .49, .55, .625, .72, .76, .80, .87, .94, 1.):
                    with self.subTest(phase=t):
                        area, front, back, visible, lift = pickup.draw(t)
                        self.assertGreaterEqual(area, 26)
                        self.assertGreaterEqual(visible, .37)
                        if lift > .001:
                            held += 1
                            self.assertGreaterEqual(min(front, back), 2.)
                        # Verify product pixels survive the final pass, independently of the diagnostic FBO.
                        pixels = np.frombuffer(cam.fbo.read(components=3), np.uint8).reshape(-1, 3)
                        r, g, b = pixels[::16].T
                        count = np.count_nonzero((g > 150) & (r < 45) & (b < 45))
                        self.assertGreater(count, area * visible * 2)
                self.assertGreaterEqual(held, 6)


if __name__ == "__main__":
    unittest.main()
