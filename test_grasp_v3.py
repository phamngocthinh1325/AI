"""Contact regression using the true 720x1280 GL passes, no desktop capture."""
from dataclasses import replace
from pathlib import Path
import json
import unittest

import numpy as np
from PIL import Image, ImageDraw

from pickup import Pickup, geometry, plan_grasp, pose, shot_for
from scenes import Camera
from test_pickup import CASES, silhouette


def _sample(buffer, transform, u, v, components):
    """Reproject normalized object samples into the true GL buffers."""
    x, y, w, h, pivot, yaw, roll = transform[:7]
    lx, ly = w*(u-.5), h*(v-pivot)
    d = 1.-lx*np.sin(yaw)/2100.
    xi = (x+(np.cos(roll)*lx*np.cos(yaw)-np.sin(roll)*ly)/d).astype(int)
    yi = (y+(np.sin(roll)*lx*np.cos(yaw)+np.cos(roll)*ly)/d).astype(int)
    x0, xf = xi.min(), xi.max()
    y0, yf = yi.min(), yi.max()
    rect = (int(x0), int(1279-yf), int(xf-x0+1), int(yf-y0+1))
    raw = buffer.read(viewport=rect, components=components, alignment=1)
    frame = np.frombuffer(raw, np.uint8).reshape(rect[3],rect[2],components)
    return frame[yf-yi,xi-x0].astype(float)


class GraspPlanning(unittest.TestCase):
    def test_unsupported_shapes(self):
        for piece,kind in [(None,"phone"),(silhouette("case"),"phone"),
                           (Image.new("RGBA",(310,415),"blue"),"handle"),
                           (silhouette("phone"),"unknown")]:
            rejected=plan_grasp(piece,kind)
            self.assertFalse(rejected["accepted"])
            self.assertTrue(rejected["reason"])
        detached=silhouette("phone")
        ImageDraw.Draw(detached).rectangle((0,84,225,94),fill=(0,0,0,0))
        # A single centred cross-section alone would accept both pieces.
        self.assertTrue(geometry(detached,"phone"))
        self.assertFalse(plan_grasp(detached,"phone")["accepted"])
        with self.assertRaises(ValueError):
            plan_grasp(silhouette("phone"),"phone","extreme")

    def test_contact_constraints_and_json(self):
        for kind in CASES:
            piece=silhouette(kind)
            geo=geometry(piece,kind)
            amplitude=[]
            for mode in ("low","natural","expressive"):
                with self.subTest(kind=kind,mode=mode):
                    data=plan_grasp(piece,kind,mode)
                    self.assertTrue(data["accepted"],data["reason"])
                    self.assertEqual(data,json.loads(json.dumps(data,allow_nan=False)))
                    self.assertTrue((np.diff(list(data["phases"].values()))>0).all())
                    poses=np.array([pose(kind,geo,t,data) for t in np.linspace(0,1,201)])
                    self.assertEqual(poses.shape,(201,17))
                    self.assertTrue(np.isfinite(poses).all())
                    self.assertGreater(np.ptp(poses[:,13:],axis=0).min(),.01)
                    np.testing.assert_allclose(poses[:,2]/poses[:,3],geo[0]/geo[1])
                    np.testing.assert_allclose(poses[0,:8],poses[-1,:8])
                    active=poses[poses[:,12]>0]
                    np.testing.assert_allclose(active[:,8:10],0.,atol=1e-7)
                    np.testing.assert_allclose(active[:,11],1.)
                    self.assertTrue((poses[poses[:,11]<.999,12]==0).all())
                    amplitude.append(poses[:,5].max())
                    # Plateau, takeoff and landing must be position-continuous.
                    for t in data["phases"].values():
                        left,mid,right=np.array([pose(kind,geo,q,data) for q in (t-1e-5,t,t+1e-5)])
                        self.assertLess(abs(left+right-2*mid).max(),.0002)
                    reduced=pose(kind,geo,.54,dict(data,hold_only=True))
                    self.assertLess(abs(reduced[5]),amplitude[-1]*.25)
                    self.assertEqual(reduced[12],1.)
            self.assertTrue((np.diff(amplitude)>0).all())

    def test_opposition_gl(self):
        cam=Camera((720,1280))
        self.addCleanup(cam.close)
        for kind in CASES:
            with self.subTest(kind=kind):
                piece=silhouette(kind)
                shot=replace(shot_for(piece,kind),grasp=plan_grasp(piece,kind,"expressive"))
                cam.load(shot)
                item=Pickup(cam,shot)
                count=0
                for t in np.linspace(0.,1.,41):
                    area,front,rear,visible,lift=item.draw(float(t))
                    self.assertGreater(visible,.6)
                    self.assertGreater(area,26)
                    if lift>.001:
                        self.assertGreater(min(front,rear),2.)
                        count+=1
                self.assertGreater(count,15)

    def test_mint_gap_and_mark_gl(self):
        cam=Camera((720,1280))
        self.addCleanup(cam.close)
        with Image.open(Path(__file__).parent/"assets"/"mint.png") as source:
            mint=source.convert("RGBA")
        mark_y, mark_x=np.mgrid[385:415,181:276]
        edge_y, edge_x=np.mgrid[0:86,-8:-1]
        stats=[]
        # Alpha presence just outside the left edge is a screen-space gap
        # indicator. It does not certify anatomy, collision or physical grip.
        for plan in (None, plan_grasp(mint,"phone")):
            shot=replace(shot_for(mint,"phone"),grasp=plan)
            cam.load(shot)
            item=Pickup(cam,shot)
            gaps=[]
            visible=[]
            for i in range(145):
                t=i/145.
                area,front,rear,fraction,lift=item.draw(t)
                tr=pose("phone",item.geo,t,plan)
                if plan:
                    # Projected text and its border should retain dark ink
                    # and contain no warm skin pixels on this green fixture.
                    rgb=_sample(cam.fbo,tr,mark_x/mint.width,mark_y/mint.height,3)
                    self.assertFalse((rgb[:,:,0]>rgb[:,:,2]+5).any())
                    self.assertGreater((rgb.mean(2)<147).mean(),.20)
                if lift>.001:
                    skin=_sample(item.rig.buffer,tr,edge_x/tr[2],.39+.16*edge_y/86.,4)
                    gaps.append(float((skin[:,:,3]<128).mean()))
                    visible.append(fraction)
            self.assertGreater(len(gaps),60)
            self.assertGreater(min(visible),.89)
            stats.append(float(np.mean(gaps)))
        self.assertLess(stats[1],.05)
        self.assertLess(stats[1],stats[0]*.25)


if __name__=="__main__":
    unittest.main()
