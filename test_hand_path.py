"""Exercise the real arm shader at a moving contact and both frame edges."""
import math
import unittest

import moderngl as gl
import numpy as np

import flight
from interaction import VERTEX, texture


class WornHandPath(unittest.TestCase):
    def setUp(self):
        self.ctx = ctx = gl.create_standalone_context(require=330)
        self.addCleanup(ctx.release)
        ctx.simple_framebuffer((2,2)).use()
        self.prog = p = ctx.program(vertex_shader=VERTEX, varyings=["gl_Position"])
        mask=texture("point").getchannel("A")
        y,x=np.where(np.asarray(mask)>16)
        # Include the contact texel and sample the actual opaque hand.
        uv=np.vstack(([200,14],np.column_stack((x,y))[::13]+.5))/mask.size
        self.vao=ctx.vertex_array(p,[(ctx.buffer(uv.astype("f4").tobytes()),"2f","uv")])
        self.out=ctx.buffer(reserve=16*len(uv))
        p["point"]=True
        p["skinSize"]=mask.size
        # Use flat depth and a known lens to isolate the travel term from
        # the head and chest motion that projects the real anchor.
        self.lens=(1.87,-.11968,.32164)

    def project(self, reach, follow, anchor=(226.,332.), fitted=True, pressure=0.):
        p=self.prog
        p["coordinatedWear"]=fitted
        p["framing"]=self.lens if fitted else (0.,0.,0.)
        zoom,x,y=self.lens
        a=np.array(anchor)
        if fitted:
            a=(a-[360.,640.]-np.array([360*x,-640*y]))/zoom+[360.,640.]
        p["anchor"]=tuple(a)
        p["beat"]=reach
        p["follow"]=follow
        p["pressure"]=pressure
        self.vao.transform(self.out,mode=gl.POINTS)
        pos=np.frombuffer(self.out.read(),dtype=np.float32).reshape(-1,4)
        return (pos[:,:2]*[1.,-1.]+1.)*[360.,640.]

    def test_rest_and_hold(self):
        for x in (165.,226.,297.):
            for shift in np.linspace(-10,10,9):
                anchor=(x+shift,332.+shift)
                self.assertLess(self.project(0.,0.,anchor)[:,0].max(),0.)
                for follow in (.83,1.):
                    tip=self.project(1.,follow,anchor,pressure=.85)[0]
                    np.testing.assert_allclose(tip,anchor,atol=.001)

    def path(self,duration,reverse,fitted):
        times=np.arange(-3,math.ceil(duration*30)+4)/30
        phase=flight.progress(times/duration,duration)
        delayed=flight.progress((times-.055)/duration,duration)
        if reverse:
            phase,delayed=1.-phase,1.-delayed
        return np.stack([self.project(u,v,fitted=fitted) for u,v in zip(phase,delayed)])

    def test_lower_peak_with_same_clock_and_no_early_arm(self):
        for duration,reverse in ((.65,False),(.70,True)):
            old=self.path(duration,reverse,False)
            new=self.path(duration,reverse,True)
            for order in (1,2):
                def peak(pts):
                    return np.linalg.norm(np.diff(pts[:,0],n=order,axis=0),axis=1).max()
                self.assertLess(peak(new),.60*peak(old))
            # If the index is still clear of the frame, no other piece
            # of this arm should be visible on the left.
            self.assertLess(new[new[:,0,0]<-16.,:,0].max(),0.)
            self.assertGreater((new[:,0,0]>0.).sum(),(old[:,0,0]>0.).sum())
