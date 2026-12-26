"""Exercise actual filter graphs without weights, networking or a GPU."""
from pathlib import Path
import subprocess
import unittest
import numpy as np
from pilot import draft


def fixture(count, target, used=None, mode=None, pattern="moving"):
    used = used or count
    if pattern == "moving":
        src = "testsrc2=s=160x288:r=16"
    else:
        src = "color=black:s=160x288:r=16"
        if pattern in ("fast", "occluded"):
            src += ",drawbox=x=15:y=60:w=18:h=80:color=white:t=fill,scroll=horizontal=.08"
            if pattern == "occluded":
                src += ",drawbox=x=70:y=0:w=40:h=288:color=gray:t=fill"
        elif pattern == "tail":
            src += f",drawbox=enable='gte(n,{used})':color=white:t=fill"
    args = {} if mode is None else {"methods": [mode]}
    chain = draft.graph([(Path("fixture"),used,(160,288),0,count)], [0,target], **args)
    part = chain.split(",scale=")[0].replace("[0:v]","")
    raw = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                                   f"{src},trim=end_frame={count}","-vf",part,
                                   "-fps_mode","passthrough","-pix_fmt","gray","-f","rawvideo","-"],timeout=35)
    return np.frombuffer(raw,np.uint8).reshape(-1,288,160).astype(float)


def repeats(frames):
    return int((np.abs(np.diff(frames,axis=0)).mean(axis=(1,2)) < .40).sum())


class LegacyTest(unittest.TestCase):
    def test_source_schedule(self):
        frames = fixture(65,120)
        self.assertEqual(len(frames),120)
        self.assertEqual(repeats(frames),55)
        self.assertEqual(len(fixture(57,103,40)),103)
        self.assertEqual(fixture(57,103,40,pattern="tail").max(),0)
        self.assertEqual(repeats(fixture(65,120,pattern="still")),119)
        for pattern in ("fast","occluded"):
            self.assertEqual(len(fixture(65,120,pattern=pattern)),120)
        self.assertEqual(repeats(fixture(65,65)),0)

    def test_rate_and_trim(self):
        from pilot.retime import choose
        self.assertEqual(choose("auto",65,120,120,3,False)[0],"fps")
        self.assertEqual(choose("auto",65,65,120,0,True)[0],"fps")
        self.assertEqual(choose("auto",65,65,65,4,True)[0],"fps")
        self.assertEqual(choose("auto",65,65,120,2,True)[0],"mci")
        with self.assertRaises(RuntimeError):
            choose("mci",65,65,120,1,False)
        moving=fixture(65,120,mode="mci")
        self.assertEqual(len(moving),120)
        self.assertLessEqual(repeats(moving),27)
        self.assertEqual(fixture(57,103,40,"mci","tail").max(),0)
        for pattern in ("fast","occluded"):
            frames=fixture(65,120,mode="mci",pattern=pattern)
            self.assertEqual(len(frames),120)
            self.assertGreater(abs(frames[-1]-frames[-3]).mean(),1)
            if pattern=="occluded":
                self.assertLess(frames[:,:,80:97].std(),1)

    def test_caption_alignment(self):
        for n in range(1,2000):
            t=draft.display_time(n/30)
            self.assertTrue((n-1)/30<t<=n/30)
