"""One-time local calibration. Run with the MediaPipe .task model and studio ONNX weights."""
from pathlib import Path
import sys
from PIL import Image
import numpy as np

from build_head import fit
from motion import Shot
from expressions import Face, portrait_input, register_portrait, POSES

def prepare(model):
    import mediapipe as mp
    target = Path(__file__).parent/"assets"
    plate = Image.open(target/"minh.png").convert("RGB")
    actor = Shot(plate,(491,485,114,-.071),(481,345,125,-.078),11,portrait="minh")
    data = dict(mouth=actor.mouth,eyes=actor.eyes)
    v = mp.tasks.vision
    cfg = v.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=model))
    with v.FaceLandmarker.create_from_options(cfg) as net:
        data["minh"],data["minh_pivot"] = fit(net,actor,mp)
    neutral = portrait_input(actor)
    model = Face(neutral)
    frames = [neutral]
    for params in POSES[1:]:
        frames.append(model.generate(**params))
        print(params,flush=True)
    register_portrait(data,actor,frames)
    np.savez_compressed(target/"minh_face.npz",**data)

if __name__=="__main__":
    prepare(sys.argv[1])
