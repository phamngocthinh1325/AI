"""30 Hz sleeve motion from head orientation and two normalized hand heights.

The model estimates changes in upper-arm elevation, NOT cloth physics. A small
retargeting range keeps the shirt attached to the underlying studio portrait.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

import numpy as np

from coupling import OFFSETS, features

MODEL = Path(__file__).with_name("assets") / "drape.npz"
DIGEST = "666309540d38f6ef08b8ec3bdad1fe0d14d55e2ef2f70e6f6b9fcbfeaa7f3bf7"
LIMIT = .06
GAIN = .16


@lru_cache(maxsize=1)
def weights():
    try:
        with MODEL.open("rb") as f:
            data = f.read(16384)
        if len(data) >= 16384 or sha256(data).hexdigest() != DIGEST:
            raise ValueError("checksum")
        with np.load(BytesIO(data), allow_pickle=False) as z:
            matrix = z["matrix"]
        if matrix.shape != (5 * len(OFFSETS), 2) or not np.isfinite(matrix).all():
            raise ValueError("shape")
        matrix.setflags(write=False)
        return matrix
    except (OSError, KeyError, ValueError) as exc:
        raise RuntimeError("Thiếu hoặc sai trọng số assets/drape.npz. "
                           "Hãy khôi phục tệp để dùng chế độ mặc thử.") from exc


def retarget(angles):
    """Soft-limit elevation and map anatomical sides to a front-facing image."""
    return LIMIT * np.tanh(angles[:, ::-1] * (GAIN / LIMIT))


def selected():
    # The learned candidate beat a fixed sleeve but not the direct wrist
    # baseline on held-out angle MAE. Keep it opt-in for visual comparisons.
    return "ridge" if os.environ.get("LINH_DRAPE_MODEL") == "ridge" else "direct"


def predict(inputs):
    """Nx5 (turn xyz, anatomical L/R wrist lift) -> Nx2 image L/R radians, up positive."""
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 2 or x.shape[1] != 5 or not np.isfinite(x).all():
        raise ValueError("Cần chuỗi chuyển động 30 Hz gồm 5 kênh hữu hạn.")
    angles = features(x) @ weights() if selected() == "ridge" else x[:, 3:]
    return retarget(angles)