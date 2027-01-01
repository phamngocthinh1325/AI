"""Small Motion 3 timing correction for normalized flat-object reaches."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import phone_reach as phone

ASSET=Path(__file__).with_name("assets")/"phone_timing.npz"
DIGEST="0c0723a9bd2f5e063ae032e7a9e38db8619eb897aa6e360b88a4e76afa6a19e9"


@lru_cache(maxsize=1)
def correction():
    try:
        with ASSET.open("rb") as stream:
            raw=stream.read(4096)
        if len(raw)==4096 or sha256(raw).hexdigest()!=DIGEST:
            raise ValueError("Checksum")
        with np.load(BytesIO(raw),allow_pickle=False) as pack:
            delta=pack["delta"]
        if (delta.shape!=(61,2) or not np.isfinite(delta).all()
                or delta[:3].any() or delta[-3:].any() or delta[15:-15].any()):
            raise ValueError("Shape or endpoints")
        delta.flags.writeable=False
        return delta
    except (KeyError,ValueError,OSError) as exc:
        raise ValueError("Thiếu hoặc sai trọng số tiếp cận điện thoại phone_timing.npz.") from exc


def progress(t):
    """Use the original Motion 2 contact and all four original aperture channels."""
    t=float(t)
    base=phone.phase(t,fingers=True,motion=True)
    if t<=0. or t>=1.:
        return base
    dp,dw=phone.basis(t)@correction()
    return (base[0]+float(dp),base[1]+float(dw),*base[2:])