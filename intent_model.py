"""Offline short-text classification. Never authorizes job submission by itself."""
from functools import lru_cache
from pathlib import Path
from hashlib import blake2s
import re
import unicodedata

import numpy as np

LABELS = ("QUESTION", "GENERATE", "EDIT", "STATUS", "HISTORY")
PATH = Path(__file__).parent / "assets" / "intent_vi_en.npz"
DIM = 4096


def features(text):
    text = unicodedata.normalize("NFC", text.casefold())
    words = re.findall(r"[\w]+|[?]", text)[:64]
    x = np.zeros(DIM, dtype="f4")
    for i, word in enumerate(words):
        s = "^" + word + "$"
        terms = [(word, 2.), (" ".join(words[i:i+2]), 1.25)]
        if i < 2:
            terms.append(("@"+word, 1.6))
        terms.extend((s[j:j+3], .6) for j in range(len(s)-2))
        for token, value in terms:
            k = int.from_bytes(blake2s(token.encode(), digest_size=2).digest(), "little")
            index = k % DIM
            x[index] = max(x[index], value)
    return x / max(np.linalg.norm(x), 1.)


@lru_cache(maxsize=1)
def model():
    with np.load(PATH, allow_pickle=False) as data:
        weights = data["weight"]
        if (weights.shape != (DIM,len(LABELS)) or not np.isfinite(weights).all()
                or tuple(data["labels"]) != LABELS):
            raise ValueError("Trọng số phân loại hội thoại không hợp lệ.")
    weights.setflags(write=False)
    return weights


def classify(text, weights=None):
    scores = features(text) @ (model() if weights is None else weights)
    best, second = np.argsort(-scores)[:2]
    return LABELS[best], round(float(scores[best]-scores[second]), 4)
