"""Detect explicit phone actions on the speech clock and screen an actual view.

Only used at shot planning time. CLIP compares the provided image with fixed
text embeddings. A confident result is evidence, not a guarantee about a side.
"""
from functools import lru_cache
import re
import unicodedata

import numpy as np
from PIL import Image


# Keep the vocabulary narrow. Words like "tay", "nghe" and "gọi điện"
# alone must never start an action or override a manual interaction policy.
_DEVICE = r"(?:(?:chiec |cai )?(?:dien thoai|may|smartphone|iphone)(?: nay| do)? )?"
_SLOW = r"(?:(?:nhe|tu tu|thu|nhanh) )?"
_ACTION = re.compile(
    rf"(?P<swipe>\bvuot {_SLOW}(?:(?:tren |qua )?man hinh|len|xuong|ngang|doc|"
    r"(?:sang |qua )?(?:trai|phai)|tu (?:duoi len|tren xuong|trai sang phai|phai sang trai))\b)"
    rf"|(?P<transfer>\b(?:doi tay|chuyen tay|sang tay kia|(?:doi|chuyen|dua) {_DEVICE}"
    r"(?:tu tay (?:nay|trai|phai) )?(?:sang|qua) tay(?: kia| trai| phai)?)\b)"
    rf"|(?P<ear>\b(?:ap|dua|nang|dat) {_SLOW}{_DEVICE}(?:len |vao |gan |sat |lai gan |len sat |len gan )(?:ben )?tai\b)"
)
_NEGATIVE = re.compile(r"\b(?:khong|dung|tranh|chua|chang|khoi|camlenh)\b")
_LABELS = (
    "smartphone front view showing a touchscreen", "smartphone back view with camera lenses",
    "mobile phone showing apps and time on screen", "rear of a cellphone",
    "smartphone display screen", "smartphone back cover with cameras",
)


def _clauses(entries):
    """Keep word timestamps, estimating them only for caption-only sources."""
    tokens, starts = [], []
    last_end = None
    for a, b, text in entries:
        parts = text.split()
        if not parts:
            continue
        if starts and a-last_end > .55:
            yield tokens, starts
            tokens, starts = [], []
        last_end = b
        for i, part in enumerate(parts):
            raw = unicodedata.normalize("NFC", part.casefold())
            # Distinguish “đừng” (do not) from “dùng” (use).
            raw = raw.replace("dùng", "use").replace("cấm", "camlenh")
            folded = unicodedata.normalize("NFKD", raw.replace("đ", "d"))
            word = "".join(c for c in folded if c.isalnum())
            if word:
                tokens.append(word)
                starts.append(float(a + (b-a)*i/len(parts)))
            if tokens and re.search(r"[.,;:!?…]", part):
                yield tokens, starts
                tokens, starts = [], []
    if tokens:
        yield tokens, starts


def request(speech):
    """Return the first explicit action and verb onset, or ('', 0.0)."""
    entries = getattr(speech, "words", None) or getattr(speech, "captions", ())
    for tokens, starts in _clauses(entries):
        clause = " ".join(tokens)
        for match in _ACTION.finditer(clause):
            index = clause.count(" ", 0, match.start())
            prefix = tokens[max(0, index-5):index]
            if _NEGATIVE.search(" ".join(prefix)):
                continue
            return match.lastgroup, starts[index]
    return "", 0.


def instruction(speech, at):
    """Isolate the direction attached to this verb, even in caption-only mode."""
    entries = getattr(speech, "words", None) or getattr(speech, "captions", ())
    for tokens, starts in _clauses(entries):
        if at in starts:
            i = starts.index(at)
            return " ".join(tokens[i:i+12])
    return ""


def axis(speech, at):
    phrase = instruction(speech, at)
    if "xuong" in phrase:
        return [0, 1]
    if "len" in phrase:
        return [0, -1]
    if "sang trai" in phrase or ("trai" in phrase and "sang phai" not in phrase):
        return [-1, 0]
    if "phai" in phrase or "ngang" in phrase:
        return [1, 0]
    return [0, -1]


@lru_cache(maxsize=1)
def _text_features():
    from products import MODELS, Recognizer, Tokenizer, session
    tokenizer = Tokenizer.from_file(str(MODELS/"tokenizer.json"))
    tokenizer.enable_padding(pad_id=49407)
    return Recognizer.encode(session("text.onnx"), tokenizer, _LABELS)


def side(piece):
    """Classify one isolated portrait view. Ambiguity disables side-specific actions."""
    if not isinstance(piece, Image.Image) or min(piece.size) < 100 or piece.width >= piece.height:
        return "unknown"
    try:
        from products import recognizer
        from resources import check_ram
        check_ram()
        if piece.mode == "RGBA":
            if piece.getchannel("A").getextrema()[1] < 170:
                return "unknown"
            image = Image.new("RGB", piece.size, "white")
            image.paste(piece, mask=piece.getchannel("A"))
        else:
            image = piece.convert("RGB")
        # Never average photos across views. Keep only fixed text in cache.
        scores = (_text_features() @ recognizer().features([image])).reshape(-1, 2)
    except Exception:
        # Missing model files, optional native runtimes or resource guards.
        # Nothing here should prevent the ordinary supported grip.
        return "unknown"
    front, back = scores.mean(axis=0)
    if (not np.isfinite(scores).all() or max(front, back) < .27
            or abs(front-back) < .012):
        return "unknown"
    return "front" if front > back else "back"
