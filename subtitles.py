"""Timed ASS with a fixed safe area and measured Vietnamese word widths."""
from functools import lru_cache
from pathlib import Path
import os

from PIL import ImageFont

WIDTH, HEIGHT = 1080, 1920
MAX_WIDTH = 820


@lru_cache(maxsize=40)
def font(size):
    directory = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"
    return ImageFont.truetype(str(directory/"segoeuib.ttf"),size)


def layout(words, limit=MAX_WIDTH):
    """Choose a balanced two-line split by advance in pixels, not characters."""
    for size in range(74,21,-2):
        face = font(size)
        width = lambda a,b: face.getlength(" ".join(words[a:b]))
        if width(0,len(words)) <= limit:
            return size, -1
        pairs = [(width(0,i),width(i,len(words)),i) for i in range(1,len(words))]
        viable = [(abs(a-b),i) for a,b,i in pairs if max(a,b)<=MAX_WIDTH]
        if viable:
            return size, min(viable)[1]
    raise ValueError("Có từ quá dài để hiển thị. Hãy tách từ trong lời đọc.")


def stamp(t):
    seconds, cs = divmod(round(t*100),100)
    return f"{seconds//3600}:{seconds//60%60:02}:{seconds%60:02}.{cs:02}"


def escape(word):
    return word.replace("\\","\\\u200b").replace("{",r"\{").replace("}",r"\}")


def write_captions(path, cues, floor=False, *, words=(), highlight=True):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Segoe UI,64,&H00FFFFFF,&H00FFFFFF,&H00180F16,&H800F0B0E,-1,0,0,0,100,100,0,0,1,4,2,2,96,144,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    offset = 0
    with path.open("w", encoding="utf-8") as out:
        out.write(header)
        for start, stop, text in cues:
            tokens = text.split()
            upper = floor and start<floor
            size,split = layout(tokens,490 if upper else MAX_WIDTH)
            place = r"{\an8\pos(690,202)}" if upper else ""
            spans = words[offset:offset+len(tokens)]
            offset += len(tokens)
            if not highlight or not spans:
                spans = [(start,stop,None)]
            for k,(a,b,current) in enumerate(spans):
                if stamp(a)==stamp(b):
                    continue
                parts = []
                for j,word in enumerate(tokens):
                    if j:
                        parts.append(r"\N" if j==split else " ")
                    token = escape(word)
                    if current and j==k:
                        token = r"{\1c&H54E6FF&}"+token+r"{\1c&HFFFFFF&}"
                    parts.append(token)
                literal = place+r"{\fs"+str(size)+"}"+"".join(parts)
                out.write(f"Dialogue: 0,{stamp(a)},{stamp(b)},Default,,0,0,0,,{literal}\n")
