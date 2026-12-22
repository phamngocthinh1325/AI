"""Expand measurable product facts for speech while preserving display tokens."""
import re

_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
_UNITS = {
    "đ": "đồng", "₫": "đồng", "vnd": "đồng", "vnđ": "đồng",
    "kg": "ki lô gam", "g": "gam", "mg": "mi li gam", "ml": "mi li lít",
    "l": "lít", "mm": "mi li mét", "cm": "xen ti mét", "m": "mét",
    "km": "ki lô mét", "gb": "ghi ga bai", "tb": "tê ra bai", "mb": "mê ga bai",
    "mah": "mi li am pe giờ", "hz": "héc", "khz": "ki lô héc", "ghz": "ghi ga héc",
    "w": "oát", "kw": "ki lô oát", "v": "vôn", "%": "phần trăm", "°c": "độ xê",
}
_NAMES = {"iphone": "ai phôn", "ipad": "ai pát", "usb": "u ét bê",
          "usb-c": "u ét bê xê", "bluetooth": "blu tút", "wi-fi": "quai phai",
          "wifi": "quai phai"}
_NUMBER = re.compile(r"([0-9]+(?:[.,][0-9]+)*)([a-zA-ZđĐ₫%°]*)")


def integer(text):
    if len(text) > 12 or (len(text) > 1 and text.startswith("0")):
        return " ".join(_DIGITS[int(c)] for c in text)
    value = int(text)
    if not value:
        return _DIGITS[0]
    parts = []
    for index, unit in ((3, "tỷ"), (2, "triệu"), (1, "nghìn"), (0, "")):
        group = value // (1000**index) % 1000
        if not group:
            continue
        h, rest = divmod(group, 100)
        t, n = divmod(rest, 10)
        if h or parts:
            parts.extend((_DIGITS[h], "trăm"))
            if not t and n:
                parts.append("lẻ")
        if t == 1:
            parts.append("mười")
        elif t:
            parts.extend((_DIGITS[t], "mươi"))
        if n:
            parts.append("mốt" if n == 1 and t > 1 else "lăm" if n == 5 and t else _DIGITS[n])
        if unit:
            parts.append(unit)
    return " ".join(parts)


def number(raw, unit):
    # Vietnamese prices commonly use dots. Keep ambiguous version strings
    # intact instead of turning model codes into thousands.
    if re.fullmatch(r"[1-9][0-9]{0,2}(?:\.[0-9]{3})+(?:,[0-9]+)?", raw):
        raw = raw.replace(".", "")
    elif unit in ("đ", "₫", "vnd", "vnđ") and re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3})+", raw):
        raw = raw.replace(",", "")
    parts = re.split("[.,]", raw)
    if len(parts) > 2:
        return raw
    result = integer(parts[0])
    if len(parts) == 2:
        result += " phẩy " + " ".join(_DIGITS[int(d)] for d in parts[1])
    return result


def pronunciation(line):
    """Return one spoken phrase per original whitespace-delimited token."""
    tokens = re.sub(r"[\[\]{}<>]", "", line).split()
    result = []
    after_number = False
    for i, token in enumerate(tokens):
        core = token.rstrip(".,!?:…")
        suffix = token[len(core):]
        key = core.casefold()
        match = _NUMBER.fullmatch(core)
        spoken = _NAMES.get(key, core)
        if match and not re.fullmatch(r"[1-9]G", core):
            raw, unit = match.groups()
            unit = unit.casefold()
            if not unit or unit in _UNITS:
                following = tokens[i+1].rstrip(".,!?").casefold() if i+1 < len(tokens) else ""
                spoken = number(raw, unit or following)
                if unit:
                    spoken += " " + _UNITS[unit]
        elif after_number and key in _UNITS:
            spoken = _UNITS[key]
        after_number = bool(match and not match[2])
        result.append(spoken + suffix)
    return result
