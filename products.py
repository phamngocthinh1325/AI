"""Local product recognition and Vietnamese copy based on visible features."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import re
import unicodedata
from uuid import uuid4

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError
from tokenizers import Tokenizer

from prepare_models import MODELS, FILES


@dataclass(frozen=True)
class Product:
    label: str
    name: str
    group: str


# English prompts for CLIP, Vietnamese names for the presenter.
CATALOG = {
    "top": {
        "t-shirt": "áo thun", "polo shirt": "áo polo", "sweater": "áo len",
        "cardigan sweater with buttons": "áo khoác len", "hoodie": "áo có mũ",
        "button up shirt": "áo sơ mi", "women's blouse": "áo kiểu",
        "jacket": "áo khoác", "trench coat": "áo khoác dáng dài",
        "blazer": "áo khoác công sở", "denim jacket": "áo khoác bò",
        "sweatshirt": "áo nỉ", "tank top": "áo ba lỗ",
    },
    "bottom": {
        "jeans": "quần bò", "trousers": "quần dài", "shorts": "quần ngắn",
        "skirt": "chân váy", "leggings": "quần ôm", "sweatpants": "quần thể thao",
    },
    "outfit": {
        "dress": "váy liền", "matching two piece outfit": "bộ quần áo",
        "pajamas": "bộ đồ ngủ", "vietnamese ao dai dress": "áo dài",
        "jumpsuit": "bộ đồ liền thân", "suit": "bộ com lê",
    },
    "shoes": {
        "sneakers": "giày thể thao", "sandals": "dép quai hậu", "boots": "bốt",
        "slippers": "dép", "high heels": "giày cao gót", "dress shoes": "giày tây",
    },
    "bag": {
        "handbag": "túi xách", "tote bag": "túi đeo vai", "backpack": "ba lô",
        "wallet": "ví", "suitcase": "va li", "crossbody bag": "túi đeo chéo",
    },
    "accessory": {
        "baseball cap": "mũ lưỡi trai", "hat": "mũ", "glasses": "kính mắt",
        "sunglasses": "kính râm", "wristwatch": "đồng hồ đeo tay",
        "earrings": "khuyên tai", "ring": "nhẫn", "necklace": "vòng cổ",
        "bracelet": "vòng tay", "hair clip": "kẹp tóc", "scarf": "khăn quàng",
        "belt": "thắt lưng", "socks": "tất",
    },
    "headphones": {"over ear headphones": "tai nghe chụp tai"},
    "tech": {
        "wireless earbuds": "tai nghe nhét tai", "smartphone": "điện thoại",
        "laptop": "máy tính xách tay", "computer mouse": "chuột máy tính",
        "computer keyboard": "bàn phím", "tablet computer": "máy tính bảng",
        "phone case": "ốp điện thoại", "portable speaker": "loa di động",
        "camera": "máy ảnh", "microphone": "micrô", "smartwatch": "đồng hồ thông minh",
        "battery power bank": "pin sạc dự phòng", "phone charger": "bộ sạc",
        "computer monitor": "màn hình", "charging cable": "dây sạc",
        "television": "ti vi", "video game controller": "tay cầm chơi game",
        "inkjet printer": "máy in", "wireless router": "bộ phát wifi",
        "desktop computer": "máy tính để bàn", "computer graphics card": "card đồ họa",
        "camera tripod": "chân máy ảnh", "usb flash drive": "ổ lưu trữ USB",
    },
    "kitchen": {
        "water bottle": "bình nước", "mug": "cốc", "insulated tumbler": "cốc giữ nhiệt",
        "tea pot": "ấm trà", "glass cup": "ly", "bowl": "bát",
        "plate": "đĩa", "cooking pot": "nồi", "frying pan": "chảo",
        "food container": "hộp đựng thực phẩm", "spoon": "thìa",
    },
    "appliance": {
        "electric fan": "quạt điện", "hair dryer": "máy sấy tóc",
        "electric water kettle": "ấm đun nước", "countertop blender": "máy xay sinh tố",
        "vacuum cleaner": "máy hút bụi", "air fryer": "nồi chiên không dầu",
        "rice cooker": "nồi cơm điện", "coffee maker": "máy pha cà phê",
        "air purifier": "máy lọc không khí", "electric iron": "bàn là",
        "refrigerator with freezer doors": "tủ lạnh", "washing machine": "máy giặt",
        "microwave oven": "lò vi sóng", "dishwasher": "máy rửa bát",
        "food blender with tall pitcher on motor base": "máy xay sinh tố",
        "robot vacuum": "robot hút bụi", "standing water dispenser": "máy lọc nước",
        "sewing machine": "máy may", "toaster": "máy nướng bánh mì",
    },
    "beauty": {
        "perfume bottle": "nước hoa", "lipstick": "son môi", "makeup palette": "bảng phấn",
        "skincare cream jar": "hũ kem dưỡng", "cosmetic serum dropper bottle": "tinh chất dưỡng da",
        "cosmetic tube": "tuýp mỹ phẩm", "shampoo bottle": "dầu gội", "hair brush": "lược",
    },
    "decor": {
        "desk lamp": "đèn bàn", "pillow": "gối", "blanket": "chăn",
        "curtains": "rèm cửa", "woven basket": "giỏ đan",
        "wall clock": "đồng hồ treo tường", "flower vase": "bình hoa",
        "house plant": "chậu cây", "rug": "thảm", "mirror": "gương",
        "scented candle": "nến thơm", "picture frame": "khung ảnh",
    },
    "furniture": {
        "sofa": "ghế dài", "wooden chair": "ghế", "desk": "bàn", "bookshelf": "kệ sách",
        "wardrobe": "tủ quần áo", "bed": "giường", "dining table": "bàn ăn",
        "office chair": "ghế văn phòng", "drawer cabinet": "tủ ngăn kéo", "armchair": "ghế bành",
    },
    "food": {
        "packaged cookies in a snack bag": "gói bánh quy", "bag of potato chips": "gói khoai tây",
        "box of breakfast cereal": "hộp ngũ cốc", "carton of milk": "hộp sữa",
        "bag of coffee beans": "gói cà phê", "bag of rice": "túi gạo", "fruit": "trái cây",
        "chocolate bar in a wrapper": "thanh sô cô la", "jar of honey": "lọ mật ong",
        "soft drink can": "lon nước ngọt", "juice bottle": "chai nước ép", "packet of instant noodles": "gói mì",
    },
    "stationery": {
        "pen": "bút", "notebook": "sổ tay", "book": "sách", "pencil case": "hộp bút",
        "calculator": "máy tính cầm tay", "paint brushes": "cọ vẽ", "pencil": "bút chì",
    },
    "sports": {
        "soccer ball": "bóng đá", "basketball": "bóng rổ", "tennis racket": "vợt quần vợt",
        "bicycle": "xe đạp", "exercise treadmill": "máy chạy bộ", "yoga mat": "thảm tập",
        "dumbbell": "tạ tay", "bicycle helmet": "mũ bảo hiểm", "camping tent": "lều cắm trại",
    },
    "toys": {
        "stuffed animal": "thú bông", "toy car": "ô tô đồ chơi", "building blocks": "đồ chơi xếp hình",
        "jigsaw puzzle": "bộ tranh ghép", "doll": "búp bê", "action figure": "mô hình nhân vật",
    },
    "tools": {
        "measuring tape": "thước dây", "tool box": "hộp dụng cụ", "wrench": "cờ lê",
        "screwdriver": "tua vít", "paint roller": "con lăn sơn", "garden watering can": "bình tưới cây",
    },
    "other": {
        "umbrella": "ô", "cardboard box": "hộp giấy", "towel": "khăn",
        "acoustic guitar": "đàn ghi ta", "piano": "đàn piano", "pet bed": "đệm thú cưng",
        "pet carrier": "túi vận chuyển thú cưng", "car": "ô tô", "stroller": "xe đẩy em bé",
        "sculpture": "đồ tạo hình",
        "miscellaneous object": "sản phẩm",
    },
}
PRODUCTS = [Product(key, val, group) for group, items in CATALOG.items() for key, val in items.items()]
UNKNOWN = Product("object", "sản phẩm", "other")
SLEEVES = ["long sleeve shirt", "short sleeve shirt", "sleeveless shirt"]

TIPS = {
    "top": ("Mình sẽ phối cùng quần bò dáng suông và một đôi giày sáng màu.",
            "Khi chọn cỡ, bạn nhớ so chiều ngang vai và chiều dài áo với chiếc áo mình hay mặc nhé."),
    "bottom": ("Một chiếc áo trơn sơ vin gọn gàng sẽ giúp tôn dáng hơn.",
               "Bạn nhớ đối chiếu số đo vòng eo và chiều dài với bảng cỡ của cửa hàng nhé."),
    "outfit": ("Mình sẽ phối thêm một chiếc túi nhỏ để giữ cho tổng thể thật gọn gàng.",
               "Bạn nhớ kiểm tra số đo và chiều dài trong bảng cỡ trước khi chọn nhé."),
    "shoes": ("Nhìn dọc theo mép đế nhé, từ phía gót tới phần mũi giày.",
              "Bạn nhớ đối chiếu cả chiều dài và bề ngang bàn chân khi chọn cỡ nhé."),
    "bag": ("Nhìn gần một chút để xem đường viền và cách phối màu ở phần thân nhé.",
            "Bạn thử so kích thước bên trong với những món đồ mình hay mang theo nhé."),
    "accessory": ("Thử kết hợp với một bộ đồ trơn, món phụ kiện sẽ nổi bật hơn đấy.",
                  "Bạn nhớ xem thêm kích thước thật để chọn được mẫu vừa vặn nhé."),
    "headphones": ("Mình thích đường cong của phần quai, nối liền hai bên chụp tai tròn trịa.",
                   "Nếu bạn thường nghe nhạc lâu, hãy thử độ ôm của đệm tai và lực ép của quai trước khi chọn nhé."),
    "tech": ("Nếu bạn thích một góc làm việc gọn gàng, hãy thử phối với phụ kiện cùng tông.",
             "Bạn nhớ xem kỹ thông số và khả năng tương thích với thiết bị đang dùng nhé."),
    "beauty": ("Mình chú ý nhất đến cách phối màu trên bao bì.",
               "Trước khi chọn, bạn nhớ xem bảng thành phần, dung tích và hạn sử dụng nhé."),
    "kitchen": ("Mình sẽ đặt cạnh vài món cùng tông để góc bếp trông hài hòa hơn.",
                "Bạn nhớ xem kỹ kích thước, chất liệu và cách vệ sinh trước khi chọn nhé."),
    "appliance": ("Khi sắp xếp góc sử dụng, mình thường chừa thêm khoảng trống gần ổ cắm.",
                  "Bạn nhớ đối chiếu kích thước và công suất với nhu cầu của gia đình nhé."),
    "decor": ("Mình sẽ phối thêm một vài món cùng tông để tạo cảm giác liền mạch cho căn phòng.",
              "Bạn thử đo trước khoảng trống ở nhà để xem kích thước nào vừa nhất nhé."),
    "furniture": ("Bạn nhìn từ phần trên xuống chân để thấy rõ tỉ lệ tổng thể nhé.",
                  "Nhớ đo khoảng trống và lối đi trước khi chọn vị trí đặt món này nhé."),
    "food": ("Mình đưa hình lại gần để bạn xem rõ từng chi tiết nhé.",
             "Khi chọn, mình thường xem kỹ thành phần và hạn sử dụng trên bao bì."),
    "stationery": ("Cùng xem kỹ hình dáng và các chi tiết ở mép sản phẩm nhé.",
                   "Bạn thích dùng mẫu này ở góc học tập hay mang theo mỗi ngày?"),
    "sports": ("Nhìn gần hơn một chút, mình cùng xem phần viền và bề mặt nhé.",
               "Bạn nhớ đối chiếu kích thước với nhu cầu tập luyện của mình nhé."),
    "toys": ("Nhìn gần xem, bạn thích chi tiết nào nhất trên mẫu này?",
             "Bạn nhớ xem độ tuổi phù hợp trên bao bì trước khi chọn nhé."),
    "tools": ("Cùng xem gần hơn để thấy rõ hình dáng của dụng cụ nhé.",
              "Bạn nhớ kiểm tra kích thước có phù hợp với công việc của mình không nhé."),
    "other": ("Bạn hãy nhìn kỹ hơn vào đường nét và cách phối màu ở góc chụp này.",
              "Khi lựa chọn, nhớ xem thêm kích thước và chất liệu để biết có hợp với nhu cầu của mình không nhé."),
}


def read_image(data, declared_type=None):
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as src:
            actual = Image.MIME[src.format]
            if declared_type not in (None, "", "application/octet-stream", actual) and not (
                    actual == "image/jpeg" and declared_type in ("image/jpg", "image/pjpeg")):
                raise ValueError("Định dạng ảnh không khớp với nội dung. Hãy xuất lại ảnh JPG, PNG hoặc WebP.")
            if getattr(src, "is_animated", False):
                raise ValueError("Hãy chọn ảnh tĩnh thay cho ảnh động.")
            if src.width * src.height > 24_000_000 or min(src.size) < 64:
                raise ValueError("Ảnh cần có mỗi cạnh từ 64 px và tối đa 24 triệu điểm ảnh.")
            if src.format == "PNG":
                with Image.open(BytesIO(data), formats=("PNG",)) as check:
                    check.verify()
            src.draft("RGB", (2160, 2160))
            im = ImageOps.exif_transpose(src)
            im.thumbnail((2160, 2160), Image.Resampling.LANCZOS)
            # Keep only pixels and the explicit product matte in the queue.
            if im.has_transparency_data:
                rgba = im.convert("RGBA")
                alpha = rgba.getchannel("A")
                if not alpha.getbbox():
                    raise ValueError("Ảnh trong suốt hoàn toàn. Hãy chọn ảnh nhìn thấy sản phẩm.")
                im = Image.new("RGB", rgba.size, "white")
                im.paste(rgba, mask=alpha)
                if alpha.getextrema()[0] < 128:
                    im.info["product_alpha"] = alpha
                return im
            rgb = im.convert("RGB")
            rgb.info.clear()
            return rgb
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, EOFError, OverflowError) as exc:
        raise ValueError("Ảnh không đọc được. Hãy chọn tệp JPG, PNG hoặc WebP hợp lệ.") from exc


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def session(filename):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(MODELS / filename), sess_options=options, providers=["CPUExecutionProvider"])


class Recognizer:
    def __init__(self):
        self.vision = session("image.onnx")
        # All text prompts are fixed. Cache those features only, never user photos.
        labels = [p.label for p in PRODUCTS]
        fingerprint = repr((labels, SLEEVES, FILES["text.onnx"], FILES["tokenizer.json"], "product-v1"))
        key = sha256(fingerprint.encode()).hexdigest()[:16]
        cache = MODELS / f"catalog-{key}.npy"
        try:
            matrix = np.load(cache, allow_pickle=False)
            if matrix.shape != (len(labels)+len(SLEEVES), 512) or matrix.dtype != np.float32:
                raise ValueError("Invalid embedding cache")
        except (OSError, ValueError, EOFError):
            net = session("text.onnx")
            tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
            tokenizer.enable_padding(pad_id=49407)
            matrix = np.vstack([self.encode(net, tokenizer, group) for group in (labels, SLEEVES)])
            temp = MODELS / f"catalog-{uuid4().hex}.npy"
            try:
                np.save(temp, matrix, allow_pickle=False)
                temp.replace(cache)
            except OSError:
                pass  # A read-only model directory still permits rendering.
        self.labels, self.sleeves = matrix[:len(labels)], matrix[len(labels):]

    @staticmethod
    def encode(net, tokenizer, labels):
        prompts = ["a product photo of a " + text for text in labels]
        tokens = tokenizer.encode_batch(prompts)
        ids = np.array([t.ids for t in tokens], dtype=np.int64)
        return unit(np.vstack([net.run(None, {"input_ids": batch})[0]
                               for batch in np.array_split(ids, (len(ids) + 15) // 16)]))

    def features(self, images):
        inputs = []
        for im in images:
            square = ImageOps.pad(im, (224, 224), Image.Resampling.BICUBIC, color="white")
            px = np.asarray(square, dtype=np.float32) / 255
            px = (px - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
            inputs.append(px.transpose(2, 0, 1))
        batch = np.array(inputs, dtype=np.float32)
        return unit(unit(self.vision.run(None, {"pixel_values": batch})[0]).mean(axis=0))

    def recognize(self, images):
        feat = self.features(images)
        scores = self.labels @ feat
        best = int(scores.argmax())
        candidate = PRODUCTS[best]
        rival = max(float(s) for s, p in zip(scores, PRODUCTS) if p.group != candidate.group)
        margin = float(scores[best]) - rival
        item = candidate if scores[best] >= .235 and margin >= .008 else UNKNOWN
        return item, feat, float(scores[best])


@lru_cache(maxsize=1)
def recognizer():
    return Recognizer()


def color_name(im):
    """Estimate a common foreground colour, ignoring uniform studio backgrounds."""
    rgb = np.asarray(im.resize((96, 96)), dtype=float)
    hsv = np.asarray(im.resize((96, 96)).convert("HSV")).astype(float)
    corners = np.stack([rgb[:6, :6], rgb[:6, -6:], rgb[-6:, :6], rgb[-6:, -6:]])
    bg = np.median(corners, axis=(1, 2))
    delta = np.min(np.linalg.norm(rgb[:, :, None] - bg, axis=3), axis=2)
    y, x = np.ogrid[:96, :96]
    mask = (x - 48) ** 2 + (y - 48) ** 2 < 43 ** 2
    if "product_alpha" in im.info:
        mask = np.asarray(im.info["product_alpha"].resize((96, 96))) >= 170
        if mask.sum() < 100:
            return ""
    elif np.sum(mask & (delta > 42)) > 650:
        mask &= delta > 42
    else:
        return ""
    h, s, v = hsv[mask].T
    hue = h * 360 / 255
    names = np.select(
        [v < 53, (s < 29) & (v >= 218), s < 29,
         (hue < 49) & (s < 74) & (v >= 177) & (hue > 15),
         ((hue > 316) | (hue < 16)) & (s < 161) & (v > 161),
         (hue < 14) | (hue > 343), (hue < 49) & (v < 182),
         hue < 43, hue < 68, hue < 170, hue < 251, hue < 314],
        ["đen", "trắng", "xám", "kem", "hồng", "đỏ", "nâu",
         "cam", "vàng", "xanh lá", "xanh dương", "tím"], default="hồng")
    colors, counts = np.unique(names, return_counts=True)
    return str(colors[counts.argmax()]) if counts.max() >= len(names) * 0.54 else ""


def clean(value, length):
    return " ".join(unicodedata.normalize("NFC", value).split())[:length].strip()


def sentences(text):
    result = []
    for part in re.split(r"(?<=[.!?…])\s+|[\r\n]+", text.strip()):
        line = clean(part, 600)
        if not re.search(r"\w", line):
            continue
        while len(line) > 145:
            cut = line.rfind(" ", 0, 145)
            if cut < 1:
                raise ValueError("Lời đọc có một từ quá dài. Hãy tách thành các từ ngắn hơn.")
            result.append(line[:cut])
            line = line[cut:].strip()
        result.append(line if line[-1] in ".?!…" else line + ".")
    if not result:
        raise ValueError("Hãy nhập ít nhất một câu cho Linh đọc.")
    return result


EXAMPLES = {
    "cardigan": ("Áo khoác len hồng", "top", [
        "Hồng này phối sao nhỉ?",
        "Mình chọn quần bò xanh để tôn màu hồng của áo.",
        "Nhìn gần nhé, hàng cúc màu kem nổi bật trên nền len.",
        "Bạn thích phối với chân váy hay quần bò?"
    ]),
    "headphones": ("Tai nghe màu kem", "headphones", [
        "Bạn thích màu kem không?",
        "Mình để ý ngay đường viền vàng trên chiếc tai nghe này.",
        "Nhìn gần hơn, phần đệm bên trong có dáng bầu dục.",
        "Bạn sẽ phối tai nghe này với áo sáng hay tối màu?"
    ]),
}


def distinct(lines):
    result, seen = [], set()
    for text in lines:
        key = " ".join(re.findall(r"\w+",text.casefold()))
        if key and key not in seen:
            result.append(text)
            seen.add(key)
    return result


QUESTIONS = {
    "top": "Bạn sẽ phối với quần bò hay chân váy?",
    "bottom": "Bạn thích phối với áo trơn hay áo họa tiết?",
    "headphones": "Bạn thích tai nghe cùng tông hay tương phản với trang phục?",
    "bag": "Bạn sẽ phối chiếc túi này với bộ đồ nào?",
    "shoes": "Bạn sẽ phối đôi này với trang phục nào?",
    "outfit": "Bạn sẽ chọn phụ kiện gì cho bộ này?",
    "kitchen": "Mẫu này có hợp với góc bếp nhà bạn không?",
    "decor": "Bạn sẽ đặt món này ở góc nào trong nhà?",
    "furniture": "Bạn thấy mẫu này hợp với không gian nào nhất?",
    "beauty": "Bạn chú ý đến chi tiết nào trên bao bì trước tiên?",
    "tech": "Bạn muốn xem kỹ hơn phần nào của mẫu này?",
    "accessory": "Bạn sẽ phối món này với trang phục nào?",
    "appliance": "Bạn sẽ đặt món này ở đâu cho tiện?",
}


# Match descriptions before isolated words, e.g. "tủ quần áo" before "áo".
NAME_HINTS = {p.name.casefold(): p for p in PRODUCTS if len(p.name) > 1}
NAME_HINTS.update({p.label: p for p in PRODUCTS if len(p.label) > 2})
for alias, canonical in {
        "sofa": "ghế dài", "sô pha": "ghế dài", "balo": "ba lô", "vali": "va li",
        "giày": "giày thể thao", "sneaker": "giày thể thao", "áo": "áo thun", "quần": "quần dài",
        "serum": "tinh chất dưỡng da", "loa": "loa di động", "tivi": "ti vi", "iphone": "điện thoại",
        "refrigerator": "tủ lạnh", "fridge": "tủ lạnh", "blender": "máy xay sinh tố",
        "ghế sofa": "ghế dài", "nón": "mũ", "máy sấy quần áo": "máy giặt",
        "đèn để bàn": "đèn bàn", "túi đeo": "túi đeo vai", "bánh quy": "gói bánh quy",
        "tai nghe không dây": "tai nghe nhét tai", "son": "son môi", "kính": "kính mắt",
        "đồng hồ": "đồng hồ đeo tay", "quạt đứng": "quạt điện", "laptop": "máy tính xách tay",
}.items():
    NAME_HINTS[alias] = NAME_HINTS[canonical]
NAME_KEYS = sorted(NAME_HINTS, key=len, reverse=True)


def named_item(name):
    lowered = unicodedata.normalize("NFC", name).casefold()
    return next((NAME_HINTS[key] for key in NAME_KEYS
                 if re.search(r"\b"+re.escape(key)+r"\b", lowered)), None)


def review_lines(opening, intro, details, ending, price, seconds, tone):
    """Fit whole facts to an estimated spoken budget. Never cut a claim in half."""
    from vietnamese import pronunciation
    def duration(line):
        speed = {"lively": 4.85, "friendly": 4.45, "elegant": 3.95}[tone]
        return .21 + len(" ".join(pronunciation(line)).split()) / speed

    price_line = f"Giá của mẫu này là {int(price):,} đồng.".replace(",", ".") if price else ""
    facts = distinct(details)
    if seconds:
        reserved = sum(duration(s) for s in (opening, intro, ending, price_line) if s)
        chosen = []
        for fact in facts:
            if reserved + duration(fact) <= seconds:
                chosen.append(fact)
                reserved += duration(fact)
            if len(chosen) == 3:
                break
        if facts and not chosen:
            raise ValueError("Điểm nổi bật quá dài. Hãy chia thành câu ngắn hoặc chọn độ dài tự động.")
        facts = chosen
    return distinct([opening, intro, *facts, price_line, ending])


def make_review(images, name="", notes="", tone="friendly", script="", group="auto", sample=None,
                *, price="", seconds=0, try_on=False):
    if sample:
        title, category, lines = EXAMPLES[sample]
        if script:
            return name or title, sentences(script), category
        intro = f"Đây là {name}." if name else lines[1]
        details = sentences(notes) if notes else lines[2:-1]
        return name or title, review_lines(lines[0], intro, details, lines[-1], price, seconds, tone), category
    override = named_item(name) if name else None
    ai = None
    if override or (name and group != "auto"):
        item = override or Product("object", name, group)
    else:
        ai = recognizer()
        item, feat, score = ai.recognize(images)
        if try_on and group in ("auto","top") and item.group in ("top","other") and score>=.235:
            # A flat tee can score almost equally with a dress and a polo.
            # Require visual agreement AND a continuous short-sleeve silhouette.
            top = max(float(s) for s,p in zip(ai.labels @ feat, PRODUCTS) if p.group=="top")
            if top >= max(.235,score-.019):
                from garment_fit import _outline, _collar
                from presentation import isolate
                from scenes import predict
                for image in images:
                    piece = isolate(image,predict)
                    shape = _outline(piece)
                    if shape is not None:
                        if _collar(np.asarray(piece)[:,:,:3],*shape[2:]):
                            item = Product("collared shirt","áo có cổ","top")
                        else:
                            item = Product("t-shirt","áo thun","top")
                        break
                else:
                    if item is UNKNOWN:
                        raise ValueError("Ảnh có thể là áo nhưng không rõ phom. Chọn nhóm sản phẩm và tải ảnh chính diện đủ hai tay áo.")
        if not try_on and name and item.group in {"headphones", "top", "bottom", "outfit"} and group == "auto":
            # A custom object name is not evidence that it should be worn.
            item = UNKNOWN
    if group != "auto" and group != item.group:
        item = Product("object", "sản phẩm", group)
    if try_on and group=="top" and item.label=="object" and not name:
        item = Product("shirt","áo","top")
    title = name or item.name[0].upper() + item.name[1:]
    if script:
        return title, sentences(script), item.group
    subject = name or item.name
    color = color_name(images[0]) if images and item.group != "other" else ""
    if color and re.search(r"\b(màu|đen|trắng|xám|kem|hồng|đỏ|nâu|cam|vàng|xanh|tím)\b",
                           (subject+" "+notes).casefold()):
        color = ""
    opening = {"friendly": "Bạn để ý gì đầu tiên?", "elegant": "Cùng nhìn gần hơn nhé.",
               "lively": "Nhìn kỹ chỗ này nhé!"}[tone]
    if color:
        opening = {"friendly": f"Bạn thích màu {color} không?", "elegant": f"Màu {color} này thế nào nhỉ?",
                   "lively": f"Tông {color} này có hợp gu bạn?"}[tone]
    elif item.group in ("top","bottom","outfit","accessory"):
        opening = "Mẫu này phối sao nhỉ?"
    intro = f"Đây là {subject}. Mình cùng xem kỹ nhé."
    if item.group == "top" and ai is not None and score>=.235 and not name:
        lengths = ai.sleeves @ feat
        if max(lengths)-np.median(lengths)>.012:
            sleeves = ("dài tay","ngắn tay","không tay")[int(lengths.argmax())]
            intro = f"Mình chọn mẫu {subject} {sleeves} này để phối với quần bò."
    elif item.group == "headphones":
        intro = f"Đây là {subject}."
    elif item.group in {"shoes","bag","accessory"}:
        intro = f"Thử phối {subject} với đồ trơn màu nhé."
    elif item.group in {"decor","kitchen","furniture"}:
        intro = f"Cùng xem {subject} từ góc này nhé."
    elif item.group == "other" and not name:
        intro = "Đây là góc chụp tổng thể của mẫu này."
    tip = TIPS[item.group][0]
    if item.group in {"headphones","accessory","tech","appliance","kitchen","decor","furniture","other"}:
        tip = "Nhìn gần nhé, bạn thấy cách phối màu ở phần này thế nào?"
    if item.group == "top":
        tip = "Nhìn gần nhé, mình thích cách phần cổ áo tạo điểm nhấn."
    if item.group=="headphones":
        tip = "Nhìn gần hơn nhé, mình thường xem kỹ phần đệm trước khi chọn."
    if len(images)>1 and not notes:
        tip = "Thử nhìn từ góc khác để so sánh các chi tiết nhé."
    if try_on and item.group=="top":
        intro = f"Mình phối {subject} với quần bò. Bạn nhìn phần cổ áo nhé."
        tip = "Nhìn gần thế này, bạn thấy rõ hơn phần vai và đường viền tay áo."
    ending = QUESTIONS.get(item.group,"Bạn muốn xem kỹ hơn chi tiết nào?")
    details = sentences(notes) if notes else [tip]
    if seconds:
        if notes and seconds == 30:
            details.append(tip)
        practical = TIPS[item.group][1]
        if item.group == "headphones" and seconds == 15:
            practical = "Khi đeo thử, bạn nhớ kiểm tra độ ôm của đệm và lực ép của quai nhé."
        if not practical.endswith("?"):
            details.append(practical)
    return title, review_lines(opening, intro, details, ending, price, seconds, tone), item.group
