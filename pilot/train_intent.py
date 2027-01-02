"""Small authored command corpus, independent phrasing for an offline smoke test."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
from intent_model import LABELS, classify, features

TRAIN = {
    "QUESTION": "Bạn có thể tạo những loại video nào?|Làm sao để mặc thử áo?|Hỗ trợ âm thanh không?|tôi cần làm gì để tải ảnh|cách tạo video quảng cáo|có tạo được video không|Giải thích cách làm clip|Có mất phí không?|Bạn có làm được phim không?|chào bạn|Cần mấy ảnh?|đừng tạo video|không dựng nữa|cho tôi hỏi về Linh|Can you make videos?|How to use this?|what can you do|Is it possible to edit?|Do you support English?|Do not generate a clip|hello|how much does it cost|Why can't I create a video?|Explain draft mode",
    "GENERATE": "Tạo video review áo|Dựng video này|làm cho tôi clip|Cho Linh mặc áo|Hãy giới thiệu sản phẩm này|tạo một quảng cáo|Tạo cho tôi video giới thiệu điện thoại|Linh cầm chai và giới thiệu|dùng ảnh này để làm video|Hãy dùng kịch bản sau|Làm video 30 giây|Quay clip với Minh|Dựng ngay đi|sản xuất video mới|Hãy quay Linh mặc thử|tạo phiên bản mới|Create a product video|Generate a video about this phone|make a clip|Film Linh in this shirt|Render the script|produce an ad|showcase my product|make me a review",
    "EDIT": "Sửa cảnh 2|chỉnh sửa lời thoại|đổi giọng đọc|thay nhạc nền|giữ nguyên mọi thứ nhưng đổi giọng|cắt ngắn lại|cho tay tự nhiên hơn|tắt phụ đề|làm lại đoạn cuối|Bỏ nhạc nền|thêm cận cảnh|đổi sang Minh|chỉ thay phần đầu|bật nhạc|nhẹ nhàng hơn|chỉnh lại video trước|Change voice|make it softer|Edit the script|Replace shot 3|Remove music|Keep everything but change actor|add captions|turn off subtitles",
    "STATUS": "Xong chưa?|tiến độ thế nào|còn bao lâu nữa|đã dựng xong chưa|video được bao nhiêu phần trăm|kiểm tra trạng thái|dựng đến đâu rồi|khi nào xong|lượt dựng hiện tại|xem tiến độ|đang render à|có lỗi gì không|video đã chạy chưa|render xong không|status|what is the progress|Is it done?|how much longer|is the video ready|current render status|did the job finish|any progress|still rendering|how long left",
    "HISTORY": "Xem lại video|lịch sử|mở thư viện|video trước của tôi|danh sách phiên bản|tìm lại đoạn phim cũ|các lần tạo trước|tìm video đã dựng|cho xem các video đã tạo|lịch sử dự án|xem bản cũ|video gần đây|mở video vừa làm|danh sách video|show my history|previous versions|List my videos|find the last clip|video library|past renders|show recent videos|my old reviews|open the last video|earlier versions",
}
TEST = {
    "QUESTION":"Bạn dựng được video gì?|Có thể tạo clip từ ảnh chứ?|Hướng dẫn tạo video như thế nào?|Không tạo thêm video nào nhé|Can I attach a script?|What types of clips can you create?|Does this app edit clips?|Don't render anything",
    "GENERATE":"Hãy tạo video mặc thử chiếc áo này|Làm clip giới thiệu mỹ phẩm|Dựng cho mình một đoạn quảng cáo|Quay video thử giày|Generate an ad from this picture|Make a product demo|Create my first review|Render a new clip with Minh",
    "EDIT":"Đổi sang giọng nhẹ nhàng hơn|Chỉnh lại cảnh số 3|Tắt nhạc giúp mình|Giữ nguyên và thêm phụ đề|Edit scene one only|Change the lighting|Replace the narration|Remove the captions",
    "STATUS":"Dựng tới đâu rồi?|Bao giờ mới xong?|Đang chạy chưa vậy|Kiểm tra tiến độ dựng|Is my clip ready yet?|Any progress so far?|How much time is left?|Has rendering finished?",
    "HISTORY":"Mở lại clip trước|Tìm giúp tôi video đã tạo|Xem các phiên bản cũ|Thư viện của tôi|Show the previous clip|List past videos|Open my library|Find older renders",
}


def train(out):
    out.mkdir(exist_ok=False, parents=True)
    def rows(data):
        return [(text,k) for k in LABELS for text in data[k].split("|")]
    train, test = rows(TRAIN), rows(TEST)
    if len({x.casefold() for x,k in train+test}) != len(train+test):
        raise ValueError("Duplicate text")
    x = np.stack([features(t) for t,_ in train]).astype(float)
    y = np.eye(len(LABELS))[[LABELS.index(k) for _,k in train]]
    # Dual ridge solution. Fixed penalty chosen before the test pass.
    w = (x.T @ np.linalg.solve(x@x.T + .25*np.eye(len(train)), y)).astype("f4")
    f = out/"intent_vi_en.npz"
    np.savez_compressed(f,weight=w,labels=LABELS)
    errors = []
    correct = dict.fromkeys(LABELS,0)
    for text,expected in test:
        label,margin = classify(text,w)
        if expected != label:
            errors.append([text,expected,label,margin])
        else:
            correct[label] += 1
    data = dict(train=len(train),test=len(test),correct=correct,errors=errors,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (out/"intent_report.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    print(data)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("output",type=Path)
    train(parser.parse_args().output)
