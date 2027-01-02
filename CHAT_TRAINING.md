# Huấn luyện và thử nghiệm Chat-to-Video

Ngày 02/01/2027. Mã gốc `a820587`. [Kiến trúc](ARCHITECTURE_UPGRADE.md) · [Xem sáu cặp video trên máy dựng](output/pilot/chat-motion-ab-10/index.html) · [Số liệu từng lượt](pilot/chat_evaluation.json)

## Kiểm thử bản cuối

314/314 bài Python và 22/22 bài Node đạt. Edge đã mở đủ 18 MP4 gồm 6 bản gốc, 6 bản thử và 6 bản ghép. Khi đổi bản ở giây 3,5, trình xem giữ thời điểm và tốc độ 0,5×. Bản khôi phục dùng trọng số mới giữ hình in năm cánh trong 454/454 khung. Chênh lệch thời lượng luồng tiếng và hình ở sáu video thử là 9–30 ms. Phép đo này không đánh giá môi khớp từng âm tiết.

## Kết quả thực hành

- [Áo sao vàng từ hội thoại](output/2c844d192c8448d1a1556bbbe8b15265.mp4) dùng ảnh, SRT và WAV. Cùng bề mặt trang phục cho bốn góc. Bộ kiểm tra nhận diện hình in 5 cánh ở 454/454 khung. Chạm cổ áo ở cảnh thứ hai.
- [Cầm và chỉ điện thoại](output/22de5ad381f7445aae4e9e6b57ddc884.mp4) giữ máy trong ba cảnh. [Đổi sang giọng nhẹ](output/fe053679e3ec477d836fce2946d417d5.mp4) giữ nguyên nội dung, mã ảnh, Linh, nhạc và thứ tự góc máy. Trước khi sửa, delivery chủ yếu điều chỉnh khẩu hình. Trong Chat có Piper không kèm SRT, nó còn tác động tốc độ tổng hợp, độ biến thiên và khoảng nghỉ. Vì vậy thời lượng thay đổi từ 8,83 s sang 9,20 s. Không có đánh giá người nghe.
- [Vuốt màn hình](output/65f6077901a44be7a7ba6cb9b1c1ee43.mp4) được gửi từ Edge qua trang Chat và hàng đợi thật. Thử phát, tải lại trang, hỏi tiến độ, vẫn chỉ có một phiên bản. [Không cầm](output/40830d8ca3524e2eb991ad6c82e1bdce.mp4) có hai góc bàn và một cận ảnh. [Minh chỉ vật](output/72c5bd0f5cd043c7a2303e520daf6058.mp4) vẫn dùng bộ dựng Minh.
- [Thử dừng và mở lại](output/5b645a05b04a42bca58e6d81f7705555.mp4) dùng trọng số phụ mới. Dừng có kiểm soát sau hai đoạn lưu, đóng tiến trình, mở Python mới, đọc lại dự án và tiếp tục qua API gốc. Giữ cùng mã job, dùng lại 120 khung, hoàn thành 454 khung, chênh hình và tiếng 13 ms. Lần thử đầu chạy sai đường dẫn import ở thư mục tạm, báo thiếu trọng số. Đã hủy đúng mốc thử rỗng và dùng Python với tùy chọn `-P` cùng PYTHONPATH trỏ về dự án. Chưa thử cắt điện thật.
- Các tệp trong `output` chỉ có trên máy dựng. Minh dùng giọng và chính sách phụ đề riêng. Mã sản phẩm trong Chat băm theo bộ ảnh đã chuẩn hóa, theo đúng thứ tự. Chưa thể xác thực ngữ nghĩa rằng mọi ảnh đều là cùng một vật.

## Hiểu lệnh

`pilot/train_intent.py` học hồi quy ridge trên đặc trưng từ, cụm từ, ký tự của 120 câu tự soạn Việt–Anh chia đều cho năm ý định. [Báo cáo](pilot/intent_report.json) ghi dự đoán thuần của mô hình đạt 38/40. Hai câu nhầm giữa QUESTION và STATUS. Sau khi xem lỗi đã bổ sung quy tắc chặn, không dùng lại điểm của bộ quy tắc như kết quả kiểm tra độc lập. Bộ phân loại đề xuất ý định, chương trình xét bằng chứng lệnh, tiền tố kịch bản, dấu hỏi, phủ định và ngữ cảnh trước khi đưa vào hàng đợi. Câu nói nước đôi có thể còn bị hiểu sai. Không huấn luyện bằng tin nhắn riêng hay tải phim YouTube.

## Học chuyển động

Bốn bản BVH 18_08 đến 18_11 đã đối chiếu mã băm theo dự án, 1.511 mẫu ở 30 Hz. Các bản ghi khớp cơ thể được đổi sang biên độ của mô hình 2.5D. Mỗi vòng kiểm định giữ lại cả một bản ghi. Mỗi lần thử dùng cùng người diễn 18 để so sánh cấu hình, vì vậy đây là kết quả lựa chọn. Người diễn 19 từng được dùng làm kiểm thử hồi quy cho ứng viên đầu. Chưa có tập người diễn mới hoàn toàn. Không dùng hình mặt để huấn luyện.

1. Học lọc thích nghi theo nhiễu và xung đơn lẻ. [Ứng viên đầu](pilot/continuity_candidate.json) giảm sai số trên tín hiệu có nhiễu chủ động, song chỉ số giật cổ tay tăng 7,01% ở cảnh áo và 7,28% ở cảnh vuốt. Thử bổ sung nhiễu nhỏ và phạt thay đổi gia tốc. Cấu hình phạt mạnh không qua kiểm định ba nhóm, cấu hình nhẹ hơn vẫn tăng chỉ số trên video.
2. Học phần sai lệch sau bộ lọc gốc, thêm kiểm soát theo trục. Nhiều trục quay về kết quả cũ khi không đạt yêu cầu. Thử bó buộc hệ số không âm làm mất cải thiện về vị trí. Loại các ứng viên này.
3. Thay mục tiêu huấn luyện sang sai lệch thời điểm lấy mẫu. Tạo bốn mức lệch ngẫu nhiên tối đa 0,08 / 0,18 / 0,30 / 0,45 khung. Giữ nguyên đầu, cuối và thứ tự mẫu. Đối chiếu với quỹ đạo đã qua bộ lọc ổn định tại nhịp đều. Tìm trọng số riêng cho đầu, thân, cổ và cổ tay bằng bình phương tối thiểu có điều chuẩn. Giới hạn độ khuếch đại ở 65 tần số kiểm tra từ 0 đến 15 Hz. [Kết quả chọn trọng số](pilot/temporal_selection.json) cho thấy sai số vị trí giảm 11,3–25,5% trên bộ thử lệch thời gian này.
4. Khi dựng với `LINH_CONTINUITY=residual`, áp dụng lớp đã học rồi giải bài toán làm mượt có giới hạn cho từng nhóm. Giữ mốc dừng, điểm đầu cuối và giới hạn hiệu chỉnh của bộ gốc. Mỗi trục không giảm năng lượng sai phân bậc ba hoặc thay đổi độ lệch chuẩn hơn 1% thì dùng kết quả ổn định. Cơ chế này đánh giá tín hiệu khớp trước khi kết hợp thêm chuyển động của các bộ phận khác. Chế độ mặc định `1` vẫn giữ nguyên.

### Đối chiếu video

Mỗi cặp dùng cùng giọng giải mã, ảnh, phân đoạn, phụ đề, dữ liệu miệng và thiết bị. Chủ động dùng lại bản đối chứng đã dựng cho năm tình huống để kiểm soát tính ngẫu nhiên của Piper. Minh được dựng mới ở cả hai bên. RMS sai phân bậc ba là chỉ số giật của quỹ đạo điều khiển theo khung. Giá trị âm trong bảng là mức giảm so với mặc định. Cổ tay là kênh chuyển động của khung nhân vật, không đo từng ngón hoặc điểm chạm bằng camera.

| Cặp | Số khung | Đầu | Thân | Cổ | Cổ tay | Lệch A/V | Giây dựng trước → sau |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Áo sao vàng](output/pilot/chat-motion-ab-10/shirt/compare.mp4) | 454 | -1.70% | -2.89% | -2.76% | -2.17% | 13 ms | 35.3 → 36.4 |
| [Vuốt](output/pilot/chat-motion-ab-10/swipe/compare.mp4) | 231 | -1.53% | -2.64% | -2.64% | -2.81% | 30 ms | 16.7 → 18.6 |
| [Đổi tay](output/pilot/chat-motion-ab-10/transfer/compare.mp4) | 305 | -1.73% | -2.50% | -2.60% | -2.69% | 9 ms | 20.5 → 18.4 |
| [Nghe điện thoại](output/pilot/chat-motion-ab-10/ear/compare.mp4) | 285 | -1.73% | -2.79% | -2.66% | -2.43% | 30 ms | 17.8 → 18.4 |
| [Cầm chai](output/pilot/chat-motion-ab-10/bottle/compare.mp4) | 257 | -1.78% | -2.85% | -2.67% | -2.20% | 27 ms | 16.3 → 18.5 |
| [Minh chỉ sản phẩm](output/pilot/chat-motion-ab-10/minh/compare.mp4) | 240 | -1.86% | -3.09% | -2.88% | -3.65% | 19 ms | 25.1 → 23.1 |

Sự khác biệt nhỏ có thể khó nhận ra khi xem ở tốc độ thường. Cần kiểm tra bằng mắt, nhất là dáng tay, cổ áo, vị trí máy ở tai và đổi tư thế. Không có người chấm độc lập. Chưa có mô hình tái tạo toàn thân, chiếu sáng lại hay video sinh từ văn bản. Thay đổi lời một cảnh vẫn cần dựng lại phiên bản vì nhịp thoại và chuyển động xuyên cảnh có liên hệ.

## Chạy lại trên Windows

Dùng môi trường chạy của dự án. Huấn luyện chuyển động cần SciPy và tập BVH cục bộ đã kiểm tra. Chọn thư mục kết quả mới. Không tự động đưa bộ trọng số mới huấn luyện vào chạy.

```powershell
Set-Location 'D:\ATN\AI'
$env:PYTHONPATH="$PWD;$PWD\.deps"
$env:LINH_CONTINUITY="1"
python -P -B -m pilot.train_intent .\tmp\intent-next
python -P -B -m pilot.train_residual_motion .\cmu .\tmp\motion-next --timing --passive
python -P -B -m unittest discover -v
node --test --test-isolation=none test_upload.cjs
```

`pilot/compare_candidate.py` cần các ảnh, bản thu cục bộ của `pilot.compare_continuity.fixture`. Hai lệnh huấn luyện ghi tệp mới. Runtime tải trọng số phụ theo mã băm từ `assets/studio_residual.npz`. Giữ cấu hình và mã nguồn cố định từ khi bắt đầu dựng tới khi khôi phục xong.
