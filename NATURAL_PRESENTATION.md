# Linh Studio · Chuyển động cùng lời nói và cách cầm theo ảnh

Đợt thử 27/12/2026 trên nhánh `feat/natural-product-presentation`, từ `78173a1`. Thay đổi nằm trong **Nhiều góc · Dùng thử → Chuyển động → Nâng cao**. Mặc định Tiêu chuẩn, tải ảnh, SRT, giọng và mô hình cũ được giữ nguyên. Chạy ngoại tuyến, không gọi API tính phí.

## Xem và thử trên Windows

Mở [bộ đối chiếu cục bộ](output/pilot/natural-presentation-01/XEM-THU.md). Trong mỗi thư mục `phone`, `bottle`, `shirt` có video cũ `before.mp4`, video mới `trial.mp4`, bản song song `compare.mp4`, ảnh `frames.jpg`, phụ đề `review.srt` và số liệu `checks.json`. Chỉ mã, kiểm thử và tài liệu nằm trong Git.

Dùng môi trường đã cài theo [README](README.md). Hoàn tất các lượt dựng trên bản cũ trước khi đổi mã. Dừng tiến trình Linh Studio cũ trước khi chạy lệnh này.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:LINH_REACH_MODEL = 'best'
$env:LINH_BODY_MODEL = 'base'
$env:LINH_LIP_MODEL = 'base'
python -B ai.py
```

Mở [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo), chọn **Nâng cao** và **Minh họa cách dùng**. Tắt tự tạo lúc tải ảnh nếu cần nhập tên và chọn nhóm. Dùng ảnh một sản phẩm thấy trọn hai mép, ưu tiên PNG tách nền. Nói ít nhất 7,6 giây để có đủ thời gian tiếp cận, nhấc và trả vật. Thử ảnh khác qua cùng luồng. Với loại chưa rõ, nhập tên mô tả vật và nhóm để tránh suy diễn kích thước từ hình. Xem cảnh báo khi đường viền hoặc khoảng luồn ngón chưa đạt.

## Đối chiếu với các đoạn người dùng gửi

Dò ảnh tổng quan và kiểm tra các đoạn ngắn bằng FFmpeg cục bộ. Mốc thời gian xấp xỉ. Chỉ phân tích hình và cử chỉ, không dùng hình, tiếng hay danh tính trong phim làm dữ liệu train hoặc đưa vào video xuất.

| Mã phim và đoạn xem | Quan sát | Phạm vi áp dụng |
|---|---|---|
| `jbhZiXj7MxM` 02:56–03:02, kiểm tra thêm 8–10 hình/giây | Nhìn xuống, nâng cẳng tay khi khuỷu vẫn gập, giữ máy ở mép và để màn hình thoáng. | Đặt ngón cái cạnh màn hình, cho các ngón còn lại ở sau vật. |
| `wnsiIsXzJ1k` 05:09–05:15 và 27:55–27:56 | Tay phụ rời khi đã chuyển điểm tựa, cổ tay xoay, cằm hướng theo. | Phối hợp thời điểm nhìn, nghiêng và đặt xuống. Chưa có chuyển tay hoặc đưa lên tai. |
| `02yShMnsy3s` 42:11–42:17 | Hai tay giữ ngang ổn định trong khi nhân vật ngẩng đầu. | Tách chuyển động đầu khỏi tư thế giữ. Chưa có tư thế hai tay ngang. |

## Đã thay đổi gì

- `actor_layers.py`, `scenes.py`, `motion.py` dùng U²Net cục bộ trên ảnh nhân vật đã biết, chỉnh biên theo độ sáng và bổ sung các pixel sản phẩm đã thay đổi. Tái tạo phần nền hẹp bị lộ từ màu nền xung quanh qua nhiều độ phân giải. Nền lấy mẫu theo camera, người lấy mẫu theo bề mặt chuyển động. Giữ lớp sản phẩm trên bàn độc lập. Chỉ hỗ trợ các ảnh nền và tọa độ đã hiệu chuẩn. Khi mặt nạ không đáng tin, giữ cách vẽ cũ.
- `movie.py`, `filming.py`, `choreography.py` nối cảnh mặc áo hoặc đeo kính chính diện và cảnh cận tương ứng với mô hình thân và cổ đã có. Mặt, tóc, vai và điểm chiếu ngón tay dùng chung tư thế ở từng khung. Mắt dẫn đầu khoảng 130 ms trước cảnh nhấc, 120 ms khi nhìn cổ áo. Hướng nhìn tính từ vị trí vật trên bàn. Giữ nguyên nhịp chạm và khớp môi. `pilot/compare_models.py` hỗ trợ thử mô hình thân với áo.
- `pickup.py`, `everyday.py` chọn kiểu cầm từ nhóm, mô tả và hình học. So sánh các dải tiếp xúc và mật độ cạnh màu để giảm che chữ, dùng góc ngón khác nhau cho mặt phẳng và thân chai. Không nhận diện chắc chắn logo từ phép đo cạnh. Vật thon cao được giới thiệu trên bàn trước và sau cảnh cận. Không dựng mặt sau từ một ảnh.
- `pilot/train_shared.py`, [báo cáo huấn luyện](pilot/SHARED_GRIP.md) và `test_shared_grip.py` thêm phép thử học chung quỹ đạo bốn ngón theo sáu nhóm. `test_actor_layers.py` và `test_product_transfer.py` kiểm tra lớp nền, mép vật, điểm chạm, điều khiển đồng bộ và các đầu vào ngoài bộ mẫu.

## Kết quả thực đo

Ba cặp A/B giữ cùng ảnh, PCM, tín hiệu môi, phụ đề và thời điểm cắt. Tất cả dùng cùng trọng số `base/base/best`. Hai ảnh điện thoại và chai là hình thử nghiệm tổng hợp ngoài danh mục, có chữ để kiểm tra che khuất. Áo dùng ảnh đỏ, WAV và SRT có sẵn. Hai góc rộng trước và sau cảnh nhấc đổi từ lòng bàn tay sang bàn. Các thay đổi ở góc rộng có cả tác động của bố cục. Trên i5-12500H, RAM khoảng 16 GB, ONNX CPU và Intel Iris Xe OpenGL. Không dùng CUDA để train.

| Mẫu | Khung và thời gian dựng A / B | Kết quả |
|---|---|---|
| Điện thoại | 260 khung, 29,30 / 19,69 giây | 67 khung nâng. Tỷ lệ che vùng giữa 11,13% → 0%. Phần nhìn thấy tối thiểu trên toàn vật theo bộ dựng 91,89% → 93,15%. |
| Chai | 256 khung, 19,86 / 16,88 giây | 70 khung nâng. Che vùng giữa 12,40% → 3,51%. Phần nhìn thấy tối thiểu trên toàn vật giảm nhẹ 92,40% → 91,88%. |
| Áo đỏ | 454 khung, 42,75 / 39,57 giây | 0 → 454 mốc tư thế thân và cổ. Giữ nguyên SRT gốc. |

A tạo âm thanh và căn lời, B dùng lại dữ liệu đó. Thời gian gồm khâu chuẩn bị và dựng trước đóng gói nên không dùng để kết luận tốc độ. Cả 9 MP4 giải mã hết bằng FFmpeg, các bản dọc H.264 1080 × 1920, 30 fps, AAC 48 kHz. Chênh thời lượng hai luồng dưới 22 ms. Chưa đo sai lệch môi từng âm vị với người thật.

**Cách đo che khuất.** Chạy lại từng pha nâng với kế hoạch đã lưu của mỗi bản trên OpenGL 720 × 1280. Chiếu ngược bộ đệm chẩn đoán 90 × 160 về mặt vật. Tính phần bị ngón phía trước che trong nửa giữa chiều rộng và nửa giữa chiều cao, lấy trung bình khi độ nâng trên 0,001. Xem `coverage.json`. Chỉ số này không đánh giá các góc khác, giai đoạn tiến tay, sức nắm hay độ chân thực. Có thể che một phần nhãn khi tay đang đến gần.

**Độ ổn định nền.** Cố định camera, đổi dấu góc đầu, thân và cổ, giữ cùng tư thế môi. Trên 51.933 pixel nền ngoài biên ở ảnh 360 × 640, trung bình chênh kênh màu 6,037 → 0,000, vùng cơ thể vẫn thay đổi 7,004. Đây là phép bật/tắt lớp nền trong cùng bộ dựng ở một góc cố định. Khi camera di chuyển nền cũng dịch theo ống kính. Có thể còn viền quanh tóc, nền trùng màu trang phục hoặc lỗ nhỏ trong mặt nạ.

**Huấn luyện.** 20 tệp CSV, 432 lượt tập, 144 xác thực, 141 kiểm tra theo người. Chín cấu hình đều không đạt ngưỡng xác thực, MAE sau nội suy 0,928503 → 0,935260 cm ở ứng viên gần nhất. Trên bộ kiểm tra lịch sử 1,028683 → 0,986675 cm. Không chọn lại dựa vào kết quả kiểm tra. Lưu riêng `training/reach_shared.npz`, không cài vào ứng dụng. Không huấn luyện lại Wan hoặc mô hình sinh người.

**Kiểm thử.** 198/198 bài Python và 20/20 bài Node đạt. 8/8 kiểm thử OpenGL của thí nghiệm huấn luyện đạt. Dừng tiến trình dựng thử và khôi phục 120/241 khung đã lưu, hoàn thành 8 giai đoạn. Bảy trường hợp thử chọn điểm cầm gồm bình giữ nhiệt, bình nước, ốp, pin sạc, điện thoại, sổ và hộp kính. Các trường hợp này dùng ảnh kiểm thử, chỉ ba sản phẩm trong bảng có video đối chiếu.

```powershell
python -B -m unittest discover -v
node --test --test-isolation=none test_upload.cjs
python -B -m unittest -v test_actor_layers test_product_transfer test_shared_grip
python -B -c "from test_product_transfer import room_motion; print(room_motion())"
python -B test_restart.py --enhanced
$dst = Join-Path $env:TEMP ('Linh-BodyCheck-' + [guid]::NewGuid().ToString('N'))
python -B -m pilot.compare_models $dst --shirt --body --quality draft
```

Lệnh cuối chỉ so hai bộ trọng số cơ thể trên **cùng phiên bản phần mềm**, cần bộ áo cục bộ. Video bàn giao chính so hai phiên bản phần mềm với cùng trọng số. Vẫn dùng bộ dựng 2.5D và ảnh tay có sẵn. Cảnh cận chuyển góc, chưa tái tạo liên tục cả cánh tay và người trong cùng khung. Không có phép đo kích thước vật thật, lực tay hay đánh giá người xem.
