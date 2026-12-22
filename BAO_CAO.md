# Linh Studio · Kiểm tra tải ảnh và dựng video

Ngày kiểm tra 21/12/2026. Đã đối chiếu nhánh main tại [bản gốc d0e6c37](https://github.com/phamngocthinh1325/AI/tree/d0e6c37b2ae4568d81663ca1d62f7326f202bb6e). Các số dòng bên dưới trỏ đến bản đã chỉnh trên máy. Tệp đầu ra nằm trong thư mục output được Git bỏ qua.

## Lỗi đã tái hiện và vị trí sửa

| Hiện tượng quan sát | Nguyên nhân | Cách sửa và vị trí |
|---|---|---|
| Cùng dữ liệu và cùng mã gửi sinh hai ID | Mỗi POST tạo UUID mới. Nút bị khóa chỉ ngăn nhấp đúp trong cùng trang | `ai.py:237–327` so nội dung của các trường và tệp theo thứ tự, bỏ qua boundary multipart. Cùng khóa và nội dung nhận lại ID cũ. Khác nội dung trả 409. `static/app.js:316,401` tái dùng khóa khi thử lại |
| Gửi ảnh 300 × 300 cùng sample nhận ảnh mẫu 1254 × 1254 | Nhánh sample được ưu tiên kể cả khi gửi images | `ai.py:277` từ chối trường hợp mơ hồ bằng JSON 400 |
| PNG khai báo JPEG vẫn được nhận | Pillow đã giới hạn ba định dạng nhưng thiếu đối chiếu khai báo và dữ liệu. HTML phía trình duyệt chỉ gợi ý loại tệp | `products.py:187` nhận diện từ nội dung, kiểm tra PNG, ảnh tĩnh, kích thước, alpha và MIME. `ai.py:55` trả số thứ tự ảnh lỗi, 413 khi vượt 10 MB |
| Mô phỏng pool ngừng nhận việc trả HTML 500 và để lại job queued | Ghi trạng thái trước khi submit nhưng thiếu hoàn tác | `ai.py:254` thu hồi ID, khóa và chỗ trống khi submit lỗi, trả 503. Thiếu tiêu đề ứng dụng trả JSON 403 |
| Lỗi sau POST khiến người dùng phải gửi lại hoặc xóa toàn bộ thông tin | Poll không có hạn chờ, mất kết nối làm thoát luồng. Nút đặt lại xóa cả mô tả | `static/app.js:195,284,359,401`, `templates/index.html:81`, `static/app.css` cho bỏ riêng từng ảnh, giữ trường đã nhập, có trạng thái và nút Xem tiếp tiến độ hoặc Thử lại |
| Giá tiền, đơn vị và phụ đề ngắn | Piper nhận chuỗi viết tắt nguyên bản. Phân tách theo khoảng trắng không thể tự ánh xạ một giá tiền thành nhiều tiếng. Đo được phụ đề 0,372 giây | `vietnamese.py:63`, `speech.py:76,108,129` tách cách đọc với chữ hiển thị, ghép mốc âm vị, chia đều phần cuối. Bản Edge cuối có cụm ngắn nhất 0,581 giây |
| Ảnh nền trắng trơn khiến lời giới thiệu khẳng định màu trắng | Bộ chọn màu lấy cả vùng nền khi thiếu độ tương phản | `products.py:291,410,434` ưu tiên mặt nạ alpha, bỏ phỏng đoán khi thiếu tín hiệu hoặc đã có màu trong tên và mô tả |

Các lỗi trên được kiểm tra bằng đầu vào có kiểm soát. Chưa có tệp cụ thể gây lỗi ban đầu từ người dùng để khẳng định lỗi nào đã xảy ra ở phiên đó.

## Luồng dữ liệu và giới hạn

- `Linh Studio.cmd` gọi `launch.py`. Trang HTML, CSS và JavaScript chạy cùng nguồn với Flask trên 127.0.0.1. Trình duyệt tự đặt Content-Type và boundary khi gửi FormData. Không mở CORS cho trang khác. Giữ tiêu đề X-Linh-Studio bằng 1.
- `POST /api/create` nhận 1–5 trường images, mỗi ảnh tĩnh JPG, PNG hoặc WebP tối đa 10 MiB, tối thiểu 64 px mỗi cạnh, tối đa 24 triệu điểm ảnh. Tên tệp tải lên không được dùng làm đường dẫn lưu. CLI và ứng dụng gửi tệp không có MIME hoặc application/octet-stream vẫn được kiểm tra bằng nội dung. Cả yêu cầu tối đa 116 MiB, SRT 128 KiB, giọng 64 MiB. Tệp ghi âm chỉ lấy luồng tiếng đầu tiên.
- Ảnh đã giải mã và các trường name, notes, group đi cùng một ID công việc. CLIP chạy bằng ONNX Runtime trên CPU khi cần nhận diện. Không có bảng sản phẩm hay product_id. Không lưu ảnh gốc để mở lại phiên chỉnh sửa. JSON lưu tiêu đề, kịch bản cuối, nhóm và kết quả kiểm tra. Phần giá và ghi chú được dùng trong kịch bản tự động, không lưu thành hồ sơ giá riêng.
- Hai trường tùy chọn mới là `price` gồm 1–12 chữ số đồng dương và `target_seconds` nhận 15 hoặc 30. Bỏ trống để giữ cách dùng cũ. Ưu tiên SRT, rồi lời riêng, sau đó kịch bản tự động. Ước lượng thời lượng bằng số tiếng đọc và phong cách. Khi đặt giới hạn, chỉ chọn câu trọn vẹn vừa ngân sách, tối đa ba câu chi tiết. Nội dung ngắn có thể kết thúc sớm. Không tự bịa thông số. Người nhập cần xác nhận các thông tin và giá.
- Tiêu đề tùy chọn `Idempotency-Key` nhận 8–96 ký tự gồm chữ, số, gạch ngang và gạch dưới. Hiệu lực trong tiến trình khi job còn ở bộ nhớ, tối đa 64 job gần nhất. Không có khóa thì mỗi POST là một lượt mới. Không lưu khóa, ảnh hay giọng làm bộ nhớ đệm dài hạn.
- `ai.py:115–207` giữ một luồng dựng, giới hạn tổng số job, tuần tự giải mã từng yêu cầu. Trạng thái queued, working, done, error qua `GET /api/job/<id>`. Trình duyệt thử lại tối đa hai lần, chờ 0,6 và 1,2 giây cho lỗi mạng, HTTP 408, 429, 502, 503, 504. Hạn chờ POST 90 giây, GET 12 giây. Sau 30 phút có thể xem tiếp tiến độ. Lỗi dữ liệu và mô hình không tự gửi lại. JSON của video đã hoàn tất được ghi qua tệp tạm rồi thay thế nguyên tử. Khi khởi động lại, chỉ phục hồi kết quả đã lưu.
- `runtime_support.py:13,32` chỉ thử lại thao tác tệp tạm thời an toàn. Bộ giám sát dừng FFmpeg sau 120 giây không có tiến triển. `movie.py:90,185` dùng mốc từng từ và thư mục .render riêng. `quality.py:71,98,133` hạn kiểm tra luồng 15 giây, giải mã 90 giây, thử lại một lần khi hết giờ. Chia phép đo biến thiên khung hình thành lô 90 khung. Kiểm tra số khung, ảnh đen, độ ổn định, âm lượng, thời lượng, codec, SRT và tệp đính kèm trước khi báo thành công.
- `speech.py` dùng Piper tiếng Việt cục bộ, điều chỉnh length_scale và ngắt nghỉ. Nén đỉnh tín hiệu và giảm nhạc theo cường độ giọng. `timed.py:168` tránh chia cho 0 khi căn mẫu phát âm dài với đoạn thu cực ngắn. Giữ mốc SRT gốc, giảm chuyển động môi ngoài lời thoại. Không nhân bản giọng.
- `prosody.py:36` giảm đảo hướng đầu giữa các âm nhấn trong cùng hơi. `presenter.py:76` cho tay nghỉ qua khoảng ngừng dài. `motion.py:81,220` thay chu kỳ chớp mắt cố định và giảm dừng máy ở đầu cuối cảnh cận. `filming.py` nhận dạng từ trọn vẹn để tránh kích hoạt cử chỉ do trùng một phần chữ và giữ ưu tiên góc ảnh thật. `coupling.py` thông báo thiếu trọng số. Không thay trọng số mô hình.
- `everyday.py`, `render_minh.py`, `scenes.py` chỉ dọn import thừa. `test_studio.py` đóng luồng multipart của trình kiểm thử. `test_upload.cjs`, `test_reliability.py`, `test_browser.cjs` bổ sung kiểm tra lỗi và phục hồi.

## Chạy và xác minh trên Windows

Máy đã có Python 3.13.3 x64, Node 24.18.0, FFmpeg 8.1.1, FFprobe, OpenGL và các mô hình. Dùng PowerShell tại dự án đã cài để chạy.

```powershell
Set-Location 'D:\ATN\AI'
& '.\Linh Studio.cmd'
```

Trên máy mới, dùng bản mã đã cập nhật với các thư mục assets, templates và static. Cài Python 3.13 x64, trình điều khiển OpenGL 3.3 và FFmpeg có libx264, libass, FFprobe trên PATH. Chạy các lệnh sau từ thư mục mã.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_models.py --minh
.\.venv\Scripts\python.exe ai.py
```

Không cần khóa API hay tệp .env. Có thể bỏ --minh nếu chỉ dựng Linh. Cần mạng khi cài gói và tải trọng số lần đầu. Biến tùy chọn `$env:LINH_MAX_JOBS='2'` đặt trước khi chạy, nhận 1–3, mặc định 3 gồm cả lượt đang dựng. PATH cần có ffmpeg và ffprobe. Windows cung cấp WINDIR để tìm phông chữ. Bản khởi chạy CMD đặt PYTHONUTF8 bằng 1.

1. Mở [chế độ nhiều góc](http://127.0.0.1:7860/?mode=demo). Chọn ảnh sản phẩm bằng nút tải tệp. Thêm tên, mô tả, giá nếu có. Với SRT, chọn bản thu có nội dung và thời gian tương ứng.
2. Bấm Tạo video một lần. Nếu ảnh hỏng, bấm × ở từng ảnh rồi thay ảnh đúng. Mô tả phải còn nguyên. Nếu mất kết nối sau khi nhận ID, bấm Xem tiếp tiến độ.
3. Kiểm tra video phát được, xem cảnh báo, tải MP4 và SRT. Mở lại từ Thư viện. Đối chiếu output/<id>.json và output/studio.log khi cần. Nhật ký giới hạn 1 MB mỗi tệp với hai bản xoay vòng.

## Chạy lại kiểm thử

Dùng Python của môi trường đã cài. Node 24 dùng cho kiểm thử, không cần cho máy chỉ chạy ứng dụng. Ruff và Playwright Core là công cụ phát triển tùy chọn.

```powershell
python -m unittest test_studio test_reliability
python -m compileall -q (Get-ChildItem -File -Filter '*.py').Name
node --check static/app.js
node --test --test-isolation=none test_upload.cjs
python -m pip install ruff
python -m ruff check --select F,E9 --exclude .deps .
```

Với máy chủ đang chạy ở cổng 7860 và Edge đã cài, phép thử trình duyệt tạo một video thật bằng ảnh mẫu và giữ kết quả trong Thư viện.

```powershell
npm.cmd install --prefix .\tmp\browser --no-audit --no-fund --ignore-scripts playwright-core
$env:NODE_PATH=(Resolve-Path .\tmp\browser\node_modules).Path
node test_browser.cjs
```

## Kết quả trên máy

58 kiểm thử Python và 16 kiểm thử Node đạt. Ruff F/E9, compileall, node --check và git diff --check đạt. Dự án phục vụ tệp tĩnh trực tiếp, không có bước đóng gói frontend. Đã chạy lại các kiểm thử thư mục tạm sau lỗi quyền Windows, đổi bài thử sang thư mục riêng của job. Kiểm tra thực tế ngoài 74 bài tự động được ghi dưới đây.

| Phép thử | Kết quả |
|---|---|
| [Edge với ảnh tải lên](http://127.0.0.1:7860/?mode=demo#job=750bfe75c6d944ee9dd4427ce0366641) | Ảnh lỗi nhận 400, thay ảnh giữ mô tả, POST hợp lệ 202. Phát video, tải MP4 và SRT khớp từng byte, mở lại trang thành công. 4 cảnh, 381 khung, 12,70 giây, 10,63 Mbps, chênh thời lượng tiếng và hình 29 ms |
| [Ảnh, SRT và bản thu](http://127.0.0.1:7860/?mode=demo#job=8211642adb434c3aac77ee967466512c) | Hai POST đồng thời cùng khóa trả một ID, lịch sử có một bản, GET Range trả 206. 6 cảnh, 544 khung, 18,133 giây, 10,38 Mbps. Chênh thời lượng làm tròn 0 ms. Khớp 6 mốc và nội dung SRT gốc. Hệ số tương quan PCM mono 16 kHz với bản gốc 0,999998 |

Cả hai MP4 đều là 1080 × 1920, 30 fps, H.264 yuv420p, AAC 48 kHz. Đã xem các khung mẫu. Bộ kiểm tra không phát hiện khung đen hay chuỗi đứng hình. Đường điều khiển hàm không vượt ngưỡng trong khoảng im theo phép đo nội bộ. Bản thu có các khoảng nghỉ từ 4,98 đến 6,03 giây, 7,80 đến 9,13 giây và 17,13 giây đến hết. Kiểm tra nguồn và đầu ra cho cùng kết quả. Giữ nguyên các khoảng nghỉ để không đổi thời gian người dùng cung cấp.

## Giới hạn và ưu tiên tiếp theo

1. Ưu tiên cô lập phần suy luận và dựng trong tiến trình riêng nếu cần tự khôi phục sau khi driver treo. Hiện chỉ kiểm tra hạn ở mốc tiến độ cho Piper, ONNX và OpenGL, chưa ngắt được một lệnh native bị treo. Hết RAM, mất OpenGL, lỗi hàng đợi và timeout đã được mô phỏng. Chưa ép cạn bộ nhớ thật hay thử trên máy thiếu GPU. Không có API AI từ xa để kiểm tra. Chưa cài từ đầu trên một Windows sạch.
2. Nếu cần phục hồi sau mất điện, bổ sung lưu tiến độ có thời hạn và cơ chế người dùng chủ động cho phép giữ ảnh, giọng. Hiện không tiếp tục dựng dở sau khi tắt tiến trình. Chưa có giao dịch nguyên tử cho cả bốn tệp nếu đĩa đầy giữa chừng.
3. Đánh giá thêm phát âm tên thương mại, đơn vị dễ nhầm và căn môi với người nói nhiều vùng miền. Chênh thời lượng luồng và đường hàm không xác nhận độ chính xác từng âm vị. Cảnh cầm, đeo từ ảnh phẳng có thể sai tỷ lệ, logo và tiếp xúc ngón tay. Cần người xem kiểm tra trước khi đăng.
