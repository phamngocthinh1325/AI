# Linh cầm điện thoại bằng một tay

## Xem và tạo lại trên Windows

Trên máy thử, mở [bảng so sánh](output/pilot/handheld-phone-01/index.html) hoặc chọn `phone/compare.mp4` và `mint/compare.mp4` trong cùng thư mục. A ở bên trái là bản dựng từ `26415c6`, B bên phải là nhánh `feat/handheld-phone`. Mỗi thư mục còn có video dọc `before.mp4` và `trial.mp4`, ảnh đầu vào, phụ đề, bảng khung hình và số đo trong `checks.json`. Các tệp này được lưu cục bộ, Git bỏ qua thư mục output.

Máy đã cài Python 3.13.3, thư viện trong `.deps` và các trọng số ngoại tuyến của dự án. Với máy mới, làm theo phần cài đặt của [README](README.md) trước.

```powershell
Set-Location 'D:\ATN\AI'
$env:PYTHONPATH = "$PWD;$PWD\.deps"
python -B -X utf8 ai.py
```

1. Mở [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo), chọn Linh và **Chuyển động → Nâng cao**. Tắt tự tạo khi tải ảnh nếu muốn nhập tên và lời trước.
2. Dùng ảnh thẳng, đủ cả hai cạnh và đáy, ưu tiên PNG đã tách nền. Nhập tên có chữ “điện thoại” hoặc “smartphone” nếu hệ thống chưa xác định được loại. Chọn **Cầm trên tay** để ít nghiêng, hoặc **Minh họa cách dùng** để xem rõ cú xoay. Tự động cũng ưu tiên tư thế này khi nhận ra điện thoại phù hợp.
3. Dùng giọng đọc dài ít nhất 7,6 giây. Ví dụ “Bạn để ý phần nào đầu tiên? Đây là chiếc điện thoại có màn hình màu xanh. Mình cầm lên, rồi nghiêng nhẹ để bạn nhìn rõ phần viền. Còn bạn, bạn thích màu nào hơn?”
4. Xem danh sách cảnh sau khi xuất. Cảnh nhân vật có nhãn **Linh cầm điện thoại**. Khi không đạt kiểm tra ban đầu, ứng dụng báo lý do và dùng cảnh bàn hay ảnh gốc. Nếu mất tiếp xúc lúc dựng, lượt dựng dừng với thông báo. Muốn quay lại luồng cũ, chọn **Tiêu chuẩn**. Nếu thay phiên bản mã, hoàn thành hoặc khôi phục công việc cũ trên đúng phiên bản tạo mốc.

## Khác biệt về chuyển động

Ở đoạn mẫu khoảng 02:56–02:59, người cầm nâng điện thoại đang nằm trong tay, buông tay phụ rồi giữ tương đối yên. Cảnh cận cho thấy ngón cái dọc cạnh phải, các đầu ngón lệch nhau ở cạnh trái, cổ tay đi từ dưới bên phải và đầu máy nghiêng trái. Chỉ dùng phim để quan sát bố cục và nhịp. Không đưa khung phim, giọng hay khuôn mặt trong phim vào dữ liệu huấn luyện hoặc video xuất.

Bản cũ trong `pickup.py` dùng đường tiếp cận của vật dạng tấm, tay từ trái và tư thế kẹp cạnh. `filming.py` đặt điện thoại trên bàn khi có người nói. Vì vậy tăng số vòng học của mô hình tiếp cận cũ không thay đổi cách các ngón ôm máy hoặc cách Linh giới thiệu máy trong cảnh trung.

- `phone_grip.py` kiểm tra độ liên tục của hai cạnh, thân và đáy trên mặt nạ. Hỗ trợ máy đứng có tỉ lệ cao/rộng từ 1,72 đến 2,31. Tọa độ ngón tính theo bề rộng máy, lấy đáy làm mốc. Hai góc tay dùng chung thời gian nâng, nghiêng và giữ. Mốc từ quyết định hành động, các đỉnh năng lượng âm tiết cách nhau ít nhất 0,97 giây điều chỉnh nhẹ cổ tay. Khi chỉ có mốc từ, bỏ qua nhấn giọng.
- `direction.py` và `filming.py` thử góc khác nếu ảnh đầu không dùng được, kiểm tra hai góc tay trước khi nhận, dùng cùng ảnh xuyên suốt cảnh cầm. Các cảnh ảnh gốc vẫn có thể dùng góc khác do người dùng cung cấp. Tùy chọn đặt bàn và không tiếp xúc giữ nguyên.
- `choreography.py` hướng ánh mắt theo vị trí máy trong cảnh trung. `scenes.py`, `movie.py` và `pickup.py` kết hợp nhân vật với cổ tay, cẳng tay và sản phẩm qua phép chiếu chung, kiểm tra độ sâu trước/sau và tránh phơi chồng hai điện thoại khi đổi góc. Dùng tay đã cầm sẵn, không diễn cảnh nhấc máy khỏi bàn rồi đặt lại.
- `static/app.js` phân biệt nhãn cảnh cầm và cảnh bàn. `test_phone_grip.py` kiểm tra cả ảnh ngoài danh mục, biên khung, lời thoại, 5 vị trí tiếp xúc, tình huống bỏ ngón cái, mất tài nguyên và chọn ảnh thứ hai.
- `assets/phone_hand.npz` chứa hai kết cấu da được hiệu chỉnh cho bộ dựng. `checkpoints.versions()` tự ghi nhận hash của tệp này. Khi dựng, không cần tải FLUX hay gọi dịch vụ bên ngoài.

## Kết quả đo

| Tiêu chí | Mặt trước xanh | Mặt lưng Mint |
|---|---:|---:|
| Thời lượng hình, 30 fps | 260 khung · 8,67 s | 286 khung · 9,53 s |
| Khoảng cảnh cận | 2,165–6,734 s | 1,700–6,480 s |
| Khung cận đang cầm, A → B | 67/138 → 138/138 | 70/144 → 144/144 |
| Phần sản phẩm nhìn thấy ít nhất, A → B | 93,15% → 98,14% | 93,08% → 98,16% |
| Mẫu màu kiểm tra ở cảnh cận B | 134 | 140 |
| Trung vị sai khác màu tuyệt đối B trên thang 255 | 2,33 | 2,67 |
| Chênh thời lượng luồng hình và tiếng B | 21,016 ms | 26,008 ms |
| Thời gian chạy thử B, chưa tính đóng gói A/B | 18,673 s | 18,471 s |

Cùng ảnh, mẫu tiếng Piper, mốc cảnh, khẩu hình đã tính, phụ đề và cấu hình mô hình trong từng cặp. Giải mã toàn bộ hai bản dọc mỗi cặp và video ghép ngang bằng FFmpeg. Bản dọc 1080 × 1920, H.264 yuv420p, 30 fps, AAC 48 kHz. Máy thử dùng Core i5-12500H, RAM hệ thống 16.004 MiB, OpenGL Intel Iris Xe. FLUX chạy riêng trên RTX 3050 Laptop 4 GB để chuẩn bị tài nguyên. Không có phí API. Thời gian dựng từng lượt có thể thay đổi theo tải hệ thống.

Tỉ lệ khung đang cầm tăng do thay đổi cách dựng từ nhấc rồi trả về sang cầm suốt cảnh. Phần nhìn thấy ước lượng bằng mặt nạ ở độ phân giải giảm. Năm điểm đo kiểm tra độ phủ da bên cạnh hai viền, không chứng minh bàn tay đúng giải phẫu hay không xuyên vật trong không gian 3D. Chênh thời lượng hai luồng không đo độ khớp của từng âm vị. Chưa có đánh giá người xem độc lập.

## Kiểm thử ngày 28/12/2026

- 205/205 kiểm thử Python đạt, bao gồm 7 kiểm thử mới trong `test_phone_grip.py`. Lần chạy đầu phát hiện lỗi truy cập audio khi chỉ có mốc chữ. Đã sửa, thử thêm trường hợp ảnh đầu không phù hợp và chạy lại toàn bộ.
- 20/20 kiểm thử Node về tải ảnh và tùy chọn đạt.
- `test_restart.py --enhanced` dừng tiến trình con khi đang dựng qua API cục bộ, sau đó khôi phục cùng công việc và dùng lại 120/237 khung. Cảnh cận sau khôi phục đạt 135/135 khung cầm. Đây là thử nghiệm ngắt tiến trình có kiểm soát. Chưa cắt điện thật.
- Khi xem ảnh trích xuất, bản đầu có đường nối tay rõ. Đã sửa cách chuyển màu và nối cẳng tay vào khuỷu. Màu vùng cổ tay vẫn có thể lệch giữa góc trung và góc cận. Ảnh Mint chỉ có 456 × 900 px, có thể hơi mềm nếu xem lớn.

```powershell
python -B -X utf8 -m unittest discover -v
node --test --test-isolation=none test_upload.cjs
python -B -X utf8 test_restart.py --enhanced
```

## Nguồn tài nguyên và giới hạn

Dùng FLUX.2 klein 4B Q4_0 cục bộ với klein-vae, Qwen3-4B-Q4_K_M và sd-cli CUDA. Tạo từ mô tả ở 640 × 896, Euler, 4 bước, CFG 1, giới hạn VRAM 3,2 GiB, RAM 1,6 GiB, VAE tiling 256 × 256. Chọn hai góc từ bảy ảnh thử. Tách da và bỏ phông, máy mẫu và màn hình màu bằng `pilot/bake_phone.py` khi chuẩn bị tài nguyên. Script cần SciPy riêng, chỉ dành cho đúng hai ảnh đã căn chỉnh. Kiểm tra bằng mắt trước khi dùng ảnh tạo lại vì khác phiên bản có thể làm dịch chuyển các ngón. Không gửi dữ liệu ra ngoài hay cập nhật trọng số reach, thân người hoặc môi.

| Ảnh cục bộ | SHA-256 ảnh trước khi tách |
|---|---|
| grip5731.png, cận | `dc510d3509438ae4d372ba3ce377fc0de428aac57fd50de71c34541ffb9f8aa5` |
| grip5732.png, trung | `38ed140121ff4184b6cdd6e442a43b19290525f5779a113438d97d7be2c4d675` |

Mô tả góc cận với seed 5731

```text
Photorealistic high resolution studio stock photo. A close-up of one young adult woman's right hand holding a large modern smartphone, mockup isolated on solid uniform saturated blue studio background. Looking straight at front of upright phone. Entire phone perfectly vertical in portrait orientation. Bright chroma green blank solid screen with a very thin black border. Wrist and forearm extending diagonally to bottom right. Thumb resting against right edge of phone, tips of four curled fingers gripping the left edge in a relaxed staggered row. Palm behind the device. Screen unobstructed. Clean short natural nails, delicate fingers, authentic knuckle creases, peach complexion in soft natural daylight, realistic soft shadows, crisp focus. Nothing else. No jewelry, no face, no text.
```

Mô tả bàn tay dùng trong cảnh trung với seed 5732

```text
Photorealistic high resolution studio stock photo. A close-up of one young adult woman's right hand holding a large modern smartphone, mockup isolated on solid uniform saturated blue studio background. Looking straight at front of upright phone. Entire phone perfectly vertical in portrait orientation. Bright chroma green blank solid screen with a very thin black border. The entire long slender straight forearm extends vertically downward, directly beneath the phone to the bottom center of image. Wrist directly below the palm. The top half of the frame features the phone and bottom half of frame only shows the arm. Thumb resting against right edge of phone, tips of four curled fingers gripping the left edge in a relaxed staggered row. Palm behind the device. Screen unobstructed. Clean short natural nails, delicate fingers, authentic knuckle creases, peach complexion in soft natural daylight, realistic soft shadows, crisp focus. Nothing else. No jewelry, no face, no text.
```

Giới hạn chính là hai góc tay có sẵn. Bộ dựng không tái tạo mặt sau từ mặt trước, không đổi tay, chưa mô phỏng tay phụ buông ra, thao tác chạm vuốt, cầm ngang hoặc đưa lên tai. Nếu cần các thao tác này, cần thêm mẫu tiếp xúc phù hợp và kiểm tra bằng video được phép sử dụng. Không suy ra chất lượng như người thật từ số đo che khuất hay số test đạt.
