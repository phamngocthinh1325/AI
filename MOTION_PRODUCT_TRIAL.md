# Linh Studio · Biểu cảm và tương tác sản phẩm

Nhánh `feat/presenter-product-motion` tách từ `8cfa6af`. Bản thử ngày 27/12/2026, chạy ngoại tuyến trên Windows với Python 3.13.3. Không gửi ảnh hay giọng ra ngoài. Chi phí API và GPU thuê bằng 0. Giữ giao diện, hợp đồng upload, giọng đọc, lịch phụ đề, mặc định Tiêu chuẩn và trọng số `best`.

## Xem thử trên máy

Các video và nhật ký đo trong `output\pilot\shirt\motion-integration-01` được lưu cục bộ, không đi kèm bản sao Git. Mở `So-sanh.mp4` để xem hai bản một lượt, bên trái trước và bên phải sau. Dùng `Sau.mp4` để xem bản dọc. Cảnh quay thử điện thoại có trong `Mint-trial.mp4`. Các bản giao có nhãn “Nội dung tạo bằng AI” và “Quảng cáo” cùng metadata do bước đóng gói FFmpeg thêm. Không đổi nhãn mặc định của ứng dụng.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:LINH_REACH_MODEL = 'best'
python -B ai.py
```

Mở [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo). Chọn **Chuyển động → Nâng cao** và **Minh họa cách dùng**. Tắt tự tạo khi tải ảnh nếu muốn đặt thông tin trước. Dùng ảnh đầu chụp chính diện, thấy trọn hai tay áo hoặc cả hai tròng và cầu kính. Các ảnh sau chỉ dùng làm góc chụp bổ sung. Với áo mẫu chọn nhóm áo, nhập “Áo thun đỏ sao vàng”, dùng `source.png`, `voice.srt` và `voice.wav` trong `output\pilot\shirt`, bật phụ đề và tắt nhạc. Chất lượng xuất tiêu chuẩn là 1080 × 1920.

Để thử riêng chuyển động ngón tay, dừng ứng dụng sau khi các lượt dựng cũ hoàn tất, đặt `$env:LINH_REACH_MODEL = 'trial'` rồi chạy lại `python -B ai.py`. Dùng `assets\mint.png`, nhóm đồ công nghệ, tên “Điện thoại Mint”, với lời đọc có từ “cầm” dài ít nhất 7,6 giây và ảnh đủ rõ. Đổi lại `best` và khởi động lại để hoàn tác. Mô hình chọn theo tiến trình cho mọi cảnh có dùng mô hình cầm. Chỉ khôi phục lượt dựng bị ngắt bằng cùng mã, tài nguyên và cấu hình. Ở lần mở kế, chọn tiếp tục trong phần khôi phục. Khi phiên bản khác nhau, dùng đúng phiên bản cũ để hoàn tất hoặc tạo lượt dựng mới.

## Thay đổi

| Mã nguồn | Nguyên nhân và cách xử lý |
|---|---|
| `motion.py` · `spoken_phrases`, `performance` | Ranh giới dòng chữ có thể nằm giữa câu hoặc kéo qua khoảng nghỉ. Dùng dấu câu, nhịp từ và âm thanh thực để đặt phản ứng mắt, lông mày, độ nghiêng đầu và nhịp thở. Không sửa chữ, âm thanh hay tín hiệu môi. |
| `choreography.py` · `pause_blinks`, `Choreography` | Các góc từng dùng đồng hồ chớp mắt riêng. Dùng chung lịch, ưu tiên khoảng nghỉ đủ dài. Chặn nhắm mắt đúng lúc trở lại từ cảnh chỉ có sản phẩm. |
| `movie.py` · `motion_tracks`, `_dissolve` | Truyền lịch vào các góc Nâng cao. Cắt thẳng ở mốc lời thoại giữa cảnh mặc và ảnh sản phẩm vì trộn hình từng tạo hai logo khác vị trí. |
| `garment_fit.py` · `_outline`, `fit` | Cách cũ ép ảnh áo thành hình vuông rồi co giãn toàn dòng, làm bè họa tiết và phủ tay. Đo thân áo qua mặt nạ, giữ tỷ lệ vùng giữa, co biên về đường may, lấy sáng và nếp vải từ ảnh Linh. |
| `eyewear_fit.py` · `_axis`, `fit` | Thay khung cố định 350 × 133 bằng kiểm tra cầu kính, hai tròng và độ nghiêng. Co đều theo hai chiều, căn theo đường mắt. |
| `scenes.py` · `on_body` và `filming.py` · `_wear_views`, `arrange` | Dùng lại cùng ảnh đã căn ở góc vừa, cận và kết. Tránh xen cảnh người mặc trang phục mặc định. Từ chối khi ảnh Linh thay đổi, hình dáng thiếu tin cậy hoặc chế độ không cho đeo. Khi đó dùng góc sản phẩm phù hợp. |
| `filming.py` · `arrange` | Danh sách mốc phụ đề từng ghi đè biến cấu hình. Tái hiện ở đoạn 10,2 giây, từ “cầm” tại 3,85 giây. Không có mốc 8,4 giây làm mất thông tin cầm ở Nâng cao. Có mốc này khiến Tiêu chuẩn gặp `UnboundLocalError`. Tách hai biến và kiểm thử cả bốn trường hợp. |
| `reach_model.py`, `assets/reach_trial.npz`, `pilot/train_aperture.py` | Lựa chọn bộ trọng số học bù độ mở bốn ngón, xác minh đúng tệp trước khi dùng. Xem [dữ liệu, phương pháp, cách train và giới hạn](pilot/REACH_TRIAL.md). |

## Nguồn dữ liệu và giới hạn

- Xem 12 khung rải đều mỗi phim và 4 đoạn × 84 khung mỗi phim. Quan sát cách ánh mắt chuyển trước khi quay đầu, tay tạm dừng khi đổi hướng, nhịp chuyển từ sản phẩm về người nói. Không dùng hình, tiếng hoặc nhận diện trong phim để train hay dựng video. Nhật ký cục bộ nằm ở `output/pilot/shirt/motion-preview-02/lab/observations.json`.
- Đo ở hai câu hỏi trên bản thu áo đỏ, tín hiệu chuyển mắt đạt đỉnh trước độ nghiêng đầu 5 khung ở 30 fps. Đây là giá trị điều khiển. Một lần chớp mắt chuyển từ 6,509 về 6,098 giây. Lần ở 11,900 giây giữ nguyên để tránh nhắm mắt khi cắt trở lại lúc 11,52 giây. Không có phép đo độ lệch từng âm vị hoặc điểm người xem.
- Bộ ảnh mặc áo vẫn là 2.5D, dùng chân dung Linh 941 × 1672 và ảnh trước áo tay ngắn. Không suy ra mặt sau, chuyển động kéo vải, mặc áo liên tục hay thay dáng người. Phần cổ dùng vải dưới nhãn để tránh chiếu nhãn lên cổ người. Viền tay, hình in sát cổ hoặc sát sườn, họa tiết toàn thân, chất liệu và phom thực tế có thể sai. Bộ lọc hình học không thể xác nhận hướng trước sau từ một ảnh. Kính mới thử bằng ảnh tổng hợp. Chưa có mô hình đeo và dùng tùy ý cho tất cả sản phẩm.
- Chỉ bộ điều chỉnh độ mở ngón được train từ dữ liệu chuyển động. 20 CSV có giấy phép MIT, chia theo người thành 432/144/141 lượt. Sai số trung bình trước neo trên tập kiểm tra hồi quy từ 0,98765 còn 0,96495 cm. Hai nhóm hình dạng và ngón trỏ trên tập xác thực kém hơn. Không thay mặc định. Không train Wan, mô hình khuôn mặt hay giọng. Video tạo sinh thử riêng trong `motion-preview-02` dùng các cảnh chọn thủ công, chưa được tự động hóa trong ứng dụng.

## Kiểm thử và tái lập

Bốn tệp mới `test_expression_timing.py`, `test_eyewear_fit.py`, `test_garment_fit.py`, `test_reach_trial.py` bao phủ lịch biểu cảm, hình học kính, biên áo và hình in, lựa chọn góc, mất cấu hình cầm, trọng số và khả năng trở lại bản cũ. Dùng môi trường đã cài theo README.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:LINH_REACH_MODEL = 'best'
python -B -X utf8 -m unittest discover -v
node --test --test-isolation=none test_upload.cjs
$env:LINH_REACH_MODEL = 'trial'
python -B -X utf8 test_restart.py --enhanced
$env:LINH_REACH_MODEL = 'best'
```

Kết quả với bản cuối gồm 165/165 bài Python trong 71,612 giây, 20/20 bài Node và bài ngắt tiến trình thật có khôi phục. Lượt thử qua Flask test client với ảnh, giọng và SRT đã hoàn thành 8 bước, đọc lại được MP4, SRT và ảnh bìa bằng HTTP Range. Bài thử API này chạy trước lần tinh chỉnh điểm cắt cuối. Chế độ `base` cũ khi ép chọn riêng đạt 5/6 phép kiểm bổ sung vì một phép đòi quỹ đạo theo nhóm. Đã so với bản gốc, hành vi đó có từ trước. Không bỏ hay nới kiểm thử.

### Kết quả trên video đã đóng gói

Cùng ảnh áo đỏ, 4 câu phụ đề và lời thu 15,12 giây, cùng `presentation=demo`, `motion_quality=enhanced`, `product_interaction=demonstrate`, mức tự nhiên. Hai lần dựng trực tiếp bằng `movie.render` lần lượt 20,74 và 15,92 giây, chưa tính đóng nhãn. Đây là hai lần chạy đơn lẻ, không phải phép đo tăng tốc. Trên máy có 16.004 MB RAM và RTX 3050 Laptop 4 GB, lượt ghi checkpoint báo OpenGL Intel Iris Xe và ONNX CPU. Tài nguyên máy thay đổi giữa các lượt.

| Cảnh, giây | Khung | IoU trước | IoU sau | Quan sát |
|---|---:|---:|---:|---|
| 0–3,44 | 104 | 0,5289 | 0,8794 | Giữ đường viền vai và cánh tay |
| 3,44–7,44 | 120 | 0,5337 | 0,8853 | Chỉ cổ áo, tránh kéo rộng hình in |
| 7,44–11,52 | 122 | 0,9474 | 0,9481 | Ảnh gốc, bỏ chồng hình |
| 11,52–15,12 | 108 | 0,5279 | 0,8795 | Cùng áo, tránh nhắm mắt ngay khi trở lại |

IoU là trung vị tỷ lệ giao trên hợp của mặt nạ ngôi sao so với ảnh nguồn, sau căn tâm và chuẩn hóa diện tích bằng `pilot.starcheck.detect` ở 288 × 512. Đếm đủ năm cánh trên 453/454 khung trước và 454/454 khung sau. Phép đo này chỉ xét hình in cụ thể. Màu và logo sản phẩm khác cần kiểm tra riêng. Hai bản 1080 × 1920 H.264, yuv420p, 30 hình/giây, AAC 48 kHz. Bản sau 10,49 Mbps. Chênh thời lượng luồng khoảng 13 ms. Âm thanh giải mã khớp giữa hai bản và bản đối chiếu. Chữ và thời gian SRT do ứng dụng xuất khớp sau chuẩn hóa xuống dòng. Bản giao dùng lại nguyên byte SRT nguồn.

Bài thử điện thoại Mint với `trial` dừng riêng tiến trình sau hai khối, mở lại cùng mã job, dùng lại 120/237 khung và hoàn tất 8 bước. Trong 135 khung cận có 65 khung nâng vật, mức hiển thị thấp nhất theo bộ dựng 91,60%. Chênh thời lượng 30 ms. Chuỗi ít thay đổi dài nhất 3 cặp. Video điện thoại ở 720 × 1280, 30 fps. Cảnh cầm dùng tay mẫu và vật phẳng nên vẫn có thể thấy tư thế cứng và chuyển cảnh giữa lòng bàn tay với mặt bàn. Bản thử chưa có người chấm mù. Không coi các chỉ số này là bằng chứng chuyển động giống người thật.
