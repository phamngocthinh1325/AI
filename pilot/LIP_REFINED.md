# Huấn luyện lại bộ điều chỉnh khẩu hình tiếng Việt

Ở bản `trial`, sai số trung bình trước khi lọc khá thấp nhưng sau khi lọc, hai kênh tròn và khép môi kém hơn `base`. Lần này dùng cả sai số sau bộ lọc chuyển động, mô hình hội thoại và các ràng buộc khép hàm để điều chỉnh mục tiêu huấn luyện. Các mốc âm hai môi vẫn phải đóng hàm hoàn toàn.

Dùng bộ đặc trưng Piper ngoại tuyến giữ từ đợt trước. Có 88 câu huấn luyện (66.979 mốc), 12 câu xác thực (7.534 mốc) và 16 câu kiểm tra hồi quy (10.020 mốc). Mỗi câu có ba cách đọc, cùng một giọng. Không tổng hợp lại giọng, không dùng phim hay giọng khách hàng. Chạy CPU một luồng, giữ nguyên mạng gốc và mô hình hội thoại. Hồi quy ridge thay đổi 978 hệ số của bộ điều chỉnh so với `trial`, gồm cả độ lệch. Tệp NPZ v1 vẫn chứa ma trận 172 × 6 và sáu độ lệch.

Đã thử 26 cấu hình, gồm các lượt thăm dò hệ số chung và các mức riêng cho từng kênh. Chọn theo tập xác thực. Chặn khi có kênh trước lọc vượt 94% sai số của `base`, khi một kênh sau lọc kém hơn hai bản trước, khi sai số thay đổi giữa các mốc tăng, mức cải thiện trung bình sau lọc dưới 3% hoặc hàm không khép hết ở mốc hai môi. Có 10 cấu hình đạt. Cấu hình chỉ số 24 có sai số trung bình sau lọc trên tập xác thực thấp nhất trong số đó, đạt 0,028337 so với 0,034629 ở `base`. Lưu lựa chọn và mã kiểm tra trước khi đánh giá hồi quy duy nhất một bộ trọng số. Bước hồi quy chặn từng kênh trước lọc theo ngưỡng của `base` và giữ các điều kiện còn lại.

| Đo trên 48 đoạn kiểm tra | base | trial | refined |
|---|---:|---:|---:|
| MAE trước lọc | 0,015303 | 0,008204 | 0,013433 |
| MAE sau lọc | 0,033798 | 0,032969 | 0,027688 |
| MAE thay đổi giữa hai mốc | 0,010140 | 0,010102 | 0,008844 |
| Há hàm sau lọc | 0,099727 | 0,098850 | 0,093528 |
| Tròn môi | 0,026433 | 0,027419 | 0,022133 |
| Giãn môi | 0,037142 | 0,034080 | 0,025790 |
| Khép môi | 0,012705 | 0,013409 | 0,009952 |
| Lộ răng | 0,020793 | 0,020777 | 0,013441 |
| Thu môi dưới | 0,005985 | 0,003281 | 0,001287 |
| Mốc hai môi khép hàm | 455/455 | 455/455 | 455/455 |

Sau lọc, MAE giảm 18,08% so với `base`. Trước lọc, MAE vẫn cao hơn `trial`. Đã dùng lại tập hồi quy từ lần trước. Mục tiêu của `train_lips.targets` là bộ giá trị điều khiển do tác giả đặt ra. Số liệu này chưa đo trực tiếp môi người thật, độ khớp môi khi ghép giọng ngoài, chất lượng ảnh hay đánh giá của người xem.

## Tái lập bằng PowerShell

Chạy từ thư mục dự án đã cài đặt, có các tệp `data.json`, `train.npz`, `validation.npz`, `test.npz` cục bộ. Sau khi chọn, kiểm tra `selection.json`. Nếu `chosen` rỗng thì dừng. Chỉ mở tập hồi quy với đúng mã lựa chọn được chốt.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$data = 'output\pilot\offline-training-01\lips'
$out = Join-Path $env:TEMP ("Linh-lip-refit-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_lip_refined $data $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_lip_refined $data $out --historical $lock
```

Ba lần huấn luyện và chọn mất 8,47, 8,55 và 8,65 giây. Ở lượt cuối, tiến trình đạt đỉnh 66,66 MiB bộ nhớ làm việc. Tệp trọng số trùng từng byte ở cả ba lượt. Mã SHA-256 của `articulation_refined.npz` là `30b42d7181c4f5c4cfe68b037dfc278d267c36ab616559440bc11b59dbcfd276`. Thời gian chạy trong JSON khác nhau nên mã của tệp lựa chọn có thể khác.
