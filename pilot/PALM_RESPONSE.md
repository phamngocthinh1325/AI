# Phản ứng của bàn tay trái khi nâng cẳng tay

Ngày 01/01/2027 · **Loại khỏi bộ dựng.** Mô hình nhận tín hiệu hướng cẳng tay và dự đoán phần thay đổi của góc cục bộ quanh trục Y tại khớp `LeftFingerBase`. Đây là một thông số định hướng phần gốc các ngón ở bàn tay tự do. Không có nhãn tiếp xúc với điện thoại hay độ co của từng ngón. Thử nghiệm trước trong `train_wrist.py` dự đoán một đại lượng khác, góc xoay của khớp `Hand` quanh trục X.

## Phương pháp

Dùng tám tệp BVH [CMU Graphics Lab](https://mocap.cs.cmu.edu/) đã đối chiếu mã SHA-256 theo `pilot.train_body.DIGESTS`. Nguồn và ghi công trong [báo cáo thân và cổ](BODY_BALANCED.md). Chỉ sử dụng tay trái. Kết hợp phép xoay các khớp vai, cánh tay và cẳng tay để lấy hướng cẳng tay trong hệ trục thân trên. Lọc tín hiệu và lấy mẫu từ 120 xuống 30 Hz. Trừ tư thế trung bình cục bộ theo cửa sổ Gaussian có độ lệch chuẩn 8 khung hình. Làm giống nhau trên hướng cẳng tay và góc mục tiêu, riêng từng đoạn. Đối chứng dự đoán phần thay đổi bằng 0.

Hồi quy ridge sử dụng bảy mốc thời gian từ −6 đến +6 khung hình. Giới hạn đầu ra ở ±0,17 radian và lọc đối xứng năm mốc. Cần có khung tương lai, phù hợp với việc tính chuyển động trước khi dựng. So sánh 80 cấu hình với bốn lượt xác thực chéo trên người 18. Mỗi lượt giữ trọn một đoạn để đánh giá. Các đoạn có trọng số bằng nhau.

Điều kiện nhận yêu cầu giảm sai số góc từ 3% trở lên, không tăng sai số sai phân bậc một và tăng tối đa 1% ở bậc ba. Ít nhất ba trong bốn đoạn phải giảm sai số góc. Mỗi đoạn được tăng tối đa 10%, 8% và 4% tương ứng. 77 cấu hình qua xác thực. Cấu hình có tổng mức cải thiện cao nhất dùng hướng X và Y, ridge 0,008, không phạt sai phân lúc huấn luyện. Khớp lại trên bốn đoạn rồi chốt lựa chọn trước khi kiểm tra hồi quy trên người 19 đã từng được dự án dùng để đánh giá.

| Sai số tuyệt đối trung bình | Xác thực người 18 | Hồi quy người 19 |
|---|---:|---:|
| Góc động (độ) | 2,6670 → 2,2989 | 2,4800 → 2,6011 |
| Sai phân bậc một (độ/khung) | 1,1282 → 1,0450 | 1,1923 → 1,2191 |
| Sai phân bậc ba (độ/khung³) | 1,2419 → 1,2385 | 1,8430 → 1,8431 |
| Đoạn cải thiện về góc | 4/4 | 1/4 |

Sai số góc giảm 13,80% trên người 18 nhưng tăng 4,88% trên người 19. Sai số sai phân bậc một tăng 2,25% và bậc ba tăng 0,0097% trên người 19. Kết quả cho thấy hướng cẳng tay chưa dự đoán ổn định phần xoay ở gốc các ngón trên một người khác. Không đưa trọng số vào `assets` hay điều chỉnh tiếp theo kết quả người 19. Muốn thử tiếp cần dữ liệu từ nhiều người, có nhãn tư thế bàn tay và thao tác hướng về vật cụ thể.

## Tái lập cục bộ

Trong PowerShell ở thư mục gốc đã có NumPy và SciPy, đặt `$data` thành đường dẫn đến thư mục chứa các tệp `18_08.bvh` đến `19_11.bvh`.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$out = Join-Path $env:TEMP ("LinhPalm-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_palm_response $data $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_palm_response $data $out --historical $lock
```

Hai lần chạy xác thực trên máy đã cho cùng mã SHA-256 của `selection.json` là `1fa7924eafab82837542487f918be83f89ab40e51d93a38387929b9bb4b71385`, của tệp trọng số thử là `c31ac8435a9fc7a86643d3bc3aa7fde33146ed249eff1f11505ae1eebdbecf02`. Đã đánh giá hồi quy một lần. Chương trình chỉ ghi dữ liệu vào thư mục thí nghiệm và không ghi đè kết quả hồi quy.
