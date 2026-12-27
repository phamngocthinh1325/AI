# Cầm nắm thử nghiệm trên CPU

`LINH_REACH_MODEL=trial` bật bộ trọng số `assets/reach_trial.npz`. Mặc định vẫn là `best`. Đặt biến trong PowerShell trước khi khởi động ứng dụng.

```powershell
Set-Location D:\ATN\AI
$env:LINH_REACH_MODEL = "trial"
python -B ai.py
```

Để quay lại, dừng ứng dụng, đặt `$env:LINH_REACH_MODEL = "best"` rồi khởi động lại. Hoàn tất các video đang dựng trước khi đổi bản. Các đường chuyển động được lưu trong bộ nhớ của tiến trình. Checkpoint lưu tên mô hình, mã băm mã nguồn và các tệp NPZ. Lượt dựng bị gián đoạn chỉ tiếp tục với cùng phiên bản và cấu hình. Nếu tệp thử nghiệm thiếu hoặc sai SHA-256, cảnh cần mô hình sẽ báo lỗi.

## Phần thực sự thay đổi

- Dựa trên `reach_best.npz`, giữ nguyên hai kênh tiến tới vật và cổ tay cùng điểm tiếp xúc cuối. Mỗi nhóm hình dạng có một hàm hiệu chỉnh cho độ mở của bốn ngón tay, học từ quỹ đạo đo được. Mô hình áp dụng trong lúc tiếp cận và rút tay. Khi vật đã được nhấc, các ngón giữ nguyên tư thế tiếp xúc.
- `pickup.py` dùng các nhóm đại diện cho điện thoại, mỹ phẩm, đồng hồ, hộp và quai túi. `filming.pad_motion` dùng một kênh độ mở của nhóm cốc để điều chỉnh thời điểm chạm đệm tai nghe.
- Mô hình này không học mặc áo, không tạo góc nhìn mới và không thay hình học bàn tay. Sai số quỹ đạo không đo được mức độ giống người thật của video.

## Tái lập khi đã có dữ liệu

Dùng 20 CSV gốc của [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset) tại commit `83fa3bdcdda37b5f80978fc7f8c17a1de04dfc7b`. Xem [giấy phép MIT](../assets/GRASP_LICENSE.txt) và [bảng kiểm tệp](../assets/reach_data.json). Không dùng video tham chiếu làm dữ liệu huấn luyện. Lệnh dưới chạy trong thư mục dự án, với đường dẫn CSV thay bằng thư mục đã có trên máy.

```powershell
$data = "D:\datasets\grasp"
$out = Join-Path $env:TEMP ("Linh-Reach-" + [Guid]::NewGuid().ToString("N"))
python -B -m pilot.train_aperture $data $out
Get-FileHash (Join-Path $out "reach_aperture_trial.npz")
Get-FileHash assets\reach_trial.npz
```

Lệnh kiểm tra từng CSV, chia theo người, dừng nếu phát hiện quỹ đạo trùng, khớp hồi quy có trọng số và phạt sai phân bậc hai. Trong chín cấu hình, tập xác thực chọn ngưỡng Huber 0,35 cm và hệ số ridge 0,0003. Tiêu chí lấy trung bình theo người, mỗi loại sai số thô và sau neo chiếm 50%. Chương trình chốt lựa chọn trong `selection.json` trước khi chấm tập kiểm tra, ghi thêm `metrics.json`, `controls.json` và NPZ vào thư mục mới. Không tự thay trọng số của ứng dụng.

Lần tái lập trên Windows với Python 3.13.3, NumPy 2.5.2, SciPy 1.18.1 mất 13,009 giây cho nạp dữ liệu và khớp mô hình. SHA-256 của NPZ trùng bản đã kiểm tra `eb9d23879d3e85280e24ce18551a02141029dd9449b365761a8c9cef1df457b9`. Thay đổi thư viện số hoặc cách đóng gói có thể thay đổi mã băm.

## Kết quả đo

Sai số tuyệt đối trung bình của độ mở ngón tay tính bằng cm. Cột sau neo áp dụng ràng buộc điểm cuối và giới hạn biên độ của bộ dựng.

| Tập | Người | Lượt | Thô best → trial | Sau neo best → trial |
|---|---|---:|---:|---:|
| Huấn luyện | 0, 1, 4, 5, 6, 7 | 432 | 1,03814 → 1,02541 | 1,05359 → 1,03834 |
| Xác thực | 8, 9 | 144 | 0,97862 → 0,96413 | 0,94473 → 0,92763 |
| Kiểm tra hồi quy | 10, 11 | 141 | 0,98765 → 0,96495 | 1,01426 → 0,98900 |

Trên tập xác thực, sai số thô tăng ở nhóm thanh (`bar`, +0,0253 cm) và tấm (`plank`, +0,0638 cm). Trên tập kiểm tra, sai số tiếp cận vẫn là 3,64285%. Hai người ở tập kiểm tra từng được dùng để đánh giá mô hình cũ. Cần thêm người mới và đánh giá video trước khi cân nhắc đổi mặc định.

## Kiểm thử

```powershell
$env:LINH_REACH_MODEL = "best"
python -B -m unittest -v test_reach_trial test_phase2.Training
$env:LINH_REACH_MODEL = "trial"
python -B -m unittest -v test_phase2.Training test_pickup test_grasp_v3
```

Đạt 9/9 và 12/12 theo từng lệnh. Lệnh thứ hai có kiểm tra OpenGL. So sánh quỹ đạo của toàn bộ sáu nhóm với commit `8cfa6af` cho kết quả giống hệt từng phần tử ở cả `best` và `base`. Khi ép dùng `base`, 5/6 kiểm tra bổ sung đạt. Kiểm tra cũ `test_frozen_wrist_and_grasp_conditioning` yêu cầu biến thiên theo nhóm lớn hơn 0,02 trong khi `base` dùng chung quỹ đạo cho mọi nhóm. Độ lệch chuẩn tối đa vẫn là 1,11 × 10⁻¹⁶ ở cả hai phiên bản. Giữ nguyên kiểm tra và mô hình gốc.
