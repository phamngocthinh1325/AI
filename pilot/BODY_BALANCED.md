# Phối hợp thân và cổ, ngày 31/12/2026

Trọng số `assets/coupling_balanced.npz` dùng 35 đầu vào ở 30 Hz để dự đoán ba góc thân và ba góc cổ. Đầu vào gồm ba góc đầu và hai mức nâng tay, lấy ở bảy mốc trong khoảng ±10 khung. Cảnh cần gọi `coupling.Follow` mới nhận được kết quả. Không có nhãn chuyển động ngón tay, tóc hoặc cơ mặt trong bộ dữ liệu này.

Dữ liệu của [CMU Graphics Lab](https://mocap.cs.cmu.edu/), hỗ trợ bởi NSF #0196217. Dùng tám [tệp BVH của dự án](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871/data) đã xác minh SHA-256. Chỉ người 18 dùng để huấn luyện và chọn cấu hình. Người 19 đã được dùng để kiểm tra các phiên bản trước nên chỉ dùng để phát hiện hồi quy. Mỗi người có bốn đoạn với 522, 59, 452 và 478 khung sau khi chuyển từ 120 xuống 30 Hz.

## Phương pháp và giới hạn

Bản thử trước giảm biên độ dự đoán ở cả hai vùng. Lần này huấn luyện phần thay đổi so với hồi quy ridge gốc. Giới hạn tổng thay đổi trọng số trên bảy mốc bằng 0 đối với từng cặp kênh vào và ra. Nhờ vậy, với tín hiệu đứng yên, đáp ứng giữ nguyên trong sai số số học. Khi chuyển động, hàm mất mát tính cả góc và hai bậc sai phân theo thời gian, tách riêng từng đoạn. Sau khi khớp lại, 154 trong 210 hệ số thay đổi quá 0,000001.

Xác thực chéo bốn lượt, mỗi lượt giữ nguyên một đoạn để đo, chỉ phản chiếu ba đoạn huấn luyện. Khớp lại đối chứng ở từng lượt. 156 trên 360 cấu hình đạt điều kiện. Tổ hợp được chọn gồm ridge 0,5, phạt đầu vào khác trục 32 và tay 100, hệ số nhân sai phân bậc một và hai lần lượt là 20 và 4. Chốt `selection.json` và tệp NPZ trước khi đọc dữ liệu người 19. Chỉ đánh giá một ứng viên trên người 19.

## Hồi quy trên người 19

Mỗi đoạn trọng số ngang nhau. Góc giới hạn tính qua cùng hàm tanh của bộ dựng. Mỗi vùng lấy trung bình ba trục.

| Đại lượng | Thân gốc → mới | Cổ gốc → mới |
|---|---:|---:|
| MAE góc sau giới hạn (°) | 2,7222 → 2,6873 | 3,4664 → 3,4324 |
| MAE sai phân bậc một (°/khung) | 0,4936 → 0,4740 | 0,6591 → 0,6329 |
| MAE sai phân bậc hai (°/khung²) | 0,4265 → 0,3995 | 0,5037 → 0,4862 |
| MAE góc thô (°) | 2,7649 → 2,7333 | 3,3610 → 3,3176 |
| Biên độ trung bình dự đoán (°) | 1,6739 → 1,7220 | 2,8433 → 2,9096 |

Sai số sai phân cả hai bậc giảm trên cả bốn đoạn. Sai số góc giới hạn tăng 0,32% ở thân và 0,74% ở cổ trên đoạn 08. Khi lấy trung bình theo từng khung, sai số góc giới hạn giảm từ 3,0429° xuống 3,0327° ở thân và từ 3,6392° xuống 3,6295° ở cổ. Sai số góc thô cổ tăng từ 3,5886° lên 3,5895° (+0,026%). Bản mới đạt điều kiện đặt trước ở cả hai cách tính. Sai số góc trung bình được tăng tối đa 0,5%, sai số sai phân phải giảm ít nhất 0,5%, thay đổi biên độ tối đa 4%, sai số từng đoạn tăng tối đa 4% và điểm tổng hợp phải cải thiện. Chưa có đánh giá người xem.

## Tái lập trên Windows

Cần Python có NumPy, SciPy và thư mục dữ liệu `$data` chứa các tệp từ `18_08.bvh` đến `19_11.bvh`. Chạy tại thư mục gốc. Không ghi đè mô hình đang chạy. Lệnh cuối kiểm tra hồi quy một lần trên ứng viên đã chốt.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$out = Join-Path $env:TEMP ("linh-coupling-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_body_balanced $data $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_body_balanced $data $out --historical $lock
```

Hai lần huấn luyện ngoại tuyến trên CPU một luồng mất 1,624 và 1,831 giây đến khi chốt lựa chọn. Lần lặp dùng tối đa 66,75 MiB bộ nhớ vật lý trong tiến trình Python. Hai lần thu được tệp trọng số giống hệt nhau, SHA-256 `6cef2934ce92eeb2fb2d33eff06001fee73f63613061869226b08a9cd1c555ec`. Đã kiểm tra tư thế trung tính, đối xứng trái phải, giới hạn góc và đáp ứng tĩnh. Độ sai khác lớn nhất của tổng hệ số trên bảy mốc là 9,31 × 10⁻⁹.
