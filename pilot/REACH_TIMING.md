# Nhịp tiếp cận sản phẩm · 01/01/2027

Mô hình nền trong `assets/reach_best.npz` cho cùng một đường tiến tay ban đầu ở sáu loại vật. Bộ dựng sau đó thay đổi đồng hồ của đường này. Chẳng hạn, khi xét riêng nội suy Bernstein, sai số tiến độ trên tập xác thực của chai là 3,48%. Sau khi áp dụng thêm `pickup._travel` như lúc dựng thật, sai số tăng lên 5,16%. Với hộp, sai số tăng từ 2,60% lên 4,59%.

## Huấn luyện

`pilot/train_reach_timing.py` giữ lớp đặc trưng tanh, học thêm bốn ma trận 40 × 2 cho lòng bàn tay và cổ tay của bốn nhóm. Tách phần tuyến tính nối hai đầu để hiệu chỉnh luôn bằng 0 ở mốc bắt đầu và tiếp xúc. Hàm mất mát tính sai số vị trí, tốc độ và sai phân bậc ba có cả đoạn nghỉ. Tạo dự đoán theo chính đường thời gian của cảnh cận hoặc cảnh tay điều chỉnh đệm tai. Các mốc cổ tay và bàn tay ở đệm tai được đo riêng theo đồng hồ tương ứng, duy trì độ trễ 55 ms.

Dùng dữ liệu [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset) theo [danh mục và mã băm](../assets/reach_data.json), [giấy phép MIT](../assets/GRASP_LICENSE.txt). Mỗi nhóm dùng 72 quỹ đạo huấn luyện từ sáu người và 24 quỹ đạo xác thực từ hai người khác. Mỗi người được tính trọng số bằng nhau. Trong 192 cấu hình thử mỗi nhóm, chai có 35 cấu hình đạt, hộp 35, thanh 12, cốc 125. Một cấu hình cốc bị loại ngay do vi phạm quỹ đạo.

Chốt trọng số và mã SHA-256 của kết quả xác thực rồi mới dùng dữ liệu người 10 và 11 cho kiểm tra hồi quy. Những người này đã xuất hiện trong các đợt kiểm tra trước. Điều kiện nhận gồm giảm tối thiểu 0,5% sai số tiến độ và tốc độ, giảm ít nhất 3% RMS sai phân bậc ba tại cả ba mật độ 20, 30 và 60 bước, giới hạn tăng sai số mỗi người ở 0,02 điểm phần trăm, không tăng tốc độ đỉnh quá 2% và giới hạn lệch giữa tay và cổ tay.

## Hồi quy

| Nhóm | Quỹ đạo | MAE tiến độ cũ → mới | Giảm sai số tốc độ | Giảm RMS sai phân bậc ba ở 30 bước |
|---|---:|---:|---:|---:|
| Chai | 24 | 5,458% → 4,546% | 26,68% | 12,34% |
| Hộp | 23 | 5,408% → 4,611% | 26,39% | 6,93% |
| Thanh | 24 | 5,825% → 4,857% | 21,54% | 4,64% |
| Cốc | 24 | 8,375% → 5,362% | 46,59% | 14,01% |

Hai lần huấn luyện đều tạo trọng số SHA-256 `61014992bacdfb3958bba335d2ffd9da8efb97196840c2490dab093a9e76be53`. Tệp `assets/reach_timing.npz` chứa 320 hệ số. Bốn kênh độ mở ngón không thay đổi. Thanh dùng làm mẫu cho quai túi và đồng hồ. Cốc chỉ là mẫu thời gian cho cảnh chạm đệm tai. Không có nhãn đeo tai nghe, lực cầm, nâng vật hay di chuyển cổ tay khi đã cầm. Các sai số trên tính theo thời gian chuẩn hóa của chuyển động, không thể quy đổi trực tiếp ra điểm độ chân thực.

## Tái lập trên PowerShell

Từ gốc dự án, đặt `$csv` thành đường dẫn tới thư mục chứa 20 CSV đã xác minh. Sau khi kiểm tra bản ghi lựa chọn, đánh giá một lần trên tập hồi quy.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$out = Join-Path $env:TEMP ("LinhReachTiming-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_reach_timing $csv $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_reach_timing $csv $out --historical $lock
```