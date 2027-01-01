# Nhịp tiếp cận điện thoại · 01/01/2027

## Dữ liệu và phạm vi

Đã huấn luyện cục bộ bằng dữ liệu đưa tay tới vật phẳng (`plank`) của [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset), phiên bản trong [danh mục](../assets/reach_data.json), [giấy phép MIT](../assets/GRASP_LICENSE.txt). Mỗi CSV phải khớp mã băm. Loại quỹ đạo không hợp lệ, kiểm tra trùng mẫu và chia theo người. Sáu người cung cấp 72 quỹ đạo huấn luyện, hai người khác cung cấp 24 quỹ đạo xác thực. Hai người 10 và 11 cung cấp 22 quỹ đạo hồi quy. Dữ liệu của họ đã được dùng để đánh giá các phiên bản Linh trước đây.

Dữ liệu ghi động tác tiếp cận. Quỹ đạo rút tay dùng chiều ngược lại. Không có nhãn vuốt màn hình, đổi tay thực, điểm tựa trên tai hay lực bóp. Mô hình chỉ điều chỉnh thời gian để đưa lòng bàn tay và cổ tay đến vị trí mục tiêu của từng cảnh.

## Cách học và giới hạn

Mô hình gốc là `phone_motion.npz` của Motion 2. Giữ nguyên ba điểm điều khiển ở mỗi đầu của đường Bernstein bậc 60, vùng giữa và bốn kênh ngón. Huấn luyện phần hiệu chỉnh riêng cho các điểm điều khiển còn lại ở hai đầu bằng hồi quy có trọng số Huber trên sai số tiến độ và tốc độ. Cân bằng các chủ thể. Phạt sai phân bậc ba gồm cả lúc nghỉ và áp dụng hồi quy đơn điệu để tránh đảo chiều.

Trong lưới cuối, 15/864 cấu hình đạt trên tập xác thực. Phương án được chọn có 9 điểm mỗi đầu mỗi kênh, tổng 36 hệ số được thay đổi. Chốt trọng số và mã băm bản ghi trước khi đọc tập hồi quy. Chỉ chấp nhận khi sai số trung bình tiến độ và tốc độ cùng giảm, RMS sai phân bậc ba ở 30 và 60 bước cùng giảm trên 3%, sáu độ dài động tác chuẩn đều giảm ít nhất 2% ở 30 fps. Bộ lọc cũng giới hạn tốc độ đỉnh, độ trễ và sai số từng người. Hai lần huấn luyện tạo cùng tệp có SHA-256 `0c0723a9bd2f5e063ae032e7a9e38db8619eb897aa6e360b88a4e76afa6a19e9`.

| Hồi quy trên 22 lần tiếp cận | Motion 2 | Motion 3 |
|---|---:|---:|
| Sai số tiến độ trung bình | 2,72590% | 2,72537% |
| Lòng bàn tay | 2,79494% | 2,79954% |
| Cổ tay | 2,65686% | 2,65119% |
| Sai số tốc độ chuẩn hóa | 0,121446 | 0,121017 |
| RMS sai phân bậc ba ở 30 bước | 0,003017 | 0,002774 |
| RMS sai phân bậc ba ở 60 bước | 0,000758 | 0,000734 |

Sai số vị trí trung bình thay đổi rất ít. Lòng bàn tay tăng 0,0046 điểm phần trăm và người 11 tăng 0,0007 điểm. Mức giảm 8,05% chỉ phản ánh RMS sai phân bậc ba của tín hiệu điều khiển ở 30 bước chuẩn hóa.

Đã đo riêng các hàm thực trong `phone_actions.py` ở 30 fps, gốc thời gian tại khung hình chứa mốc của động tác. Mức giảm RMS sai phân bậc ba của hai kênh tiến độ là 2,37% cho tay đến, 5,62% cho tay rút khi đổi tay, 2,96% cho tiếp cận và rời màn hình, 4,90% cho nâng và hạ máy ở tai. Với 16 độ lệch mốc đều nhau trong một khung hình, cả bốn tín hiệu đều giảm từ 2,37% đến 9,62%. Chưa có đánh giá của người xem. Không thể suy ra độ thật của ngón tay từ chỉ số này.

## Tái lập trên PowerShell

Từ thư mục gốc, đặt `$csv` tới thư mục chứa 20 CSV đã xác minh. Môi trường huấn luyện cần NumPy và SciPy. Tập hồi quy chỉ được đọc sau khi đã chốt lựa chọn.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$out = Join-Path $env:TEMP ("LinhPhoneTiming-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_phone_timing $csv $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_phone_timing $csv $out --historical $lock
python -B -m unittest -v test_phone_timing
```

Khi dựng, cả `LINH_ACTIONS=3` và `LINH_KINETIC=1` phải bật để dùng phần hiệu chỉnh. Chuyển về Motion 2 để dùng quỹ đạo cũ. Không cài đè trọng số trong lúc huấn luyện.