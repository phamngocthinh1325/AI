# Khẩu hình tiếng Việt thử nghiệm

Bộ điều chỉnh này học cách sửa sai số của mạng khẩu hình sẵn có trên giọng Piper tổng hợp. Mục tiêu là sáu kênh điều khiển do tác giả quy định trong `train_lips.targets`. Không có dữ liệu đo môi thật. Không dùng phim, giọng người tải lên, dịch vụ đám mây hay huấn luyện lại Piper.

## Dùng thử

Dừng ứng dụng sau khi các video đang dựng đã hoàn tất. Dùng PowerShell với môi trường theo README.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:LINH_LIP_MODEL = 'trial'
python -B ai.py
```

Để quay lại, đặt `$env:LINH_LIP_MODEL = 'base'` rồi khởi động lại. Mặc định là `base`. Cấu hình áp dụng cho tiến trình, kể cả khi dùng SRT và bản thu. Khôi phục lượt dựng với đúng phiên bản và mô hình ban đầu. Chế độ thử kiểm tra SHA-256 ba tệp gồm `articulation.npz`, `dialogue.npz` và `articulation_trial.npz`. Sai hoặc thiếu tệp sẽ báo lỗi. Không tự ghi đè trọng số.

## Cách học và tái lập

- Tạo lại 88 câu huấn luyện của dự án bằng Piper ngoại tuyến. Tách riêng 12 câu xác thực mới và 16 câu kiểm tra mới theo văn bản, kiểm tra trùng sau chuẩn hóa Unicode, dấu câu và chữ hoa. Mỗi câu có ba cách đọc từ cùng một giọng. Tổng cộng 264, 36 và 48 đoạn, ứng với 66.979, 7.534 và 10.020 mốc 10 ms.
- Giữ nguyên mạng chính. Học phần bù sáu đầu ra bằng hồi quy ridge với 172 đặc trưng từ tín hiệu âm, ngữ cảnh âm vị ở bốn cửa sổ, phong cách và dự đoán của mạng cũ. Tính theo từng câu để tránh trộn ngữ cảnh giữa câu. Khi dựng, `cinema.from_audio` áp dụng phần bù trước bước xử lý khẩu hình hiện có.
- Xét bốn mức phạt từ 10⁻⁶ đến 10⁻³. Yêu cầu MAE trung bình giảm trước và sau xử lý, sai số thay đổi giữa hai mốc liên tiếp không tăng quá 2% và hàm đóng khi phát âm hai môi. Chọn mức cho MAE sau xử lý thấp nhất trên tập xác thực, lưu trọng số và `selection.json` trước khi mở tập kiểm tra. Mức được chọn là 10⁻⁶. Kết quả kiểm tra nằm ở `test.json`.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$data = Join-Path $env:TEMP ("Linh-lip-data-" + [guid]::NewGuid().ToString('N'))
$out = Join-Path $env:TEMP ("Linh-lip-repeat-" + [guid]::NewGuid().ToString('N'))
python -B -X utf8 -m pilot.train_articulation $data
python -B -X utf8 -m pilot.train_articulation $out --source $data
Get-FileHash (Join-Path $data 'articulation_trial.npz')
Get-FileHash (Join-Path $out 'articulation_trial.npz')
python -B -X utf8 -m unittest -v test_lip_model
```

Giữ thư mục dữ liệu để tái lập vì mỗi lần chạy tổng hợp Piper có thể tạo tín hiệu hơi khác. Trên máy Windows, Python 3.13.3 và NumPy 2.5.2, hai lượt khớp và đánh giá trên cùng bộ đặc trưng mất 3,85 và 6,01 giây, chưa tính tổng hợp. Hai lần cho cùng SHA-256 `7d90c9bf00e8d35fe18da9187facc1ff87c5fb647a8fb9e7eccf7ce5d2cc50a6`. Không tự đưa tệp mới vào bộ dựng.

## Đo trên câu kiểm tra

Sai số tuyệt đối trung bình so với các mục tiêu lập trình ở thang 0–1. Đo sau xử lý tại đầu ra `cinema.from_audio`, trước khi căn lại theo SRT, ghép cảnh và vẽ hình.

| Chỉ số | Bản cũ | Bản thử |
|---|---:|---:|
| MAE trước xử lý | 0,015303 | 0,008204 |
| MAE sau xử lý | 0,033798 | 0,032969 |
| MAE của thay đổi giữa hai mốc | 0,010140 | 0,010102 |
| Hàm khép ở mốc âm hai môi | 455/455 | 455/455 |
| MAE tròn môi sau xử lý | 0,026433 | 0,027419 |
| MAE tín hiệu khép môi sau xử lý | 0,012705 | 0,013409 |

MAE trung bình sau xử lý giảm khoảng 2,45%. Tròn môi và tín hiệu khép môi sau xử lý có sai số cao hơn nên giữ bản thử riêng. Kết quả đo trên cùng một giọng tổng hợp, không chứng minh độ lệch âm vị khi dùng giọng ngoài, chất lượng pixel hay mức độ tự nhiên mà người xem cảm nhận.

Đạt 6 kiểm thử trong `test_lip_model` và 6 kiểm thử sẵn có khi bật thử nghiệm, bao gồm đối chiếu bộ lọc theo kênh với xử lý theo lô, khoảng lặng, tín hiệu hữu hạn, khép môi, SRT, tính lặp lại và lỗi trọng số. Chế độ mặc định khớp từng giá trị với mã `45bee0e` ở 533 mốc từ ba câu dùng chung đầu vào.
