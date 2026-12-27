# Linh Studio · Huấn luyện ngoại tuyến và kiểm tra chuyển động

Thử nghiệm ngày 27/12/2026 trên nhánh `feat/offline-motion-training`, từ `45bee0e`. Hai mô hình thử có thể bật riêng. Giữ mặc định hiện có vì kết quả còn trái chiều. Không dùng phim mẫu, mặt hoặc giọng người dùng để train. Không dùng API hay GPU thuê. Không huấn luyện lại Wan, mô hình tạo video, giọng Piper hoặc hệ thống thử đồ.

## Xem video và chạy trên Windows

Trên máy đã chạy thử, mở `output\pilot\offline-training-01\XEM-THU.md`. Trong `shirt` có `detail.mp4` để nhìn môi ở tốc độ thật. Mỗi thư mục `shirt` và `phone` có `compare.mp4` song song, `before.mp4`, `trial.mp4`, `review.srt`, `frames.jpg`, `checks.json` và `decode.json`. Đây là kết quả cục bộ, không đi kèm bản sao Git.

Khi các lượt dựng cũ đã kết thúc, đóng tiến trình ứng dụng. Dùng môi trường Python và FFmpeg đã cài theo [README](README.md).

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:LINH_REACH_MODEL = 'best'
$env:LINH_BODY_MODEL = 'trial'
$env:LINH_LIP_MODEL = 'trial'
python -B ai.py
```

Mở [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo), chọn **Chuyển động → Nâng cao → Minh họa cách dùng**. Thử `assets\mint.png` với lời có từ “cầm”. Áo mẫu dùng nhóm áo và ba tệp `source.png`, `voice.wav`, `voice.srt` tại `output\pilot\shirt`. Ảnh chính diện, đủ hai tay áo. Đổi hai biến `LINH_BODY_MODEL` và `LINH_LIP_MODEL` sang `base` rồi mở lại để trở về mặc định. Các biến áp dụng cho toàn tiến trình.

Khi bị ngắt, khởi động với cùng mã, bộ trọng số và biến môi trường, chọn tiếp tục trong phần khôi phục. `checkpoints.versions` lưu cả lựa chọn thân và môi. Khi khác phiên bản, dùng đúng bản cũ để hoàn tất hoặc tạo lượt mới. Bộ dựng không ghép các đoạn từ hai cấu hình.

## Kết quả huấn luyện

| Phần | Dữ liệu, cách đo và kết quả | Quyết định |
|---|---|---|
| [Thân và cổ](pilot/BODY_TRIAL.md) | 8 đoạn CMU. Xác thực chéo 360 cấu hình trên diễn viên 18. Trên 4 đoạn của diễn viên 19, lấy trung bình đều theo đoạn, sai số thay đổi góc từng khung giảm 4,61% ở thân và 4,42% ở cổ. Sai số góc cổ tuyệt đối sau giới hạn tăng 0,73%. Biên độ giảm 5–7%. Nếu cân từng khung, sai số góc tăng ở cả hai vùng. | `coupling.py` nạp `assets/coupling_trial.npz` khi bật thử với cảnh có `Follow`. Cảnh áo mẫu chưa có khớp này. |
| [Khẩu hình](pilot/LIP_TRIAL.md) | 88 câu huấn luyện, 12 xác thực, 16 kiểm tra, mỗi câu 3 cách đọc cùng một giọng Piper. Học phần bù cho 6 tín hiệu so với đích lập trình. MAE sau xử lý giảm từ 0,033798 xuống 0,032969. Hàm khép ở 455/455 mốc hai môi. Lỗi tròn môi và tín hiệu khép môi tăng nhẹ. | `cinema.py` nạp thêm `assets/articulation_trial.npz` khi bật thử. Chưa có nhãn môi đo từ người thật. |
| Ngón tay | 20 tệp Grasp-Dataset, 432/144/141 quỹ đạo chia theo người. Sai số sau nội suy trên tập xác thực từ 0,928503 xuống 0,902657 cm. Trên tập kiểm tra từ 1,028683 lên 1,030328 cm. Riêng vật dạng hộp từ 0,941445 lên 0,968939 cm. | Loại `reach_guarded.npz` khỏi ứng dụng. Giữ `best`. Biến `LINH_REACH_MODEL=trial` vẫn trỏ tới bản thử **trước** đợt này. |

`pilot/train_grip.py` và `pilot/train_aperture.py` huấn luyện phần bù bốn ngón riêng theo sáu hình dạng. So sánh ước lượng gộp và trung vị theo người, thử năm mức điều chỉnh. Loại mức làm tăng sai số quỹ đạo sau nội suy Bernstein ở một trong hai người xác thực. Chốt trọng số và ghi `selection.json` trước khi đánh giá. Sai số thô giảm nhẹ từ 0,987652 xuống 0,985620 cm nhưng tăng sau khi cố định điểm tiếp xúc (1,014264 → 1,014716 cm). `audit.json` ghi rõ hồi quy. Cả 8 kiểm thử OpenGL đều qua. Tập kiểm tra cầm và thân từng được dùng để đo các bản trước, chưa có thêm người mới.

`pilot/train_body.py`, `pilot/train_articulation.py` và `pilot/train_grip.py` đều cho cùng mã SHA-256 của từng mô hình khi lặp lại trên cùng dữ liệu ở máy thử. Chỉ hai tệp trọng số được tích hợp. Trình nạp kiểm tra mã SHA-256 trước khi sử dụng bản thử. Trong phần bù khẩu hình, xử lý đồng thời các kênh âm vị và dùng lại cửa sổ lọc. Đối chiếu 348 đoạn, 84.533 mốc, không có giá trị nào khác. Trung vị 5 lần tính riêng đặc trưng giảm từ 1,138 xuống 0,424 giây. Phép đo này chỉ áp dụng cho bước tính đặc trưng.

## Kiểm tra đầu ra

`pilot/compare_models.py` chạy hai tiến trình tách biệt, dùng lại đoạn âm và mốc âm vị Piper. Với áo, Piper chỉ hỗ trợ căn lời, tiếng phát là bản WAV có sẵn. So sánh mã ảnh, tín hiệu âm thanh, thời điểm cắt, phụ đề, phiên bản tài nguyên, số khung và PCM giải mã. Trên máy thử dùng i5-12500H, RAM khoảng 16 GB, RTX 3050 Laptop 4 GB. Huấn luyện bằng CPU, ONNX chạy CPU và OpenGL dùng Intel Iris Xe. Video dọc H.264, 1080 × 1920, 30 fps, yuv420p, AAC 48 kHz.

| Mẫu | Thời lượng âm thanh và khung | A và B | Thời gian dựng A / B |
|---|---|---|---|
| Áo đỏ | 15,120 giây, 454 khung. Giữ 4 mốc SRT và xuất lại nguyên tệp gốc. | Đổi khẩu hình. 395 khung có tín hiệu môi khác. Góc mặc, động tác chỉ và ảnh áo giữ nguyên. | 45,22 / 46,78 giây |
| Điện thoại Mint | 9,565 giây, 287 khung. Bản cũ và bản thử có cùng tiếng Piper. | Đổi thân, cổ và khẩu hình. 287 khung có tín hiệu khớp khác, 255 có tín hiệu môi khác. Cả hai dùng tay `best`. | 25,65 / 22,70 giây |

Thời gian trên gồm khâu tạo hoặc dùng lại âm thanh và dựng, chưa tính đóng gói đối chiếu. Không suy ra tốc độ tăng từ hai lần dựng. Kiểm tra bằng FFmpeg giải mã hết 7 tệp, kể cả các bản ghép và cận. Chênh lệch thời lượng hai luồng của bản dọc dưới 14 ms. Chỉ số này không đo độ lệch môi theo âm vị. Số khung có tín hiệu khác gồm cả đoạn không thấy mặt. Kiểm tra một số khung thấy thay đổi nhỏ. Chuỗi gần tĩnh dài nhất đo được là 3 khung ở điện thoại, 0 ở áo. Cảnh bàn tay và áo vẫn có giới hạn hình học, viền và độ nét của ảnh gốc. Không có đánh giá người xem. Chưa đủ căn cứ nâng thành mặc định hoặc kết luận tự nhiên hơn.

## Tái lập

Chạy trong thư mục dự án với `PYTHONPATH` như trên. Mỗi lệnh tạo thư mục kết quả mới. Dữ liệu huấn luyện và bộ áo là dữ liệu cục bộ. Bản sao Git không chứa các đầu vào này. Có thể dùng `--body` hoặc `--lips` riêng với mẫu điện thoại. Lần tổng hợp Piper mới có thể hơi khác giữa các lần chạy.

```powershell
$base = Join-Path $PWD 'output\pilot\offline-training-01'
$run = Join-Path $env:TEMP ('Linh-Repeat-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run | Out-Null
python -B -m pilot.compare_models "$run\phone" --body --lips
python -B -m pilot.compare_models "$run\shirt" --shirt --lips
Expand-Archive -LiteralPath "$base\training-inputs.zip" -DestinationPath "$run\inputs"
python -B -m pilot.train_body "$run\inputs\body" "$run\body"
python -B -m pilot.train_grip "$run\inputs\grip" "$run\grip" --gl
python -B -m pilot.train_articulation "$run\lips" --source "$base\lips"
python -B -m unittest discover -v
node --test --test-isolation=none test_upload.cjs
python -B test_restart.py --enhanced
```

Các tệp kiểm thử mới là `test_body_model.py`, `test_lip_model.py` và `test_training_pipeline.py`. Đã qua 184/184 bài Python, 20/20 bài Node và 19/19 bài chọn riêng với cả hai cờ thử. Các bài chọn riêng được chạy trước khi thêm hai kiểm thử cho công cụ so sánh áo. Thử gián đoạn bằng cách dừng riêng tiến trình dựng mẫu, sử dụng lại 120/239 khung, hoàn thành đủ 8 giai đoạn. Chưa thử mất điện vật lý. Kết quả lưu trong thư mục `tests` của bộ đối chiếu.

Bước tiếp theo nên thu thêm quỹ đạo tay có điểm tiếp xúc cho hộp, dữ liệu chuyển động nhiều người và video nói tiếng Việt có quyền dùng để đo vị trí môi. Cần giữ lại một nhóm người chưa dùng trong quá trình phát triển và đánh giá mù trước khi thay mặc định.
