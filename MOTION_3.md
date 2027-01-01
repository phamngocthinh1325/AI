# Motion 3 · Nhịp động tác theo lời nói

Ngày 01/01/2027, thử nghiệm trên nhánh `feat/motion-all` từ Motion 2 (`31352e6`). [Xem sáu cặp A/B tại máy dựng](output/pilot/motion-3-01/index.html). Video và nhật ký đầy đủ nằm trong `output` cục bộ, không đi theo Git. A dùng Motion 2, B dùng Motion 3.

## Mở trên Windows

Đóng phiên Linh Studio đang chạy sau khi hoàn tất các lượt dựng. Dùng môi trường đã cài theo [README](README.md).

```powershell
Set-Location D:\ATN\AI
& '.\Linh Studio - Motion 3.cmd'
```

Chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng**, tải ảnh và nhập lời thoại. Minh có thể chỉ vào sản phẩm khi nghe “nhìn vào” hoặc “để ý”. Với điện thoại, dùng mặt trước cho “vuốt lên trên màn hình”, mặt lưng cho “đưa máy lên tai” hoặc ảnh thấy đủ hai cạnh cho “đổi tay”. Mỗi lượt hỗ trợ tối đa một thao tác điện thoại chính. Không suy diễn mặt khuất. Dùng ảnh đủ rõ và chừa thời gian hai bên câu nói.

Tệp mở mới đặt `LINH_ACTIONS=3`, `LINH_KINETIC=1`, `LINH_BODY_MODEL=balanced`, `LINH_LIP_MODEL=refined`, `LINH_REACH_MODEL=adaptive` cho tiến trình. Không cần API hay khóa đám mây. Chạy `Linh Studio - Motion 2.cmd` để quay về nhịp cũ hoặc `Linh Studio.cmd` cho mặc định. Nhật ký kiểm tra mã, trọng số và chế độ trước khi phục hồi. Job tạo bằng mã hoặc trọng số cũ cần đúng phiên bản gốc để tiếp tục.

## Phạm vi huấn luyện

Bốn bộ trọng số mới chạy bằng NumPy. Đã đối chiếu SHA-256 với dữ liệu tại máy, khóa lựa chọn trước khi đánh giá hồi quy và tái lập tệp trọng số lần thứ hai. Dữ liệu hồi quy đã dùng trong các đợt trước. Không dùng phim người dùng gửi để học khuôn mặt, giọng nói hay động tác.

| Tín hiệu học | Dữ liệu | Sai số tuyệt đối trung bình của tiến độ trước → sau |
|---|---|---|
| Quay đầu | 132 đoạn học, 135 đoạn hồi quy | 9,89% → 8,61% |
| Cổ tay giữa hai điểm | 128 đoạn học, 155 đoạn hồi quy | 6,36% → 5,96% |
| Tiếp cận chai, hộp, thanh, cốc | 72 đoạn học và 24 xác thực mỗi nhóm, 95 đoạn hồi quy chung | Chai 5,46% → 4,55% · hộp 5,41% → 4,61% · thanh 5,82% → 4,86% · cốc 8,38% → 5,36% |
| Tiếp cận vật phẳng | 72 đoạn học, 24 xác thực, 22 hồi quy | 2,7259% → 2,7254% |

Đầu và cổ tay dùng tám tệp [CMU Graphics Lab](https://mocap.cs.cmu.edu/) do NSF #0196217 hỗ trợ. Người 18 dùng để học, xác thực chéo theo tệp. Người 19 dùng để đánh giá hồi quy. Bộ học nhịp đầu so với đường chuẩn bậc 5 nối hai góc, giữ nguyên cực trị và khoảng nghỉ. Cấu hình thắng trong 120 ứng viên dùng thời lượng và hằng số, 14 hệ số có tác dụng. Mô hình áp dụng với quãng 8–39 khung tại 30 Hz và biên độ 0,045–0,72 rad. Bộ dựng giữ một phần nhịp lời nói và kiểm tra tốc độ đỉnh trước khi phối hợp với thân, cổ và tóc. Sai số trên đo riêng mô hình.

Các nhóm còn lại dùng 20 CSV [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset), theo [danh mục dữ liệu](assets/reach_data.json) và [giấy phép](assets/GRASP_LICENSE.txt). Giữ nguyên lớp đặc trưng và đầu mút tiếp xúc. Dữ liệu thanh dùng cho đồng hồ và quai túi. Cốc chỉ cung cấp nhịp tham khảo khi chạm đệm tai. Không có nhãn vuốt màn hình, chuyển máy giữa tay, nghe máy hoặc lực ngón. Xem [cổ tay](pilot/FLIGHT.md), [tiếp cận vật](pilot/REACH_TIMING.md), [điện thoại](pilot/PHONE_TIMING.md).

## Điểm sửa và giới hạn

- `action_plan.py`, `filming.py`, `direction.py` chọn mốc theo động từ tiếng Việt và thời gian từng từ. Câu phủ định như “đừng chạm”, “đừng đeo”, “cầm nhưng đừng xoay” có thể loại bỏ cảnh hoặc khóa góc. Hệ thống dùng quy tắc từ và cụm từ, có thể hiểu sai câu phức tạp hoặc mệnh lệnh trái ngược. Nếu thiếu thời gian từ thì nội suy theo câu.
- `motion.py`, `choreography.py`, `movie.py`, `coupling.py`, `scenes.py`, `everyday.py` dùng chung mốc bàn tay và hướng nhìn. Đầu dẫn động thân và cổ. Minh dùng nhịp tay giữa hai điểm và tín hiệu thân, đầu theo lời đọc. Tắt chỉ tay khi không có tín hiệu phù hợp. Một số cảnh không có khớp tương ứng giữ cách dựng cũ.
- `pickup.py` và `reach_timing.py` hiệu chỉnh trên chính đường thời gian bộ dựng để tránh làm chậm hai lần. Kiểm tra lại tiếp xúc sau khi dời mốc và giữ lịch đã kiểm tra nếu ứng viên bị loại. Lực khép ngón phụ là quy tắc theo tư thế. `phone_actions.py`, `phone_grip.py`, `phone_timing.py` điều chỉnh nhịp đưa tay, đổi tay và vuốt trên cùng mặt máy. Mô hình không tạo nội dung mới trên màn hình.
- `gesture_timing.py`, `flight.py` kiểm tra trọng số khi nạp. `checkpoints.py`, `launch.py`, `static/app.js` phân biệt bản thử nghiệm. Không thay giọng hay mô hình khẩu hình.
- Vẫn dùng nhân vật 2.5D và lưới tay có sẵn. Ngón, màu da, bề rộng cổ tay và nối cẳng tay còn có thể thiếu tự nhiên, nhất là ở cảnh đổi tay hoặc đưa lên tai. Ảnh áo có độ phân giải thấp. Một số khác biệt khó nhận ra ở tốc độ thường. Chưa có người đánh giá A/B. Chưa có bằng chứng đạt chất lượng người thật.

## Kiểm chứng ngoại tuyến

- 261/261 bài Python, gồm 17 bài mới trong `test_action_timing.py` và `test_phone_timing.py`. 20/20 bài JavaScript và kiểm tra cú pháp `static/app.js` đạt. Kiểm thử có ghi và nạp lại 17 kênh chuyển động của Minh, chặn thay phiên bản, kiểm tra tiếp xúc, phủ định và giới hạn tốc độ.
- [Đo các quỹ đạo](output/pilot/motion-3-01/trajectories.json) ở 30 Hz, dịch mốc trong một khung theo 16 pha. So với A, RMS sai phân bậc ba giảm 21,56% ở tâm máy khi chuyển tay, 55,78% ở tọa độ đầu ngón khi vuốt, 5,85% ở tiến độ đưa lên tai, 42,66% ở tiến độ chạm cổ áo, 15,61% khi chạm đệm tai. Đo trên tín hiệu điều khiển, không đo độ rung của pixel video. Tình huống đo gồm cả thay đổi về thời lượng.
- Sau lần đo đầu, đỉnh sai phân bậc ba của tâm vật còn tăng gần 16%. Đã phân bổ thêm thời gian tăng tốc và hãm trước khi buông. Trên bốn hình mẫu chai, hộp, quai và đồng hồ, đỉnh này giảm 3,85–3,90% so với A, RMS giảm 13,92–13,94%. Các tình huống này đã được dùng để điều chỉnh. Kiểm tra thêm bốn độ lệch mốc trong test. Đường cổ tay học riêng ở cùng thời lượng vẫn có RMS đạo hàm bậc ba cao hơn 4,38% so với đa thức chuẩn. Sai số tiến độ riêng lòng bàn tay khi tiếp cận điện thoại tăng 0,0046 điểm phần trăm.

### Video đối chiếu

Máy Intel Core i5-12500H, RAM 16.004 MiB, RTX 3050 Laptop 4.096 MiB. Nhật ký dựng ghi Intel Iris Xe Graphics, ONNX Runtime CPU. Không huấn luyện bằng CUDA. Không có phí API.

| Cảnh | Khung mỗi bản | Giây dựng A / B | Chênh thời lượng hình và tiếng lớn nhất của cặp |
|---|---:|---:|---:|
| [Đổi tay](output/pilot/motion-3-01/transfer/compare.mp4) | 305 | 30,1 / 21,8 | 20,67 ms |
| [Vuốt](output/pilot/motion-3-01/swipe/compare.mp4) | 231 | 24,5 / 19,2 | 30 ms |
| [Lên tai](output/pilot/motion-3-01/ear/compare.mp4) | 289 | 23,1 / 23,4 | 25,01 ms |
| [Cầm chai](output/pilot/motion-3-01/bottle/compare.mp4) | 257 | 21,0 / 18,1 | 7,02 ms |
| [Cổ áo](output/pilot/motion-3-01/shirt/compare.mp4) | 454 | 43,8 / 45,6 | 13,33 ms |
| [Minh](output/pilot/motion-3-01/minh/compare.mp4) | 244 | 29,4 / 25,4 | 19,33 ms |

Mỗi cặp so cùng ảnh, mã, tài nguyên, mốc cắt, SRT và âm thanh. B tái dùng âm thanh A nên thời gian không dùng để kết luận tốc độ. Các cặp được dựng theo từng đợt tích hợp. Cảnh áo và Minh được dựng trước khi bổ sung trọng số vật phẳng. Ba cảnh điện thoại được dựng trước bản sửa phủ định và hãm vật. Cảnh chai đã dựng lại sau các sửa đổi cuối. Mã băm nằm trong từng `checks.json`.

Đã giải mã toàn bộ 18 MP4 với FFmpeg, 5.340 khung gồm bản ghép. A và B 1080 × 1920, ghép cạnh nhau 1440 × 1280, đều H.264 yuv420p 30 fps, AAC 48 kHz. Tất cả có cùng mốc bắt đầu âm thanh và hình. Kiểm tra SHA-256 của âm thanh sau giải mã và so sánh tín hiệu môi trong từng cặp. SRT của cảnh áo khớp từng byte với bản gốc. Các kết quả không xác nhận độ chính xác ngữ âm bằng quan sát của người xem.

## Tái lập

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B -m unittest discover -v
node --check static/app.js
node --test --test-isolation=none test_upload.cjs
$run = Join-Path $env:TEMP ("LinhEvaluation-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $run
python -B -m pilot.evaluate_actions "$run\paths.json"
python -B -m pilot.compare_models "$run\transfer" --motion3 --case transfer
```

Các lựa chọn khác gồm `--case ear`, `--case swipe`, `--case bottle`, `--case minh` hoặc `--shirt`. Cần ảnh, bản thu và SRT mẫu cục bộ cho những cảnh dùng `output/pilot`. Dùng thư mục đích mới. Các cặp khác ngày có thể khác số khung do sinh giọng. Mỗi cặp chỉ được xuất khi âm thanh, số khung và điều kiện so sánh khớp.

Để train nhịp đầu, đặt `$data` tới thư mục chứa tám tệp BVH, cài NumPy và SciPy. Kiểm tra kết quả lựa chọn trước khi chạy hồi quy. Tập lệnh ghi trọng số ứng viên vào thư mục mới, không thay bản chạy.

```powershell
$fit = Join-Path $env:TEMP ("LinhTurn-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_turn_timing $data $fit
$lock = (Get-FileHash "$fit\selection.json").Hash.ToLowerInvariant()
python -B -m pilot.train_turn_timing $data $fit --historical $lock
```

Ba lệnh train còn lại nằm trong các báo cáo ở trên. [Bảng A/B](output/pilot/motion-3-01/index.html) có liên kết đến tám nhật ký chọn mô hình và đánh giá hồi quy. Ưu tiên tiếp theo là dữ liệu có quyền sử dụng ghi đồng thời hai tay, vị trí máy, điểm chạm và hướng đầu khi chuyển tay, vuốt và nghe máy. Cần tách theo người và theo sản phẩm khi đánh giá.
