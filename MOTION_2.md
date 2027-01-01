# Motion 2 · Phối hợp đầu và cổ tay khi cầm điện thoại

Ngày 01/01/2027 · Nhánh `feat/kinetic-motion` · So với cấu hình Motion của `52e10b6`

[Xem năm cặp A/B và đồ thị chuyển động](output/pilot/motion-2-01/index.html) trên máy đã dựng. A bên trái là Motion 1, B bên phải là Motion 2. Dữ liệu và video thực tế nằm ngoài Git. Mỗi cặp dùng cùng một phiên bản mã với cờ riêng cho hai cấu hình, cùng ảnh, giọng, mốc phụ đề, góc cắt và các giá trị điều khiển môi.

## Cách bật

Để các tác vụ cũ kết thúc với chính phiên bản đã tạo chúng, đóng máy chủ cũ và mở PowerShell trên máy đã [cài sẵn Linh Studio](README.md).

```powershell
Set-Location D:\ATN\AI
& '.\Linh Studio - Motion 2.cmd'
```

Chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng**. Dùng ảnh điện thoại đặt thẳng, thấy hai cạnh và đáy. Thử câu “Mình đưa máy lên tai như lúc nghe điện thoại nhé.” giữa đoạn dài khoảng 10 giây với ảnh mặt lưng. Dùng ảnh mặt trước để vuốt. Xem [quy tắc nhận dạng lệnh và góc sản phẩm](PHONE_ACTIONS.md).

`launch.py --motion2` đặt `LINH_KINETIC=1` cùng cấu hình `balanced`, `refined`, `adaptive` của Motion 1 trong tiến trình hiện tại. Kiểm tra nhãn Motion 2 trong kết quả Nâng cao. Dùng `Linh Studio - Motion.cmd` để quay lại Motion 1 hoặc `Linh Studio.cmd` để dùng bản mặc định. Không đổi cấu hình khi khôi phục tác vụ. Bộ kiểm tra checkpoint từ chối ghép các phiên có mô hình, cấu hình hoặc mã khác nhau.

## Vì sao tay bị đứng

`phone_grip.pose` tính các mốc nâng, nghiêng và tì ngón theo thời gian của cảnh cận. Khi gọi từ `Pickup.draw` trong cảnh rộng sau mốc cắt, những đường chuyển động này đã kết thúc. Ở câu kết, kịch bản hạn chế ra hiệu bằng tay nên điện thoại hầu như đứng yên dù nhân vật còn nói. Trong 60 khung cuối đoạn nghe, cả 59 bước di chuyển của bản A đều dưới 0,15 pixel.

- `choreography.py` lấy nhịp giọng, từ nhấn, độ dài câu, khoảng giữ khi đọc số và mức cử chỉ trên dòng thời gian toàn video.
- `kinetic.py` dùng mô hình quỹ đạo đầu và hai cổ tay. `coupling.py` dùng quỹ đạo đầu để tính chuyển động của mắt, thân, cổ, tóc và phụ kiện. Sáu kênh cổ tay được lưu cùng dữ liệu chuyển động. Khi đọc lại, `checkpoints.py` xác minh phiên bản và khôi phục cả sáu kênh.
- `pickup.py` áp dụng chung một tư thế cho tay và điện thoại, giữ tỉ lệ máy và áp ràng buộc tai sau cùng. `phone_actions.py` và `phone_reach.py` chọn trọng số theo phiên, tách bộ nhớ đệm giữa hai chế độ. Cường độ tì ngón trong cảnh rộng là đáp ứng hiệu chỉnh theo chuyển động cổ tay. Không có cảm biến đo lực tì trong dữ liệu.
- `movie.py` và `static/app.js` đưa cấu hình vào kết quả. Bộ dựng cũ và tệp trọng số cũ vẫn sẵn có.

## Các lần huấn luyện

### Quỹ đạo đầu và hai cổ tay

`pilot/train_kinetic.py` đọc tám tệp BVH cục bộ đã kiểm tra SHA-256 từ [CMU Graphics Lab](https://mocap.cs.cmu.edu/), hỗ trợ bởi NSF #0196217. Đầu vào gồm ba góc đầu tương đối và hai vị trí cổ tay theo chiều dài xương cánh tay, cẳng tay. Chuyển từ 120 xuống 30 Hz. Chỉ dùng bốn đoạn của người 18 để huấn luyện và xác thực chéo theo đoạn. Loại cửa sổ có bước nhảy lớn và chỉ phản chiếu dữ liệu huấn luyện.

Khoảng cách 10 khung không có cấu hình đạt. Với khoảng cách 6 khung, 12/96 cấu hình vượt kiểm tra khi lấy trung bình cả sáu vị trí bắt đầu. Chọn 54 thành phần chính, ridge 0,001 và hệ số phạt sai phân bậc hai bằng 1. Khớp lại trên 2.312 cửa sổ chồng lấn gồm cả bản phản chiếu. Biên dịch dự đoán có điều kiện thành ma trận 36 × 171 trong `assets/kinetic.npz`. Mỗi lượt dự đoán 19 tư thế từ bốn mốc. Khi dựng, phối hợp sáu cách đặt mốc để tránh nhịp cứng mỗi 0,2 giây.

| Đo trên người 19 | Nội suy thẳng | Mô hình mới | Giảm |
|---|---:|---:|---:|
| MAE góc đầu, radian | 0,014970 | 0,013112 | 12,41% |
| MAE tọa độ cổ tay, theo chiều dài tay | 0,020983 | 0,013766 | 34,39% |

Đây là phép tái dựng các mẫu bị ẩn trên dữ liệu chuyển động, đối chứng là nội suy thẳng. Khi dựng video, mục tiêu tư thế đến từ lời nói và lịch hành động. Dữ liệu BVH không gắn nhãn tiếng Việt. Kết quả trên không phải tỷ lệ tăng độ chân thực của video.

### Nhịp đưa tay tới điện thoại

`pilot/train_phone_motion.py` dùng [Grasp-Dataset](assets/GRASP_LICENSE.txt) theo [danh mục tệp đã xác minh](assets/reach_data.json). Huấn luyện hai kênh tiến độ trên 216 quỹ đạo của vật dạng tấm, thanh và khối nhỏ. Bốn kênh độ mở ngón chỉ dùng 72 lượt dạng tấm. Tách người học, xác thực và hồi quy. Có 49/180 cấu hình tiến độ và 11/48 cấu hình độ mở ngón qua xác thực. Chốt lựa chọn trước bước hồi quy.

Trên 22 lượt dạng tấm của người 10 và 11, sai số tiến độ trung bình giảm từ 2,7623% xuống 2,7259%. Riêng người 11 tăng 0,0334 điểm phần trăm trong ngưỡng 0,035. Sai số tốc độ giảm 2,88%. RMS sai phân bậc ba ở 30 bước mỗi giây giảm 8,40%. `assets/phone_motion.npz` thay đổi 80 hệ số. Loại phần cập nhật bốn ngón vì sai số tốc độ tăng. `pilot/verify_phone_motion.py` xác minh trọng số lặp lại, tính đơn điệu và bốn kênh ngón khớp bản cũ.

### Thử nghiệm bị loại

[Học chuyển động gốc ngón tay trái](pilot/PALM_RESPONSE.md) qua 80 cấu hình. Sai số giảm 13,80% khi xác thực nhưng tăng 4,88% trên người thứ hai. Chỉ lưu mã thí nghiệm và kết quả. Không đưa trọng số đó vào bộ dựng. Những người trong tập hồi quy của cả hai nguồn đã từng xuất hiện ở các đợt đánh giá trước.

## Kết quả trên MP4

| Cặp video | Khung hình mỗi bản | Thời gian dựng A / B (giây) | Chênh thời lượng hai luồng tối đa, làm tròn lên |
|---|---:|---:|---:|
| [Nghe máy](output/pilot/motion-2-01/ear/compare.mp4) | 285 | 28,47 / 19,77 | 19 ms |
| [Đổi tay](output/pilot/motion-2-01/transfer/compare.mp4) | 304 | 23,96 / 21,16 | 11 ms |
| [Vuốt](output/pilot/motion-2-01/swipe/compare.mp4) | 230 | 22,31 / 19,27 | 9 ms |
| [Chai](output/pilot/motion-2-01/bottle/compare.mp4) | 256 | 27,90 / 21,76 | 5 ms |
| [Áo](output/pilot/motion-2-01/shirt/compare.mp4) | 454 | 58,13 / 39,60 | 14 ms |

`pilot/check_mint_motion.py` đo tâm vùng màu xanh của máy ở 720 × 1280. Khung 110–199 của cảnh nghe gồm nâng, áp và hạ máy. RMS sai phân bậc ba giảm từ 0,6742 xuống 0,6076 px/khung³, khoảng 9,9%. Tốc độ cực đại tăng từ 10,85 lên 11,03 px/khung. Ở 60 khung cuối của cảnh nghe, biên độ dọc từ 0,05 lên 7,62 px. Với cảnh đổi tay, từ 0,74 lên 10,27 px. Số bước dưới 0,15 px giảm từ 59 xuống 13 và từ 56 xuống 11. Sai phân bậc ba tăng ở cả hai đoạn cuối do bản cũ gần như đứng yên. Tâm vùng màu cũng thay đổi do hướng máy và che khuất.

Đã giải mã 15 MP4 trên máy Windows i5-12500H, RAM 16 GB, RTX 3050 Laptop 4 GB. Huấn luyện dùng CPU, OpenGL báo Intel Iris Xe. Không gọi API tính phí. Mỗi cặp gồm hai video 1080 × 1920 và một bản song song 1440 × 1280, H.264 yuv420p, 30 fps, AAC 48 kHz. B dùng lại tiếng của A nên không suy ra mức tăng tốc từ thời gian trên. Khớp âm thanh đã giải mã và đầu vào trong từng cặp, giữ nguyên từng byte SRT của áo. Các phép đo A/V không chứng minh khớp môi theo cảm nhận.

Kiểm thử đạt 244/244 Python, 20/20 JavaScript và kiểm tra cú pháp `static/app.js`. `test_kinetic.py` kiểm tra tư thế đầu cuối, giữ yên, tải sai trọng số, cách ly bộ nhớ đệm, điểm áp tai, quá trình đổi tay, cảnh rộng hai bên qua OpenGL và phát lại từ checkpoint.

**Giới hạn quan sát được** — Bàn tay tự do vẫn hay xòe. Cổ tay và màu da hai tay chưa đồng nhất. Ảnh màn hình giữ nguyên khi vuốt. Cảnh chai và áo chủ yếu thay đổi ở phần đầu, vai, chưa đổi cách cầm chai và ghép áo. Chưa có đánh giá người xem. Bộ dựng 2.5D vẫn dùng đường đi được hiệu chỉnh cho đổi tay, vuốt và áp tai. Muốn huấn luyện trực tiếp ba thao tác này cần dữ liệu được phép sử dụng với tư thế hai bàn tay, điện thoại, mốc tiếp xúc và các góc quay đồng bộ.

## Tái lập

Các lệnh dùng dữ liệu cục bộ có sẵn trên máy tạo báo cáo. Mỗi lần tạo thư mục mới. Các lệnh huấn luyện không thay tệp đang chạy.

```powershell
Set-Location D:\ATN\AI
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$run = Join-Path $env:TEMP ("LinhMotion2-" + [guid]::NewGuid().ToString("N"))
Expand-Archive -LiteralPath 'output\pilot\offline-training-01\training-inputs.zip' -DestinationPath $run
python -B -m pilot.train_kinetic "$run\body" "$run\joint"
python -B -m pilot.train_phone_motion "$run\grip" "$run\phone"
python -B -m pilot.train_phone_motion "$run\grip" "$run\repeat"
```

Sau khi chốt ứng viên trong hai tệp `selection.json`, kiểm tra hồi quy với đúng SHA-256 của từng tệp. Không điều chỉnh tham số theo kết quả hồi quy.

```powershell
$joint = (Get-FileHash "$run\joint\selection.json").Hash.ToLowerInvariant()
$phone = (Get-FileHash "$run\phone\selection.json").Hash.ToLowerInvariant()
python -B -m pilot.train_kinetic "$run\body" "$run\joint" --historical $joint
python -B -m pilot.train_phone_motion "$run\grip" "$run\phone" --historical $phone
python -B -m pilot.verify_phone_motion "$run\phone" "$run\repeat"
python -B -m pilot.compare_models "$run\ear" --motion2 --case ear
python -B -m pilot.check_mint_motion "$run\ear"
python -B -X utf8 -m unittest discover -v
node --check static/app.js
node --test --test-isolation=none test_upload.cjs
```

Dùng `--case transfer`, `--case swipe`, `--case bottle` hay `--shirt` với đường dẫn khác. Các mẫu vuốt, chai và áo cần ảnh, giọng hoặc phụ đề lưu trong `output/pilot`. Chỉ áp dụng phép đo màu cho mặt lưng điện thoại Mint. Giọng Piper có thể thay đổi giữa hai lần tổng hợp độc lập.
