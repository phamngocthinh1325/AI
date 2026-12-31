# Huấn luyện nhịp tiếp cận điện thoại ngày 31/12/2026

Cập nhật 80 hệ số ở hai kênh tiến độ bàn tay và cổ tay trong lớp đầu ra của `reach_best.npz`. Giữ nguyên các lớp ẩn và 4 kênh độ mở ngón. Bản đối chứng dùng `assets/phone_reach.npz`. Bản chạy ba thao tác sử dụng `assets/phone_fingers.npz` sau cả ba vòng huấn luyện dưới đây. Bộ dựng kiểm tra SHA-256 rồi tạo đường Bernstein có vận tốc và gia tốc bằng 0 ở hai đầu. Đầu vào là thời gian chuẩn hóa và loại vật dạng tấm.

## Dữ liệu và kết quả

Dùng 20 CSV cục bộ từ [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset) theo [danh mục](assets/reach_data.json) và [giấy phép MIT](assets/GRASP_LICENSE.txt). Kiểm tra mã tệp và trùng lặp quỹ đạo. Người 0, 1, 4, 5, 6, 7 dùng để huấn luyện, 8 và 9 để chọn hệ số, 10 và 11 để kiểm tra hồi quy. Hai người kiểm tra đã xuất hiện trong báo cáo trước của dự án. Bộ này chỉ có giai đoạn đưa tay tới vật. Không có nhãn thao tác vuốt, đổi tay hay áp điện thoại vào tai.

Sai số tuyệt đối trung bình tính trên tiến độ quãng đường từ 0 đến 1, lấy trung bình hai kênh và cho mỗi người trọng số ngang nhau. Dùng cùng cách nội suy ở cả hai bản.

| Vật dạng tấm | Số quỹ đạo | Trọng số cũ | Trọng số mới |
|---|---:|---:|---:|
| Huấn luyện | 72 | 2,74965% | 2,65053% |
| Xác thực | 24 | 3,48922% | 3,27090% |
| Kiểm tra hồi quy | 22 | 3,08646% | 2,79754% |

Chọn trong 12 cấu hình bằng tập xác thực. Hệ số phạt ridge 0,0003 và ngưỡng Huber 1. Đóng dấu lựa chọn trước bước kiểm tra hồi quy. Tập kiểm tra chỉ có thể loại ứng viên. Sai số độ mở ngón ở tập kiểm tra giữ nguyên 1,31842 cm. Lần chạy lại bằng CPU mất 26,55 giây. Tệp trọng số và lựa chọn trùng từng byte với lần đầu. SHA-256 của trọng số mới là `71324f0ebb92fff8547dbf9fb908cf382081ef1de6bc2f3730feaf424da72b6f`. Bốn kiểm thử suy luận, nội suy, kiểm tra tệp hỏng và dữ liệu lỗi đều đạt.

## Thử thêm dữ liệu

Đã thử 9 cấu hình với 432 quỹ đạo huấn luyện, gồm 72 lần với vật dạng tấm và 360 lần với chai, cốc, thanh, hộp và xúc xắc. Chỉ tính điểm trên 24 lần với vật dạng tấm của hai người xác thực. Ba cấu hình đạt ngưỡng. Ứng viên `aux8.npz` giảm sai số tiến độ từ 3,27090% xuống 3,25057%. Sai số tốc độ chuẩn hóa giảm từ 0,14768 xuống 0,14656. Căn trung bình bình phương sai phân bậc ba tăng nhẹ từ 0,00052707 lên 0,00052781. Đã chốt lựa chọn trên tập xác thực trước khi mở CSV kiểm tra cho đợt này.

Đánh giá duy nhất trên 22 quỹ đạo hồi quy của người 10 và 11, cùng các ngưỡng đã đặt trước. Ứng viên `aux8.npz` vượt qua các điều kiện. Sai số tiến độ giảm từ 2,79754% xuống 2,76232%. Tách riêng, sai số bàn tay giảm từ 2,89099% xuống 2,84231%, cổ tay từ 2,70409% xuống 2,68232%. Cả hai người đều có sai số trung bình thấp hơn. Sai số tốc độ giảm từ 0,12652 xuống 0,12505. Sai phân bậc ba tăng 0,14%, trong giới hạn 5%. Sai số độ mở ngón giữ nguyên. Mã SHA-256 của `aux8.npz` là `f7b6d5011a3d71fafb701f3eb0ef3287a74941745c306e9ad38906e96e82bcfa`. Giữ riêng bản đối chứng `71324f…` và ứng viên. Tệp `validation.json` ghi lựa chọn, `historical.json` ghi kết quả kiểm tra. Các số đo trên chưa cho biết bàn tay trong video có giống người hay không.

## Tái lập

Từ thư mục gốc, thay `$csv` bằng đường dẫn chứa 20 tệp đã xác minh. Dùng các thư mục đầu ra mới. Lệnh huấn luyện lưu kết quả riêng, không ghi đè tệp đang dùng.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -B -m pilot.train_phone_reach $csv "$env:TEMP\reach-phone-test"
python -B -m pilot.train_phone_aux $csv "$env:TEMP\reach-phone-aux"
python -B -m pilot.evaluate_phone_aux $csv "$env:TEMP\reach-phone-aux" "$env:TEMP\reach-phone-aux\historical.json"
python -B -m unittest -v test_phone_reach
```

## Huấn luyện tiếp độ mở ngón tay

Từ `assets/phone_reach_shared.npz` đã chọn ở trên, huấn luyện thêm 160 trọng số của bốn đầu ra khoảng cách từ ngón cái đến ngón trỏ, giữa, áp út và út. Mỗi giá trị là độ thay đổi so với khi chạm vật. Giữ nguyên lớp ẩn, hai kênh tiến độ lòng bàn tay và cổ tay. Dùng 72 quỹ đạo với vật dạng tấm của 6 người để huấn luyện, 24 quỹ đạo của 2 người để chọn cấu hình và 22 quỹ đạo của 2 người khác để kiểm tra hồi quy. Chỉ lấy dữ liệu tiếp cận vật của Grasp-Dataset. Không dùng video cá nhân.

Dùng hồi quy có trọng số theo thời điểm. Gần điểm chạm, mô hình ưu tiên số đo thực tế. Trong phần đầu, mô hình giữ gần tư thế ban đầu của bản đối chứng. Phạt sai phân bậc ba trên quỹ đạo dự đoán sau nội suy. Mỗi người đóng góp ngang nhau trong điểm trung bình. Lần chạy CPU một luồng mất 5,14 giây cho việc đọc dữ liệu huấn luyện và xác thực, huấn luyện và chọn mô hình. Trong 24 cấu hình, 8 cấu hình qua bộ lọc trên tập xác thực. Cấu hình có chỉ số 10 được chốt trước khi mở dữ liệu kiểm tra. Cấu hình này dùng trọng số thời gian t², ridge 0,0003, phạt sai phân 0,25 và ngưỡng Huber 0,5 cm. SHA-256 của `phone_fingers.npz` là `95d4279fbbb1e8dd9e52079425d79eb7cc9188791d641260ec59420f68f60421`.

| Chỉ số | Đối chứng | Sau huấn luyện |
|---|---:|---:|
| MAE độ mở trên tập huấn luyện | 1,18744 cm | 1,17815 cm |
| MAE độ mở trên tập xác thực | 1,01393 cm | 1,00481 cm |
| MAE độ mở trên tập hồi quy | 1,31842 cm | 1,30294 cm |
| MAE độ mở trên 21 mẫu cuối mỗi quỹ đạo hồi quy | 0,55588 cm | 0,52139 cm |
| RMS sai phân bậc ba trên 61 mẫu dự đoán | 0,01545 cm | 0,01419 cm |
| MAE tiến độ tay và cổ tay trên tập hồi quy | 2,76232% | 2,76232% |

Cả hai người kiểm tra hồi quy và cả bốn kênh ngón đều giảm sai số. Người 0 và 4 trong tập huấn luyện tăng sai số lần lượt 0,01861 và 0,01185 cm. Trên 1.001 mốc nội suy, tiến độ của hai kênh tay trùng khớp, độ mở tương đối kết thúc ở 0. Thay đổi lớn nhất so với bản đối chứng là 0,17612 cm. Chênh lệch nhỏ này có thể khó nhìn thấy trên video. Sai phân bậc ba đo biến động của tín hiệu rời rạc. Dữ liệu không đo chuyển động từng khớp, cách vuốt, cách đổi tay hay độ chính xác khi áp điện thoại vào tai. Các lần kiểm tra dùng lại người trong những đợt đánh giá trước.

### Tái lập bước huấn luyện ngón tay

Chạy từ thư mục dự án, với `$csv` là thư mục dữ liệu đã xác minh. Lệnh đầu chỉ đọc các CSV huấn luyện và xác thực. Lệnh cuối chỉ dùng khi đã chốt duy nhất một tệp trọng số. Nếu không có mô hình nào đạt yêu cầu hoặc kết quả kiểm tra không đạt, giữ bản đối chứng.

```powershell
$out = Join-Path $env:TEMP ("linh-fingers-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_phone_fingers $csv $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_phone_fingers $csv $out --historical $lock
```

Lặp lại bước chọn trên cùng tập huấn luyện và xác thực bằng script đã cài trong dự án. Tệp trọng số trùng từng byte. Các tệp số liệu gốc được lưu trong `output/pilot/phone-actions-01/training` theo ba thư mục `base`, `shared` và `fingers`. Tên tệp `repeat.json` ghi lần chọn lặp lại. Thời gian chạy khác nhau nên mã kiểm tra của tệp JSON có thể khác.
