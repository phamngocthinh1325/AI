# Thử nghiệm học chung chuyển động ngón tay

**Không đưa trọng số mới vào bộ dựng.** Mô hình không đạt trên hai người dùng để xác thực. Giữ nguyên `best`. Thí nghiệm trên CPU, không dùng video tham khảo để huấn luyện.

## Cách làm

`pilot/train_shared.py` học phần hiệu chỉnh bốn độ mở ngón so với ngón cái theo thời gian. Giữ nguyên đường tiến bàn tay, cổ tay và điểm tiếp xúc cuối của từng nhóm. Mô hình có một đường hiệu chỉnh cho mỗi nhóm. Hàm phạt kéo các đường về trung bình học chung trong miền thời gian, giúp kiểm tra khả năng chia sẻ thông tin giữa các nhóm. Khớp Huber bằng bình phương tối thiểu tái trọng số. Mỗi người có trọng số bằng nhau trong từng nhóm. Phối hợp sai số trực tiếp và sai số sau căn điểm cuối, nội suy Bernstein. Phép đo kiểm tra sau cùng có cả bước chặn biên trong bộ dựng.

Dữ liệu [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset) tại phiên bản trong [danh mục](../assets/reach_data.json), [giấy phép](../assets/GRASP_LICENSE.txt). Kiểm tra 20 tệp CSV, hành trình trùng, dữ liệu lỗi, nhóm bị thiếu và tách người. Huấn luyện 432 hành trình của người 0, 1, 4, 5, 6, 7. Xác thực 144 hành trình của người 8, 9. Kiểm tra hồi quy bằng 141 hành trình của người 10, 11 từng được dùng để đánh giá dự án.

Chín tổ hợp mức phạt và tỷ trọng sai số. Điều kiện đặt trước so với `best` là MAE sau nội suy giảm ít nhất 0,005 cm, MAE sau căn không tăng, MAE thô tăng tối đa 0,01 cm, sai số sau nội suy tăng tối đa 0,02 cm mỗi nhóm và 0,03 cm mỗi người. Không tổ hợp nào qua xác thực. Lưu ứng viên ít sai số sau nội suy nhất để phân tích, hệ số phạt tương đối 0,5 và trọng số sau căn 0,5. Chốt tệp và `selection.json` trước khi tính điểm kiểm tra. Tập kiểm tra không thay đổi quyết định loại.

## Kết quả đo

| MAE độ mở sau nội suy, cm | Mặc định | Bản thử trước | Học chung |
|---|---:|---:|---:|
| Huấn luyện | 1,052676 | 1,038065 | 1,029212 |
| Xác thực | 0,928503 | 0,912442 | 0,935260 |
| Kiểm tra hồi quy | 1,028683 | 1,004047 | 0,986675 |

Trên tập xác thực, nhóm chai và cốc cải thiện 0,0423 và 0,0442 cm. Nhóm thanh và tấm phẳng tăng sai số 0,0451 và 0,0618 cm. Nhóm tấm phẳng hiện được dùng làm mẫu đại diện cho điện thoại. Tập này thiếu tương tác trực tiếp với điện thoại thật, thông số kích thước vật, hình ảnh đi kèm và lực giữ. Các phép đo mô tả giai đoạn tiến tay. Chưa có bằng chứng về chất lượng tư thế sau khi nhấc vật hoặc trên loại sản phẩm mới.

Hai lần huấn luyện và xác thực mất 10,775 và 9,297 giây, cùng SHA-256 `606aed26e09fc44a19a58688ede5af536a0d030413351cda5a0cbd0f5f95d4da` và cùng tệp số liệu. 4 kiểm thử độc lập và 8 kiểm thử OpenGL trên Intel Iris Xe đều qua. Đối chiếu 301 mốc trên mỗi trường hợp ở 5 nhóm dựng và 2 cách dựng cho thấy các kênh ngoài ngón cùng kênh ngón trong lúc giữ đều không đổi. Đây là thử nghiệm ngoại tuyến trên bộ dựng tại thời điểm đánh giá.

## Tái lập trong PowerShell

Dùng Python 3.13.3, NumPy 2.5.2, SciPy và môi trường của Linh Studio. Thư mục dữ liệu cục bộ không nằm trong Git.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$out = Join-Path $env:TEMP ('LinhShared-' + [guid]::NewGuid().ToString('N'))
Expand-Archive -LiteralPath 'output\pilot\offline-training-01\training-inputs.zip' -DestinationPath "$out\data"
python -B -m pilot.train_shared "$out\data\grip" "$out\result" --gl
python -B -m unittest -v test_shared_grip
Get-Content -LiteralPath "$out\result\audit.json"
```

`selection.json` ghi các cấu hình, `metrics.json` ghi sai số theo tập, nhóm, người và ngón, `controls.json` ghi thay đổi tín hiệu, `gl_checks.json` ghi kiểm tra đồ họa và `audit.json` ghi quyết định. Mã kết thúc thành công biểu thị phép đo hoàn tất. Không cài tệp `reach_shared.npz` vào `assets`.
