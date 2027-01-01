# Tay cầm theo hình dạng sản phẩm

Thí nghiệm ngày 31/12/2026. Tệp `reach_adaptive.npz` giữ nguyên mạng nền `reach_best.npz` và bổ sung các hàm tanh theo loại vật. Huấn luyện độ mở của bốn ngón so với ngón cái ở mỗi thời điểm. Học trên sai số sau khi neo tại điểm tiếp xúc và nội suy Bernstein như `pickup._planned_pose`. Hồi quy Huber có trọng số theo người và theo thời gian, phạt sai phân bậc hai của phần hiệu chỉnh và sai phân bậc ba của đầu ra.

## Dữ liệu

Dùng [Grasp-Dataset](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset), commit trong [danh mục 20 tệp](../assets/reach_data.json) và [giấy phép MIT](../assets/GRASP_LICENSE.txt). Chia theo người như trước. Sáu người 0, 1, 4, 5, 6, 7 có 432 quỹ đạo, mỗi nhóm vật có 72. Người 8 và 9 có 144 quỹ đạo xác thực, 24 mỗi nhóm. Người 10 và 11 có 141 quỹ đạo kiểm tra hồi quy. Hai người này đã được dùng khi đánh giá các mô hình trước. Chương trình kiểm tra tệp, nhãn, dữ liệu hữu hạn và trùng quỹ đạo. Không dùng video hoặc ảnh khách hàng để huấn luyện.

## Quyết định và giới hạn

Thử 12 cách khớp với ba mức tỷ trọng cho mỗi họ chai, hộp, thanh và cốc. Chỉ áp dụng thay đổi khi sai số trung bình sau nội suy giảm tối thiểu 0,005 cm, không tăng ở từng người, không tăng khi đo thô, sau neo hoặc trong một phần ba cuối, tăng tối đa 0,01 cm mỗi ngón và sai phân bậc ba tăng không quá 5%. Chai có 14 cấu hình đạt, hộp có 4. Chọn một cấu hình theo sai số nội suy thấp nhất cho mỗi họ đạt. Giữ nguyên nhóm thanh và cốc vì chưa đạt, giữ nguyên tấm phẳng và xúc xắc ngoài phạm vi. Khóa lựa chọn trước khi kiểm tra người 10 và 11. Cả hai nhóm đã chọn đều vượt kiểm tra đã đặt. Thời gian huấn luyện và xác thực 6,38 giây trên CPU một luồng.

| MAE sau nội suy, cm | Huấn luyện | Xác thực | Hồi quy |
|---|---|---|---|
| Chai | 1,10456 → 1,09659 | 0,99634 → 0,98521 | 1,25062 → 1,23971 |
| Hộp | 1,01418 → 1,00844 | 0,94354 → 0,93631 | 0,94144 → 0,93300 |
| Sáu họ lấy trọng số bằng nhau | 1,05268 → 1,05039 | 0,92850 → 0,92544 | 1,02868 → 1,02546 |

MAE tính sau nội suy theo 61 mốc chuẩn hóa với trọng số bằng nhau cho từng người và ngón. Trong một phần ba cuối, MAE hồi quy giảm từ 0,51849 xuống 0,49955 cm với chai và từ 0,47311 xuống 0,45032 cm với hộp. RMS sai phân bậc ba của chai tăng nhẹ từ 0,001007 lên 0,001037 cm. Với hộp, chỉ số này giảm từ 0,001010 xuống 0,000954 cm.

`pickup.py` dùng chai cho `bottle` và `beauty`, hộp cho `box` qua `case` và `compact`. Thử 301 mốc cho từng cách dựng cũ và nâng cao ở năm nhóm ảnh kiểm tra. Đường tiến, cổ tay và ngón khi đã nhấc vật không thay đổi. Thay đổi lớn nhất ở cảnh tiếp cận nâng cao là 0,179 cm với mỹ phẩm và 0,159 cm với hộp. Tín hiệu nhỏ có thể khó nhận thấy trên video. Chưa đo lực cầm, va chạm ngón và độ giống người với sản phẩm thật. Không thay đổi góc nhìn, ảnh sản phẩm, thao tác điện thoại hoặc hình học bàn tay.

## Tái lập

Thực hiện trên PowerShell trong thư mục gốc với môi trường dự án, NumPy và SciPy. Thay `$csv` bằng nơi chứa 20 tệp dữ liệu đã xác minh.

```powershell
$out = Join-Path $env:TEMP ("LinhProductGrip-" + [guid]::NewGuid().ToString('N'))
python -B -m pilot.train_product_grip $csv $out
$lock = (Get-FileHash "$out\selection.json" -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_product_grip $csv $out --historical $lock
```

Tệp `selection.json` ghi các cấu hình, dữ liệu huấn luyện và xác thực. Tệp `historical.json` ghi đánh giá duy nhất trên tập kiểm tra. Nhánh thử này có SHA-256 trọng số `85140fcda3ebf5dba55fad110dc0082396639be483e0620a5049fc87cfc873ba`. Lệnh huấn luyện ghi thư mục mới, không thay tệp đang chạy.
