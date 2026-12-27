# Thử nghiệm phối hợp thân trên và cổ

Trọng số thử trong `assets/coupling_trial.npz` chỉ tác động những cảnh có dùng `coupling.Follow`, như giới thiệu trên lòng bàn tay. Không đổi khuôn mặt, hình học, mô phỏng lò xo, giọng hoặc động tác mặc áo. Hoàn tất lượt dựng hiện có trước khi đổi phiên bản và khởi động lại ứng dụng. Dùng `base` để trở về trọng số mặc định.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$env:LINH_BODY_MODEL = 'trial'
python -B ai.py
```

## Dữ liệu và cách đo

Nguồn [CMU Graphics Lab](https://mocap.cs.cmu.edu/), hỗ trợ bởi NSF #0196217, [các tệp BVH dùng trong dự án](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871/data). Kiểm tra mã SHA-256 tám tệp trước khi xử lý. Mỗi người có bốn đoạn 08–11, sau khi lọc từ 120 xuống 30 Hz còn 522, 59, 452 và 478 khung.

Mô hình dự đoán sáu góc bằng hồi quy ridge với 35 đầu vào từ đầu và cánh tay. Bổ sung sai số thay đổi góc giữa hai khung vào hàm mất mát, tách tại ranh giới đoạn. Các hệ số cho góc khác trục và cho cánh tay được điều chuẩn riêng. Kiểm tra chéo trên người 18, giữ nguyên một đoạn để xác thực và chỉ phản chiếu ba đoạn huấn luyện. Đối chứng cũng được huấn luyện lại ở từng lượt. Thử 360 cấu hình, chọn hệ số ridge 0,2, phạt khác trục 32, phạt cánh tay 50, nhân sai phân với 15. Khớp lại trên bốn đoạn người 18, lưu `selection.json` và tệp trọng số trước khi đọc chuyển động người 19.

## Kiểm tra hồi quy trên người 19

Sai số tuyệt đối trung bình, mỗi đoạn cùng trọng số, mỗi vùng lấy trung bình ba trục. Góc sau giới hạn dùng đúng hàm tanh của bộ dựng.

| Đại lượng | Thân cũ → thử | Cổ cũ → thử |
|---|---:|---:|
| Góc sau giới hạn (°) | 2,7222 → 2,7210 | 3,4664 → 3,4916 |
| Sai phân góc (°/khung) | 0,4936 → 0,4709 | 0,6591 → 0,6300 |
| Sai phân bậc hai (°/khung²) | 0,4265 → 0,3953 | 0,5037 → 0,4768 |
| Góc trước giới hạn (°) | 2,7649 → 2,7234 | 3,3610 → 3,3561 |
| Độ lớn góc dự đoán sau giới hạn (°, không phải sai số) | 1,6739 → 1,5862 | 2,8433 → 2,6411 |

Cả bốn đoạn giảm sai số sai phân bậc nhất và bậc hai. Điểm có trọng số so với gốc 0,9847, thấp hơn là tốt hơn. Điểm dùng 50% góc giới hạn, 20% sai phân, 10% sai phân bậc hai và 20% góc thô. Sai số góc cổ tăng 0,73%. Nếu cân theo **từng khung** thay vì từng đoạn, sai số góc tăng ở cả thân (3,0429° → 3,0755°) và cổ (3,6392° → 3,7006°). Biên độ giảm khoảng 5–7%. Giữ mặc định cũ. Người 19 đã được dùng để đo mô hình trước, chưa có kiểm chứng trên diễn viên mới hay đánh giá người xem.

## Tái lập

Với môi trường dự án đã có SciPy, dùng thư mục chứa đúng tám tệp `18_08.bvh` đến `19_11.bvh`. Chương trình ghi thư mục mới và không cập nhật trọng số đang dùng.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$data = Join-Path $env:TEMP 'Linh-Direct-74fa4075116b4ac2925823395623b10f\mocap'
$out = Join-Path $env:TEMP ('Linh-Body-' + [guid]::NewGuid().ToString('N'))
python -B -m pilot.train_body $data $out
Get-FileHash -LiteralPath (Join-Path $out 'coupling_trial.npz')
python -B -m unittest -v test_body_model test_studio.Tests.test_coupling_model
```

Hai lần chạy CPU với Python 3.13.3, NumPy 2.5.2 và SciPy 1.18.1 mất 8,989 và 10,150 giây đến khi chốt trọng số. SHA-256 trùng nhau `c783485f5e498580e81371982021df328950a47f06e31554d5dd6419c14c17e5`. Đạt 5/5 kiểm thử chính và 8/8 với `trial` gồm điều khiển chuyển động, biểu cảm và nhịp mắt. Không dùng phim mẫu để train.
