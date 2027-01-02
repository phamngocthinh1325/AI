# Mô hình chuyển động lọn tóc trong Linh Studio

Bản này chỉ điều khiển các lọn tóc buông của Linh trên những ảnh gốc có tọa độ đã hiệu chuẩn. Tóc ngắn của Minh dùng lớp tách nền và chuyển động đầu. Mô hình tài nguyên thấp chạy bằng NumPy và OpenGL. Không gửi ảnh ra ngoài.

## Dữ liệu và cách học

- Tám tệp BVH của CMU được kiểm tra bằng SHA-256 trong `pilot.train_body.dataset`. Dùng chuyển động đầu, cổ, thân ở 30 Hz. Không có quỹ đạo tóc thật.
- Nhãn là góc từ hệ bốn đoạn nối có trọng lực, lực cản và đàn hồi. Các hệ số vật lý và quy đổi bề rộng miệng 5 cm là giả định. Không dùng video khách hàng để train.
- Với mỗi bên tóc, mô hình dùng độ nghiêng và gia tốc ngang của chân tóc trong 24 mẫu gần nhất để dự đoán bốn góc. Hai bên dùng chung 192 hệ số hồi quy ridge. Trên GPU, mỗi đoạn giữ độ dài theo góc tiếp tuyến trước khi phối hợp phần chạm cổ áo. Vùng sát vai trái nối về ảnh áo. Lớp gốc và lớp tóc không vẽ đè lên phần sản phẩm đã đánh dấu lúc tách.
- Train trên 18_08 đến 18_10 (1.033 mẫu), chọn hệ số ridge trên 18_11 (478 mẫu). Bốn đoạn 19_08 đến 19_11 (1.511 mẫu) dùng để kiểm tra hồi quy sau khi lưu. Nhân vật 19 đã được dự án sử dụng để kiểm tra trong quá khứ.
- Cả bốn đoạn hồi quy đều giảm sai số so với mô phỏng ở vị trí, ngọn tóc, vận tốc và gia tốc. Ví dụ trên đoạn chọn cấu hình 18_11, RMS sai số ngang ở ngọn giảm từ 0,009186 xuống 0,000045 bề rộng miệng. Đây là phép đo độ khớp với một mô hình vật lý tuyến tính ở góc nhỏ, không thể quy đổi sang phần trăm giống tóc thật. [Kết quả](pilot/hair_fit.json)

## Chạy và kiểm tra

Trên PowerShell, sau khi cài theo README, mở phiên mới. Mặc định là `chain`. Đặt `$env:LINH_HAIR='legacy'` trước khi mở lại để dùng chuyển động ngọn tóc phiên bản trước với nền tách riêng. Đổi mã, chế độ hay trọng số sẽ đổi phiên bản checkpoint. Giữ nguyên cấu hình cho tới khi hoàn tất một lượt dựng.

```powershell
Set-Location 'D:\ATN\AI'
$env:LINH_HAIR='chain'
& '.\Linh Studio - Motion 3.cmd'
```

Các lệnh kiểm tra và train lại cần Python của dự án, SciPy cho bước train và thư mục chứa tám tệp BVH hợp lệ. Dùng thư mục đích chưa tồn tại. Lệnh huấn luyện không tự ghi đè bộ đang chạy.

```powershell
$env:PYTHONPATH="$PWD;$PWD\.deps"
python -P -B -m unittest test_hair
python -P -B -m pilot.check_hair
python -P -B -m pilot.train_hair .\cmu .\tmp\bend-next
```

## Đối chiếu cục bộ

- [Cận cảnh 0,5×, không tiếng](output/pilot/hair-chain-02/shirt/compare-slow.mp4) · [Có tiếng](output/pilot/hair-chain-02/shirt/hair-close.mp4) · [Áo](output/pilot/hair-chain-02/shirt/compare.mp4) · [Điện thoại](output/pilot/hair-chain-02/swipe/compare.mp4) · [Số đo](output/pilot/hair-chain-02/metrics.json). Tệp output nằm trên máy dựng.
- Bên trái đã có tách nền và tóc. Bên phải thêm mô hình bốn đoạn. Cả hai dùng cùng ảnh, tiếng, mốc môi, SRT và nhịp cắt. Bản dọc 1080×1920, 30 fps. Chênh thời lượng hai luồng là 13,33 ms và 27,67 ms. Phép đo không xác nhận đồng bộ từng âm tiết. Một khung ít thay đổi trong cả hai bản điện thoại.
- Dựng áo 38,274 giây và điện thoại 17,391 giây trên Intel Iris Xe, có chạy đồng thời kiểm thử. Không dùng làm benchmark tốc độ. Áo giữ hình in năm cánh ở 454/454 khung. Dừng có kiểm soát sau hai khối, mở lại journal và dùng lại 120 khung. Mã băm toàn bộ 454 khung RGB trùng bản dựng liền mạch. Chưa kiểm tra mất điện thật.
- Kiểm thử cuối gồm 321 Python và 22 Node đạt. Chưa có chấm điểm độc lập. Chuyển động khác biệt nhẹ, có thể còn viền mờ hoặc đứt sợi mảnh sát cổ áo. Chưa mô phỏng va chạm tóc 3D với bàn tay hoặc tai nghe.
