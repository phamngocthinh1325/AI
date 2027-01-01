# Thời gian di chuyển cổ tay giữa hai điểm

Thí nghiệm ngoại tuyến dùng tám tệp BVH đã đối chiếu SHA-256 từ [CMU Graphics Lab](https://mocap.cs.cmu.edu/), tài trợ NSF #0196217. Dùng lại phép đọc của `pilot/train_kinetic.py` để tính tọa độ XYZ của hai cổ tay trong hệ quy chiếu vai, theo chiều dài xương từng người, ở 30 Hz. Không có nhãn cho từng thao tác cầm sản phẩm hay chỉnh trang phục.

## Cách học và kiểm tra

- Tìm các cặp cực tiểu của độ lớn vận tốc cổ tay. Lọc những đoạn quá ngắn, quá dài, có bước nhảy, dịch chuyển dưới 12% chiều dài tay hoặc tỉ lệ khoảng cách hai đầu trên chiều dài cung dưới 60%. Hai điểm này có thể còn chuyển động nhẹ. Khi dựng, bộ điều khiển yêu cầu dừng ở hai đầu để tiếp xúc ổn định.
- Đích học là tỉ lệ quãng đường đã đi dọc cung 3D, lấy mẫu tại 61 thời điểm chuẩn hóa. Mô hình chỉ chọn diễn biến tiến độ, hình học đường đi và thời điểm chạm do bộ dựng quyết định. Dùng đầu ra cho từng chiều riêng. Lúc hạ tay tính `1 - progress(t, duration)` với `t` là tỉ lệ thời gian đã hạ.
- Đối chứng là hàm đa thức bậc 5 cực tiểu độ giật của `motion.ease`. Học phần hiệu chỉnh bằng hồi quy ridge với phạt tích phân bình phương đạo hàm bậc ba. Đa giác điều khiển đơn điệu, ba nút bằng nhau ở mỗi đầu bảo đảm không lùi, vận tốc và gia tốc bằng 0 khi bắt đầu và dừng.
- Dùng 128 đoạn của người 18, mỗi lượt xác thực giữ nguyên một tệp. Có 21/96 cấu hình đạt. Cấu hình chọn là đa thức Bernstein bậc 12, 7 hệ số hiệu chỉnh có tác dụng, ridge 0,0001 và hệ số phạt 0,004. Một đường chuẩn hóa chung thắng các ứng viên phụ thuộc thời lượng. Thời lượng thực vẫn theo từng hành động.
- Chốt ứng viên trước khi đọc 155 đoạn của người 19. Người này đã có trong các đợt đánh giá khác, nên xem đây là kiểm tra hồi quy. Số lượt của các đoạn phim 08–11 là 30, 5, 44, 49 trong tập huấn luyện và 55, 4, 46, 50 trong tập hồi quy.

| Sai số tuyệt đối trung bình | Xác thực chéo 18 | Hồi quy 19 |
|---|---:|---:|
| Tiến độ | 6,7016% → 6,3111% | 6,3554% → 5,9633% |
| Vận tốc chuẩn hóa | 0,3647 → 0,3292 | 0,3559 → 0,3209 |
| Gia tốc chuẩn hóa | 4,0779 → 3,9113 | 3,9034 → 3,7388 |

Bốn đoạn hồi quy đều giảm sai số tiến độ. Trên đường chuẩn hóa, tốc độ cực đại giảm 6,57%, gia tốc cực đại tăng 2,05%, RMS đạo hàm bậc ba tăng 4,38% và đỉnh trị tuyệt đối đạo hàm bậc ba tăng từ 60 lên 85,43 so với đa thức cực tiểu độ giật. Các giá trị vẫn đạt ngưỡng giới hạn đặt trước. Phù hợp hơn với tiến độ cổ tay đo được không đồng nghĩa mọi đoạn video đều ít giật hơn. Cần xem bản dựng ở tốc độ thường.

## Tái lập

Chạy PowerShell tại thư mục gốc Linh Studio, với `$data` là thư mục chứa tám tệp từ `18_08.bvh` đến `19_11.bvh`.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$out = Join-Path $env:TEMP ("LinhFlight-" + [guid]::NewGuid().ToString("N"))
python -B -m pilot.train_flight $data $out
$lock = (Get-FileHash "$out\selection.json").Hash.ToLowerInvariant()
python -B -m pilot.train_flight $data $out --historical $lock
```

Hai lượt chạy trên người 18 cho cùng SHA-256 của trọng số `344a6a8f6a6ee8848b3d1a0d5fc9d4c00c3eb79d7d5b38b8b1baf926e25d6732` và cùng khóa `3dcd9e53f5f706f0ef7cd7f1324d16e6353694b2b3ed2e7f896a6f4ad7f20246`. Lượt đánh giá hồi quy chỉ chạy một lần. Đã kiểm tra đầu ra vô hướng và mảng, giá trị đầu cuối, tính đơn điệu, đầu vào không hữu hạn và tệp trọng số bị thay thế.
