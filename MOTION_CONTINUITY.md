# Linh Studio · Huấn luyện chuyển động và kiểm tra video

Đợt thử ngày 02/01/2027 trên máy Windows. [Mở sáu cặp video](output/pilot/continuity-01/index.html) rồi chọn **Song song** để xem bản trước bên trái, bản mới bên phải. Có thể chuyển sang từng bản gốc ở cùng mốc, chọn 0,5× hoặc 0,25×. Các MP4, SRT và trang xem nằm trên máy dựng, ngoài Git.

## Phạm vi và cách dùng

```powershell
Set-Location 'D:\ATN\AI'
& '.\Linh Studio - Motion 3.cmd'
```

Đóng ứng dụng cũ trước khi mở phiên mới. Bộ lọc bật mặc định cho các luồng dựng qua `Follow`. Motion 3 còn bật chuyển động cổ tay và các thao tác chuyên biệt. Không cần tải thêm mô hình khi chạy bản đã cài. Để thử tắt bộ lọc, các cửa sổ điều chỉnh chuyển động phụ và nội suy giữa hai mẫu, đặt `$env:LINH_CONTINUITY='0'` trước khi mở. Dùng `$env:LINH_CONTINUITY='1'` để bật lại. Công tắc này giữ các thay đổi về góc quay, chạm áo, vuốt và đổi tay. Bản trước trong video được dựng từ mã cũ trước khi cài toàn bộ thay đổi đợt này.

Khi khôi phục một lượt dựng, dùng cùng mã, cấu hình và trọng số với lượt ban đầu. Giữ thư mục checkpoint và chọn tiếp tục trong giao diện. Thay cấu hình giữa chừng có thể làm mốc lưu mất hiệu lực.

## Những gì đã được huấn luyện

- `pilot/train_continuity.py` học 4 bộ hệ số hồi quy ridge đối xứng, mỗi bộ 6 hệ số trong `assets/continuity.npz`. Mỗi thời điểm dùng tối đa 6 mẫu trước và sau ở 30 Hz. `continuity.py` kiểm tra SHA-256, dữ liệu hữu hạn và kích thước, giới hạn hiệu chỉnh riêng theo nhóm, giữ hai đầu và vùng giữ yên. Đây là bài toán phục hồi quỹ đạo. Không huấn luyện khuôn mặt, giọng, ngón tay, vải hoặc mô hình video tạo sinh.
- 8 bản ghi chuyển động BVH CMU có sẵn trên máy, số 08–11 của người diễn 18 và 19, được kiểm tra bằng mã băm. Mỗi người có 1.511 mẫu ở 30 Hz. Dùng 4 bản ghi của người 18 để chọn 1 trong 20 cấu hình mỗi nhóm, mỗi lượt giữ nguyên một bản ghi làm kiểm định. Khóa kết quả trước khi chạy kiểm tra hồi quy trên người 19. Người 19 từng được dùng cho các mô hình khác của dự án nên không coi đây là tập đánh giá hoàn toàn mới.
- Hai lần thử đầu đạt lần lượt 0/4 và 1/4 nhóm. Nhịp và biên độ của chuyển động toàn thân lớn khác với nhân vật cố định. Lần ba giảm nhiễu tần số cao của tín hiệu tham chiếu và quy đổi biên độ theo mẫu áo của bản cũ trước khi thêm nhiễu. Điểm chuẩn là đường đi đã quy đổi. Bốn điều kiện gồm đường sạch, nhiễu Gaussian, xung đột biến và mất mẫu có nội suy. Các lỗi đều được tạo có kiểm soát. Mức cải thiện dưới đây chỉ áp dụng cho bài thử này.
- [Chọn trọng số](pilot/continuity_selection.json) mất 1,19 giây, [kiểm tra hồi quy](pilot/continuity_regression.json) mất 0,683 giây. Hai lần đo này chạy trên CPU. `.gitattributes` giữ nguyên từng byte của bản ghi đã khóa khi chuyển máy.

| Nhóm | Giảm sai số tuyệt đối trung bình trên người 19 | Biên độ RMS sạch so với gốc |
|---|---:|---:|
| Đầu | 26,05% | 99,95–100,06% |
| Thân | 22,18% | 99,78–99,98% |
| Cổ | 22,46% | 99,87–99,97% |
| Cổ tay | 30,83% | 99,91–99,99% |

Sai số tính theo góc với đầu, thân, cổ và tỷ lệ chiều dài cánh tay với cổ tay. Mỗi bản ghi đóng góp một giá trị trung bình. Không quy đổi các số này thành điểm giống người thật.

## Thay đổi trong bộ dựng

- `coupling.py` dùng cùng quỹ đạo đầu để tính cổ, thân, tóc, khuyên tai, vải và bù hướng mắt. Trước đây các mẫu lấy gần nhất có thể trùng khi kết xuất ở thời điểm nằm giữa khung. Nội suy Hermite đơn điệu khắc phục bước nhảy này. Tư thế, nhịp mang đồ, ánh mắt và biểu cảm được xử lý theo cửa sổ riêng. Không lọc mốc khép môi, chớp mắt hay lực nắm bằng các cửa sổ đó.
- `wardrobe.py`, `filming.py` nối các góc trên cùng ảnh đã mặc bằng chuyển động theo thời gian tuyệt đối, đổi tỷ lệ theo log, giữ góc cố định trong lúc tay chạm cổ áo. Với cảnh mở 1,85 giây, mức đổi log tỷ lệ tối đa mỗi khung giảm từ 0,04495 xuống 0,02898. Không trộn hai ảnh nhân vật khác nhau.
- `interaction.py`, `motion.py` chỉnh quỹ đạo tay tiếp cận cổ áo, vị trí nghỉ ngoài khung cận và thời gian rút tay. Kiểm thử OpenGL chiếu điểm chạm tại nhiều vị trí và kiểm tra cả phần tay nhìn thấy.
- `phone_actions.py`, `pickup.py` chỉnh chuyển tiếp của điện thoại khi đổi tay, đầu ngón khi vuốt và tay đến gần hoặc rời vật. Các ràng buộc tiếp xúc, tỉ lệ sản phẩm khi cầm vẫn được kiểm tra. Phần này là thuật toán hình học.
- `movie.py`, `checkpoints.py` ghi nhận chế độ chuyển động và kiểm tra phiên bản khi mở mốc lưu.

## So sánh bản dựng

`pilot/compare_continuity.py` giữ nguyên ảnh, dữ liệu tiếng nói, âm thanh giải mã, tín hiệu khẩu hình, phụ đề, điểm cắt, số khung và thiết bị OpenGL trong từng cặp. Bản trước được dựng trước khi thay mã. Lưu giọng và mốc lời rồi dùng lại ở bản sau. [Chỉ số và mã kiểm tra](pilot/continuity_metrics.json) được ghi từ hai lượt trên cùng máy. Mỗi bên có 1.773 khung, khoảng 59,1 giây. Video gốc 1080 × 1920, 30 fps. Bản ghép so sánh có mỗi bên 720 × 1280.

| Xem so sánh | Khung | Giây dựng trước → sau | Chênh thời lượng hình và tiếng bản mới |
|---|---:|---:|---:|
| [Áo sao vàng](output/pilot/continuity-01/shirt/compare.mp4) | 454 | 35,23 → 33,81 | 13 ms |
| [Đổi tay](output/pilot/continuity-01/transfer/compare.mp4) | 305 | 20,72 → 22,38 | 9 ms |
| [Vuốt](output/pilot/continuity-01/swipe/compare.mp4) | 229 | 19,17 → 19,96 | 10 ms |
| [Nghe điện thoại](output/pilot/continuity-01/ear/compare.mp4) | 287 | 18,97 → 17,12 | 5 ms |
| [Cầm chai](output/pilot/continuity-01/bottle/compare.mp4) | 256 | 17,89 → 21,83 | 16 ms |
| [Minh chỉ sản phẩm](output/pilot/continuity-01/minh/compare.mp4) | 242 | 24,49 → 23,68 | 23 ms |

Thời gian đo trong vòng dựng, sau khi chuẩn bị tiếng. Tổng 136,48 → 138,79 giây qua một lượt mỗi bên. Máy có khoảng 16 GB RAM, RTX 3050 Laptop 4 GB. Bộ dựng thực tế báo Intel Iris Xe. Chênh thời lượng hai luồng không đo độ khớp từng âm tiết.

- `pilot.check_worn` trên MP4 áo ở chiều rộng phân tích 432 px nhận đủ ngôi sao 5 cánh ở 454/454 khung của cả hai bản. Không có cảnh báo trả về áo cũ. IoU hình in tối thiểu 0,9259 → 0,9254. Tính cả ranh giới cảnh, lấy căn bậc hai diện tích hình in làm kích thước tương đối, bước đổi lớn nhất giảm 86,81% → 2,51%. Mức giảm chủ yếu do máy quay chuyển liên tục giữa hai góc. Trên dữ liệu điều khiển vải, RMS sai phân bậc ba giảm 27,32% và biên độ RMS tăng 0,37%. Không đo từng nếp vải từ pixel.
- So sánh quỹ đạo bằng `pilot.evaluate_actions.sample("3", i/16)` cho 16 độ lệch trong một khung ở cùng tốc độ. Giữ nguyên phần lập lịch và đổi riêng mã thao tác cũ và mới. RMS sai phân bậc ba giảm 43,80% ở đường đi điện thoại khi đổi tay, 29,02% ở đường vuốt. Với cổ tay, giảm 14,76% ở đồng hồ, 12,27% ở chai, 12,94% ở hộp, 14,48% ở quai. Đường vật khi nhấc bốn nhóm này giữ nguyên. Tín hiệu chuyển lực hai tay và chạm tai không đổi trong phép đo tách riêng này.
- Dừng có kiểm soát sau 120 khung, mở lại bằng `Journal`, dùng lại 120 khung. Dữ liệu RGB giải mã từ các đoạn lưu trùng cả 454 khung với lượt dựng liên tục, các quỹ đạo và âm thanh cũng trùng. Chưa kiểm tra cắt nguồn máy thật.
- Điều chỉnh bổ sung cho cảnh mở và kết ngắn được kiểm tra bằng quỹ đạo sau khi dựng các cặp trên. Mẫu áo 3,44 giây đầu vẫn dùng thời lượng chuyển góc cũ. Các trường hợp sản phẩm khác không đi qua bộ nối góc áo này.

## Kiểm thử và giới hạn

- 290/290 bài Python qua `python -B -m unittest discover -v`, gồm `test_continuity.py`, `test_hand_path.py`, `test_object_continuity.py`. `node --check static/app.js` đạt và `node --test --test-isolation=none test_upload.cjs` đạt 22/22. `test_motion_ui.cjs` với Edge và API giả lập đạt ở 4 kích thước. Đã kiểm tra tải 18 MP4 của trang đối chiếu, chuyển bản ở giây 3,5 và tốc độ 0,5×.
- Nhân vật vẫn dựng từ bề mặt 2.5D và lưới tay có sẵn. Quan sát mẫu cho thấy tay cầm chai còn cứng, hình dáng bàn tay có thể khác khi chuyển góc, động tác đưa điện thoại lên tai phụ thuộc tư thế ảnh gốc. Độ phân giải ảnh nguồn hạn chế cảnh cận. Chưa có người xem chấm mù, chưa xác minh va chạm trong không gian 3D. Cần dữ liệu bàn tay và vật thể nhiều góc có nhãn tiếp xúc để huấn luyện trực tiếp phần nắm.
- Để tái huấn luyện, dùng NumPy, SciPy, 8 BVH khớp mã băm ở `pilot/train_body.py` và một thư mục kết quả mới. Ví dụ bên dưới giả định đã đặt các BVH ở `.\cmu`. Dùng mã băm in ra ở lần chạy đầu cho lần kiểm tra, giữ nguyên tệp giữa hai lần. Không tự động ghi đè trọng số đang hoạt động.

```powershell
$env:PYTHONPATH="$PWD;$PWD\.deps"
python -B -m pilot.train_continuity .\cmu .\tmp\continuity-fresh
$lock=(Get-FileHash .\tmp\continuity-fresh\selection.json -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m pilot.train_continuity .\cmu .\tmp\continuity-fresh --check $lock
```

Các mẫu thử video cần giọng và ảnh cục bộ trong `output/pilot` được chỉ ra ở `pilot.compare_continuity.fixture`. Sao lưu bản trước và bộ giọng đã khóa nếu chuyển máy. Để đo lại cần cả phiên bản mã trước lần thay đổi này và bản mới.
