# Linh Studio · Huấn luyện chuyển động cục bộ

Ngày 01/01/2027 · Nhánh `feat/validated-motion` · Dựa trên `50360a8`

[Xem bốn cặp A/B trên máy đã dựng](output/pilot/motion-refined-01/index.html). A bên trái là cấu hình mặc định của chế độ Nâng cao. B bên phải dùng các mô hình đã qua kiểm tra. Cả hai cùng chạy trên mã của lần thử, khác cấu hình trọng số và cách phối hợp tay, đầu, mắt khi bật Motion. So sánh này đánh giá cả nhóm thay đổi. Không thể quy hết khác biệt cho riêng một mô hình.

## Bật hoặc quay lại cấu hình gốc

Dùng máy đã [cài đặt Linh Studio](README.md) và tải sẵn các mô hình. Hoàn tất tác vụ còn dở bằng đúng phiên bản đã tạo chúng trước khi đổi phiên. Đóng máy chủ cũ rồi chạy từ PowerShell.

```powershell
Set-Location D:\ATN\AI
& '.\Linh Studio - Motion.cmd'
```

Chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng**. Với điện thoại, chuẩn bị ảnh rõ hai cạnh và câu thoại ở giữa đoạn dài ít nhất 7,6 giây, chẳng hạn “Mình đưa máy lên tai như lúc nghe điện thoại nhé.” Dùng ảnh mặt lưng cho lệnh này, ảnh mặt trước cho thao tác vuốt. [Điều kiện cho từng thao tác](PHONE_ACTIONS.md).

Cửa sổ Motion đặt `LINH_BODY_MODEL=balanced`, `LINH_LIP_MODEL=refined`, `LINH_REACH_MODEL=adaptive` cho tiến trình hiện tại. Phiên mới xuất cấu hình vào `motion_v3.models`. Ứng dụng chọn mô hình phù hợp cho mỗi cảnh. Nhãn cấu hình chỉ cho biết lựa chọn của phiên. Ví dụ, bộ điều chỉnh chai và hộp sẽ không chạy trên điện thoại. Sau khi đóng phiên Motion, mở `Linh Studio.cmd` từ môi trường mặc định để quay lại.

## Kết quả đo

Dữ liệu gồm chuyển động CMU, Grasp-Dataset và đặc trưng tiếng Việt tổng hợp từ Piper đã có trên máy. Không đưa phim tham khảo vào huấn luyện. Mỗi bộ trọng số được chọn trên tập xác thực rồi kiểm tra trên dữ liệu hồi quy từng dùng ở các đợt trước. Cả bốn tệp NPZ được chấp nhận đều trùng SHA-256 khi huấn luyện lặp lại trên máy này.

| Phần học | Kết quả hồi quy | Phạm vi |
|---|---|---|
| [Khẩu hình](pilot/LIP_REFINED.md) | MAE sau lọc 0,033798 → 0,027688, giảm 18,08% so với bản gốc. Khép hàm đủ 455/455 mốc hai môi | 88 câu học, 12 câu xác thực, 16 câu hồi quy, mỗi câu ba cách đọc. Nhãn do chương trình tạo. Sai số trước lọc cao hơn bản thử cũ. |
| [Thân và cổ](pilot/BODY_BALANCED.md) | MAE thay đổi góc từng khung giảm 3,97% ở thân, 3,98% ở cổ | Trung bình theo đoạn trên người 19. Góc sau giới hạn giảm sai số trung bình, riêng đoạn 08 kém hơn. |
| Nhịp cẳng tay | MAE tiến độ 11,2697% → 10,4415%. Sai số tốc độ chuẩn hóa 0,6593 → 0,5821 | 124 lần nâng/hạ của người 18, kiểm tra 140 lần của người 19. Chỉ học diễn biến thời gian. |
| [Độ mở ngón](pilot/PRODUCT_GRIP.md) | Chai 1,25062 → 1,23971 cm. Hộp 0,94144 → 0,93300 cm | 717 quỹ đạo, chia theo người. Chỉ đổi giai đoạn tiếp cận. Cốc và vật dạng thanh giữ nguyên vì chưa đạt. |
| Xoay cổ tay | Sai số góc giảm 16,90% ở xác thực, tăng 0,34% ở hồi quy. Sai số vận tốc tăng 1,19% | Chỉ 2/4 đoạn hồi quy tốt hơn dự đoán trung tính. **Loại khỏi bản chạy.** |

### Bàn tay và chuyển động khi nói

Trước đây tay không cầm vật dễ giữ nguyên tư thế xòe, hai vai thiếu tín hiệu riêng khi đưa máy lên tai, hướng nhìn có thể vẫn hướng vào tay cũ khi nhận lại cảnh toàn. `choreography.py` lấy thời điểm tiếp xúc của máy từ chính lịch chuyển động điện thoại. Tín hiệu nâng vai trái và phải đi riêng vào `coupling.py`. Khi đổi tay, chuyển tải trọng vẫn diễn ra nếu ngay trước đó là cảnh cận không thấy mặt. Góc nhìn chỉ điều chỉnh khi có hình học của nhân vật.

`pilot/train_forearm.py` kiểm tra tám tệp BVH, lấy thành phần thẳng đứng của hướng cẳng tay, lọc rồi tách các chuyển động dài 27–170 mẫu ở 120 Hz. Chuẩn hóa từng đoạn thành 61 mốc. Thử 24 cấu hình hồi quy ridge, lần lượt giữ lại từng đoạn phim của người 18. Cấu hình chọn có bảy hệ số hữu hiệu, ridge 2,56, cùng một đường tiến độ cho cả nâng và hạ. `forearm.py` ràng buộc đa thức Bernstein bậc 10 để tiến độ đơn điệu, vận tốc bằng 0 ở hai đầu. Từ nhấn và thao tác nghe điện thoại quyết định khi nào tay nâng, hạ và nghỉ. `presenter.py` áp dụng tiến độ vào tư thế tay đã hiệu chỉnh thủ công. Mô hình không suy ra góc cổ tay hay cách co từng ngón khi nghỉ.

`cinema.py` nạp bộ điều chỉnh khẩu hình. `reach_model.py` chỉ áp dụng trọng số mới với nhóm chai và hộp, bao gồm một số mỹ phẩm, hộp đựng đã nhận diện. `launch.py`, `movie.py` và `static/app.js` cung cấp cách mở và kiểm tra cấu hình. `motion.npz` lưu thêm kênh cẳng tay khi cần và giữ nguyên bốn kênh tóc, phụ kiện. Checkpoint chỉ phát lại với cùng mã, tài nguyên và mô hình. Nếu đổi phiên, ứng dụng từ chối trộn dữ liệu.

## Kiểm tra bằng video

| Cặp A/B | Khung hình mỗi bản | Thời gian dựng A / B (giây) | Chênh thời lượng hình và tiếng tối đa |
|---|---:|---:|---:|
| [Đưa lên tai](output/pilot/motion-refined-01/ear/compare.mp4) | 284 | 31,08 / 20,95 | 33 ms |
| [Đổi tay](output/pilot/motion-refined-01/transfer/compare.mp4) | 308 | 24,02 / 20,41 | 28 ms |
| [Cầm chai](output/pilot/motion-refined-01/bottle/compare.mp4) | 257 | 22,75 / 17,87 | 27 ms |
| [Áo đỏ sao vàng](output/pilot/motion-refined-01/shirt/compare.mp4) | 454 | 43,33 / 37,31 | 14 ms |

Các cặp nghe điện thoại và chai được dựng trước bản sửa riêng cho thao tác đổi tay sau cảnh cận. Cặp đổi tay và áo được dựng sau bản sửa. Ca đổi tay ngay sau ảnh cận có kiểm thử riêng với tín hiệu hai vai. Trong video so sánh, cảnh trước thao tác là cảnh người nói.

Thời gian riêng từng lần dựng, chưa tính đóng gói cặp so sánh. B dùng lại giọng của A. Không dùng các số này để kết luận về tăng tốc. Máy Windows, Python 3.13, i5-12500H, 16.004 MB RAM, RTX 3050 Laptop 4 GB. Huấn luyện bằng CPU, ONNX Runtime dùng CPU, bộ dựng báo Intel Iris Xe. Không gọi dịch vụ trả phí.

Đã giải mã đầy đủ 12 MP4 bằng FFmpeg, kiểm tra số khung và mã băm. Mỗi cặp có hai video 1080 × 1920 và một bản ghép 1440 × 1280, H.264 yuv420p 30 fps, AAC 48 kHz. Trong từng cặp, khớp ảnh nguồn, mốc cắt, phụ đề và mã băm âm thanh đã giải mã. Tệp SRT áo giữ nguyên từng byte. Thời điểm bắt đầu hai luồng bằng nhau. Chênh thời lượng làm tròn lên trong bảng. Bộ đo điều khiển môi báo 0 ms chuyển động khi im lặng. Các chỉ số này không đo trực tiếp độ khớp môi theo cảm nhận người xem.

Đã chạy `python -B -X utf8 -m unittest discover -v` đạt 237/237, `node --test --test-isolation=none test_upload.cjs` đạt 20/20 và `node --check static/app.js` đạt. Hai tệp kiểm thử mới là `test_motion_models.py` và `test_product_grip.py`. Kiểm tra gồm khép môi, tín hiệu hai vai, tiếp xúc trong cảnh OpenGL, giới hạn góc, trọng số sai và phát lại chuyển động từ checkpoint.

### Những gì còn thấy khi xem

Ở giây thứ 5 của cảnh nghe điện thoại, cẳng tay còn lại hạ xuống nhưng bàn tay vẫn mở. Cảnh đổi tay vẫn lộ khác biệt màu da và đường nối cổ tay. Hình cận điện thoại dùng lại trọng số ngón tay trước đây. Dữ liệu cầm nắm chỉ ghi lúc tiến tới vật, thiếu nhãn thật cho thao tác chuyển máy giữa hai tay, vuốt hoặc nghe. Muốn học ba thao tác này cần thêm các đoạn ghi có quyền sử dụng, đồng bộ tư thế hai bàn tay và vị trí điện thoại, với người kiểm tra riêng.

Cảnh chai chỉ thay đổi nhẹ lúc đưa tay tới vật. Mẫu chai là hình thử phẳng. Áo và tóc còn giới hạn theo hình gốc. Bộ dựng 2.5D và lưới tay vẫn giữ nguyên nguyên lý. Chưa huấn luyện lại mô hình video tạo sinh, nhận diện sản phẩm hay giọng nói. Chưa có người xem chấm điểm A/B.

## Tái lập ngoại tuyến

Dữ liệu lớn và tệp duyệt nằm trong `output/pilot` trên máy đã dựng, ngoài Git. Các thư mục `motion-refined-01/training` chứa lựa chọn cấu hình, kết quả hồi quy và bản ghi chạy lặp của bốn tệp đạt. Mỗi cảnh có `checks.json`, `verification.json`, `review.srt` và ảnh trích từ video. Các lệnh cần thư mục đầu ra mới.

```powershell
Set-Location D:\ATN\AI
$env:PYTHONPATH = "$PWD;$PWD\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$run = Join-Path $env:TEMP ("LinhMotion-" + [guid]::NewGuid().ToString("N"))
Expand-Archive -LiteralPath 'output\pilot\offline-training-01\training-inputs.zip' -DestinationPath $run
$data = Join-Path $run 'body'
$csv = Join-Path $run 'grip'
python -B -m pilot.train_forearm $data "$run\arm"
python -B -m pilot.train_wrist $data "$run\wrist"
python -B -m pilot.compare_models "$run\ear" --refined --case ear
python -B -m pilot.compare_models "$run\transfer" --refined --case transfer
python -B -m pilot.compare_models "$run\bottle" --refined --case bottle
python -B -m pilot.compare_models "$run\shirt" --refined --shirt
```

Dùng các hướng dẫn trong bảng để huấn luyện lại ba mô hình còn lại. Mẫu chai cần `output/pilot/natural-presentation-01/bottle/fixture.png`, áo cần `output/pilot/shirt` chứa ảnh, WAV, SRT. `pilot.compare_models` giữ nguyên tiếng trong từng cặp. Giọng tổng hợp có thể thay đổi giữa những lần chạy độc lập. Các lệnh huấn luyện chỉ xuất vào thư mục mới và không tự thay trọng số đang sử dụng.
