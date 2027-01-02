# Linh Studio · Kiểm chứng mặc thử và huấn luyện tay áo

## Video để tự xem trên máy đã dựng

| Tệp | Nội dung |
| --- | --- |
| [Video cũ đã lưu](output/pilot/motion-3-01/shirt/trial.mp4) | Đối chứng trước khi sửa. Từ 7,44 đến 11,52 giây chỉ thấy ảnh áo. |
| [Hai cách dựng cùng lời thoại](output/pilot/wear-02/compare.mp4) | Trái dùng lịch cắt cảnh cũ với thuật toán ghép áo mới, phải dùng mặc thử xuyên suốt. Bản ghép chỉ để so sánh. |
| [Mặc thử mặc định](output/pilot/wear-02/direct.mp4) · [SRT](output/pilot/wear-02/direct.srt) | Bốn cảnh với áo đỏ sao vàng, lời và giọng từ bộ thử cục bộ. |
| [Tay áo học từ chuyển động](output/pilot/wear-02/ridge.mp4) | Cùng ảnh, mốc môi, lời, âm thanh và camera. Chỉ thay cách suy ra độ nâng cánh tay. |
| [Sau khi tiếp tục](output/pilot/wear-02/resume.mp4) · [Dữ liệu đối chiếu](output/pilot/wear-02/comparison.json) | Bản mặc định dừng sau 120 khung rồi nạp lại checkpoint. |
| [Chỉ tải ảnh](output/6d8a771fac1f4800bfe5cc3c51314177.mp4) · [SRT tự tạo](output/6d8a771fac1f4800bfe5cc3c51314177.srt) | API tự nhận áo, viết lời và đọc bằng Piper, không gửi tên, nhóm, SRT hoặc giọng. Đã tắt nhạc để nghe rõ lời. |
| [Dừng hẳn tiến trình thử rồi khôi phục bằng API](output/a40aed483bc94619994fdbfec9422d5f.mp4) | Hai tiến trình Python dùng cùng mã lượt dựng. Tiến trình sau dùng lại 120/454 khung. |

Các tệp trong `output` nằm ngoài Git. Không có người tham gia chấm mù. Chưa có bằng chứng về mức độ giống người thật. Nên xem nhịp chỉ cổ áo khoảng giây 5–6, chuyển cỡ cảnh ở giây 7,44 và cảnh kết sau 11,52 giây.

## Nguyên nhân và cách sửa

- `products.py` trong `make_review` và `recognize` dùng ngưỡng chênh lệch CLIP 0,008. Ảnh thử có chênh lệch nhóm khoảng 0,0018 nên trước đây rơi về sản phẩm chung. Khi các nhãn áo ở gần đỉnh, bộ nhận diện mới kiểm tra cả đường bao hai tay và thân áo. Ưu tiên nhóm hoặc tên cụ thể người dùng nhập. Nhãn chưa chắc chắn ở các loại khác vẫn có thể cần sửa thủ công.
- `ai.py`, `templates/index.html`, `static/app.js` và `movie.py` đưa ảnh tải lên qua mặc thử mặc định khi phù hợp. Trước đây chế độ giữ dáng gốc có thể đưa áo lên bàn. Lịch `filming.arrange` từng có thể chèn ảnh gốc dù đã có ảnh mặc. Đã giữ lịch cũ cho người tắt chế độ mới.
- `garment_fit.py` kiểm tra mặt nạ áo ngắn tay, lấy mẫu riêng vùng vai, tay, cổ, ngực và eo, giữ tỷ lệ vùng hình in tương phản khi xác định được. Bảo toàn đường viền da, vùng tóc, bóng và nếp ở ảnh gốc. Áo mới thay phần màu và chất liệu nhìn thấy của áo cũ trong khuôn có sẵn. Thuật toán không đo kích thước thật hay dự đoán mặt sau.
- `wardrobe.py` chọn một ảnh khớp, kiểm tra mã ảnh nền, dùng chung một bề mặt RGB qua các cảnh, kiểm tra lại mã bề mặt và cấm lớp sản phẩm rời. Máy quay đổi khung trên cùng hệ tọa độ. Câu phủ định chặn động tác chạm. Cảnh gần được căn để cánh tay buông không xuất hiện cạnh bàn tay chỉ cổ áo. Chế độ liền cảnh giữ một góc. `wear_catalog.py` giới hạn các khuôn theo hình học và loại sản phẩm.
- `choreography.py`, `coupling.py`, `drape.py`, `motion.py`, `scenes.py`, `actor_layers.py` và `filming.py` dùng chung trục thời gian giữa mắt, đầu, thân và tay. Chuyển trọng tâm có tăng giảm tốc. Vùng sườn, tay áo và cánh tay nhận độ nâng theo bên. Giữa ngực ít chịu biến dạng. Vải tận dụng nếp có sẵn, chưa có mô phỏng vật lý vải hoặc thao tác kéo căng bằng hai tay.
- `checkpoints.py` lưu cấu hình, mã mô hình và ảnh đã khớp. Các cảnh chia sẻ bản ảnh này sau khi khôi phục. Dữ liệu tư thế lưu cả ba kênh nâng tay áo trái, phải và xoay thân. Phiên bản mã, môi trường chọn mô hình và tài nguyên phải khớp checkpoint. Không ép khôi phục từ phiên bản mã đã thay đổi.

## Huấn luyện ngoại tuyến

Dùng dữ liệu [CMU Graphics Lab](https://mocap.cs.cmu.edu/) với hỗ trợ NSF #0196217, [bản BVH đã định phiên bản](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871/data). Kiểm tra SHA-256 tám tệp trước khi xử lý. Không dùng phim tham chiếu, khuôn mặt hoặc giọng người dùng làm dữ liệu train. Khớp xương đòn cố định trong bộ này, nên mục tiêu học là thay đổi góc cánh tay trên. Đầu vào là góc đầu và độ cao hai cổ tay suy từ cùng bộ xương. Chưa có nhãn độ rủ của vải hay cử chỉ mặc thử thật.

- `pilot/train_drape.py` chọn Ridge theo kiểm định chéo, lần lượt giữ riêng mỗi đoạn của người 18 trước khi tạo bản đối xứng. 1.511 mẫu ở 30 Hz từ bốn đoạn, thử 64 cấu hình. Sau khi chốt mới đánh giá người 19 cùng bốn hoạt động, cũng 1.511 mẫu. Đây là phép kiểm tra hồi quy trên người khác, đã từng dùng cho dự án. Tệp `assets/drape.npz` có 70 trọng số, kiểm tra SHA-256 khi nạp. [Số đo từng đoạn](pilot/drape_metrics.json).
- `pilot/train_drape_residual.py` thử thêm 48 cấu hình Huber dự đoán sai số của cách tính trực tiếp. Sai số tay áo quy đổi trung bình trên kiểm định chéo tăng từ 0,56592° lên 0,56996°. Không dùng tập người 19 cho ứng viên bị loại, không đưa trọng số này vào ứng dụng. [Số đo kiểm định](pilot/drape_residual_metrics.json).

| Cách dự đoán | Sai số góc cánh tay trên người 19 | Sai số thay đổi góc mỗi khung | Sai số tay áo quy đổi |
| --- | ---: | ---: | ---: |
| Cố định | 15,817° | 2,466° | 1,727° |
| Trực tiếp, mặc định | 11,171° | 1,843° | 1,147° |
| Ridge, thử nghiệm | 11,277° | 1,826° | 1,159° |

Các giá trị là trung bình theo đoạn, mỗi đoạn có trọng số bằng nhau. Ridge giảm sai số thay đổi góc nhưng tăng sai số góc so với cách trực tiếp. Giữ mặc định trực tiếp. Có thể thử bằng `$env:LINH_DRAPE_MODEL = 'ridge'`, đóng phiên cũ và chạy lại Motion 3. Đặt `$env:LINH_DRAPE_MODEL = 'direct'` để quay về mặc định.

## Kiểm tra video

Máy thử dùng Intel Core i5-12500H, RAM khoảng 16 GB và RTX 3050 Laptop 4 GB. Nhật ký luồng thật ghi OpenGL trên Intel Iris Xe và ONNX Runtime trên CPU. Không có đo tốc độ CUDA. Huấn luyện dùng CPU. Không cần khóa API, phí dịch vụ ngoài bằng 0, chưa tính điện và thời gian máy.

Các lần gọi cục bộ qua Flask test client với cấu hình Motion 3, bật lưu mốc, cho kết quả sau.

| Lượt dựng | Thời gian đo | Khung hình | Phát hiện sao 5 cánh | Chênh độ dài hình và tiếng |
| --- | ---: | ---: | ---: | ---: |
| [Mặc định](output/a5a3b515096c417bbc888d24a060722b.mp4) | 40,1 giây | 454 | 454 | 13,33 ms |
| [Ridge](output/74c11164b03a4f869fb0243f95c4dc07.mp4) | 43,6 giây | 454 | 454 | 13,33 ms |
| Chỉ ảnh và giọng tự tổng hợp | 42,8 giây | 320 | 320 | 28,67 ms |
| Khôi phục ở khung 120 | 28,1 giây tính từ khi tiếp tục | 454 | 454 | 13,33 ms |

- Video dọc 1080 × 1920, 30 fps, H.264 yuv420p, AAC 48 kHz. Mốc bắt đầu hai luồng trùng nhau. Bản mặc định đạt 10,43 Mbps. Bốn câu và mốc SRT trong bản dùng giọng thu khớp đầu vào khi phân tích lại. Chỉ báo miệng hoạt động lúc im lặng bằng 0 ms, không phát hiện đứng hình. Đây là kiểm tra đường điều khiển môi và đồng hồ A/V. Chưa có chấm khẩu hình bằng người xem.
- `pilot/check_worn.py` giải mã toàn bộ video, đo ở chiều rộng 432 px, tìm ngôi sao và vùng áo đỏ, so mặt nạ đã chuẩn hóa với ảnh gốc. Phép đo dành riêng cho mẫu áo này. Bản cũ có 122/454 khung chỉ hiện ảnh áo, 332 khung còn lại bị báo hình in nhỏ. Bản API mặc định mới không gặp hai cảnh báo đó. Độ trùng mặt nạ sao từ 92,55% tới 97,20%. Đo được cả hai biên thân ở 334 khung, tỷ lệ rộng hình in trên thân áo khoảng 58,54–61,19%, ảnh nguồn 57,11%. 120 khung cận không đủ hai biên để đo tỷ lệ này. Không thể kết luận khớp màu tuyệt đối, không sót một điểm vải cũ hoặc không xuyên tay chỉ dựa vào phép đo.
- `pilot/compare_worn.py` căn giọng một lần để loại sai khác giữa các lần tạo mẫu phát âm. So sánh cả đường môi, thời gian cắt, âm thanh và bề mặt. Phép so sánh ban đầu yêu cầu hai MP4 trùng byte đã thất bại. Lần đo bổ sung giải mã và băm đủ 454 khung RGB của các đoạn trung gian không mất dữ liệu. Hai bản trực tiếp và tiếp tục sau 120 khung cùng SHA-256 `85cf382edf2caefa7c12d47be46f464b1205901b4500e67159f32ac2b0c2a75a` trước mã hóa. Âm thanh đã giải mã trùng nhau. Sau nén H.264, byte MP4 vẫn khác. Không bảo đảm đầu ra MP4 trùng từng byte.
- Kiểm thử bằng `python -B -m unittest discover -v` đạt 280 bài. `node --check static/app.js` và `node --test --test-isolation=none test_upload.cjs` đạt 22 bài Node. Bộ thử mới gồm `test_wardrobe.py`, `test_wear_catalog.py`, `test_drape.py`, `test_check_worn.py` và phần bổ sung trong `test_upload.cjs`.

## Phạm vi thực tế

| Loại | Đã thử | Giới hạn |
| --- | --- | --- |
| Áo thun tay ngắn | Ảnh sản phẩm người dùng cung cấp, video và kiểm tra từng khung | Khuôn chính diện, cổ tròn. Nếp và dáng phụ thuộc tư thế gốc, ảnh nhỏ có thể mờ khi phóng. |
| Polo, sơ mi | Mẫu tổng hợp có cổ và nẹp tương phản, từ chối khi thiếu nẹp | Chỉ tay ngắn, đóng cúc. Chưa có video từ ảnh thật. |
| Quần dài ống đứng, chân váy dài, giày thể thao thấp cổ, mũ vành, kính, đồng hồ, vòng cổ | 14 khung OpenGL trên bảy hình tổng hợp, hai cỡ cảnh mỗi loại | Chưa có kiểm thử thẩm mỹ với ảnh thật. Giày phải có cả đôi, tách nhau, chính diện. Ảnh giày mẫu chụp nghiêng chồng lên nhau bị từ chối. |
| Áo khoác, hoodie, áo dài tay, váy liền, nhẫn, khuyên tai và kiểu chưa có khuôn | Báo thiếu khuôn khi nhận diện được loại | Không tự dựng mặt khuất. Tắt mặc thử nếu chủ động chọn cách trưng bày khác. |
| Tai nghe, mỹ phẩm, điện thoại và túi | Giữ luồng đeo tai nghe hoặc chọn cách cầm có kiểm tra hình học khi phù hợp | Chưa chứng minh được thao tác dùng thật hoặc đeo túi trên vai. Vật không đủ điểm cầm có thể phải dùng cảnh bàn. |

Ảnh Linh cố định cho phép hiệu chỉnh đường may và vùng che khuất một lần. U²-Net tách nền, CLIP gợi ý loại và Depth Anything hỗ trợ độ sâu. Không thêm DensePose hoặc mô hình phân vùng người mới cho ảnh nền cố định. Mọi góc dùng cùng một bản áo và cùng quỹ đạo chuyển động. [CatVTON](https://huggingface.co/zhengchong/CatVTON) mô tả khoảng 8 GB VRAM ở 1024 × 768 và điều kiện CC BY-NC-SA 4.0. [IDM-VTON](https://github.com/yisol/IDM-VTON#license) cũng ghi giấy phép CC BY-NC-SA 4.0 cho mã và trọng số. Chưa cài hoặc thử hai bộ này. Cần kiểm tra quyền thương mại và phần cứng trước khi dùng cho quảng cáo.

## Chạy lại trên Windows

Dùng PowerShell ở thư mục Linh Studio. Xem phần cài đặt Windows trong README để cài môi trường nền. Với máy đã có mô hình, không cần tải thêm để dựng. Đóng phiên cũ trước khi mở bản mới.

```powershell
Set-Location 'D:\ATN\AI'
& '.\Linh Studio - Motion 3.cmd'
```

Để khôi phục, mở lại cùng cấu hình và bấm **Tiếp tục dựng**. Chương trình kiểm tra checksum và tiếp tục từ đoạn 60 khung hợp lệ gần nhất. Có thể phải dựng lại phần chưa ghi xong.

Khi cần tái lập phép đo, cài thêm SciPy và PyAV trong môi trường kiểm thử. Đặt tám tệp BVH ở cùng thư mục theo README. Bộ so sánh cần ba tệp cục bộ `source.png`, `voice.srt` và `voice.wav` trong `output/pilot/shirt`. Đặt đường dẫn đầu ra mới cho mỗi lần chạy.

```powershell
New-Item -ItemType Directory -Force .\tmp | Out-Null
python -B -m pilot.train_drape .\cmu .\tmp\drape-01
python -B -m pilot.train_drape_residual .\cmu .\tmp\residual-01
python -B -m pilot.compare_worn .\output\pilot\wear-next
python -B -m pilot.check_worn .\output\pilot\wear-next\direct.mp4 --cuts 0 3.44 7.44 11.52 15.12
```
