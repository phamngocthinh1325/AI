# Linh Studio · Kết quả giai đoạn 2

Ngày kiểm tra 22/12/2026 trên Windows x64. Thư mục chạy là `D:\ATN\AI`. Các liên kết video bên dưới mở trên máy này khi Linh Studio đang chạy ở cổng 7860. Thư mục `output` không đưa vào Git.

## Xem thử

[So sánh cùng lúc, bản trước bên trái và bản sau bên phải](http://127.0.0.1:7860/media/8e60e56274c2444f8adb4bf3dd36ec02.mp4) · [Bản trước](http://127.0.0.1:7860/media/478f524ac03448df9a03cf6236b844dd.mp4) · [Bản sau](http://127.0.0.1:7860/media/ab4be8b0d1664bf5830b90126fbecfb6.mp4) · [Tải SRT](http://127.0.0.1:7860/media/ab4be8b0d1664bf5830b90126fbecfb6.srt)

Cả hai video dùng cùng ảnh điện thoại Mint minh họa, cùng kịch bản, SRT và WAV, tắt nhạc. Bản trước chạy trực tiếp trên mã cũ. Bản sau gửi multipart qua HTTP, thử gửi lặp cùng mã yêu cầu cả khi đang làm và khi đã hoàn thành. Hệ thống chỉ trả về một ID. Bản ghép ngang thu nhỏ mỗi phía để dễ đối chiếu. Hai bản dọc được dựng ở kích thước đích.

| Tiêu chí | Trước | Sau |
| --- | --- | --- |
| Cảnh | Trên tay, bàn, ảnh gốc, trên tay | Trên tay, nhấc và xoay, ảnh gốc, trên tay |
| Lịch cắt | 3,388 / 6,270 / 8,955 s | 3,388 / 8,223 / 10,025 s |
| Tay và vật | Ảnh đặt trên lòng bàn tay | 145 khung cận, trong đó 72 khung vật được nhấc. Phần hình chiếu còn thấy tối thiểu 92,58% trong cảnh này |
| Kiểm tra màu | Sai số trung bình cảnh ảnh gốc 3,13 | Cảnh ảnh gốc 3,52. Trung vị sai số màu phần vật khi cầm là 2,67 trên thang 255 qua 141 khung đã giải mã |
| Video | 368 khung, 10,64 Mbps | 368 khung, 10,71 Mbps |
| Chuỗi gần tĩnh dài nhất | 0 | 4 khung, khoảng 0,13 s |
| Tiếng, môi và phụ đề | 11 đoạn, 51 từ, chênh thời lượng 6 ms | Giữ nguyên 11 đoạn, 51 từ, chênh 6 ms. Cả hai lần bộ kiểm tra không phát hiện hàm chuyển động trong im lặng |

FFprobe xác nhận cả hai MP4 dùng H.264 yuv420p 1080 × 1920, 30 fps, video 12,2667 s, AAC 48 kHz dài 12,261 s. Giải mã về một kênh 48 kHz cho 588.800 mẫu trùng từng giá trị. Hai SRT trùng câu và mốc thời gian, chỉ khác quy ước xuống dòng. Chênh lệch thời lượng hai luồng và kiểm tra đường hàm không đo độ chính xác phát âm từng âm vị. Cần xem lại các âm ngắn, logo, ngón tay và mép ảnh. Bản thử có ảnh chỉ 456 × 900, có thể mờ khi quay sát.

## Nguyên nhân và tệp đã sửa

| Vấn đề xác định | Thay đổi thực tế |
| --- | --- |
| Hình sản phẩm trên lòng bàn tay dùng chung một kích thước, thiếu hành trình với tay và đóng ngón | `filming.py:176`, `scenes.py:99`, `motion.py:13`, `pickup.py:37,78,144`, `everyday.py:362` chọn theo nhóm CLIP, tên và mặt nạ, điều chỉnh tỷ lệ, liên kết lưới tay với điểm kẹp, phân lớp theo độ sâu, giữ tỷ lệ mặt vật và cho phép nghiêng hạn chế |
| Nhịp tay chỉnh đệm tai cố định | `filming.py:333` lấy thời gian với vật tròn làm xấp xỉ cho bàn tay và cổ tay. Ngón tay bám điểm neo theo đầu. Chỉ dùng khi hình tai nghe đủ điều kiện |
| Mép PNG làm nền xuất hiện sọc khi kéo dài các pixel ở biên | `presentation.py:193,216` dùng mặt nạ gốc, nền sáng và bóng mềm cho ảnh có độ trong suốt. Ảnh chụp đầy nền vẫn giữ nền |
| Thiếu kiểm tra khi tay che vật, mất tiếp xúc hoặc vật biến mất sau mã hóa | `pickup.py:144`, `quality.py:133` kiểm tra phần trước và sau tay trên mặt nạ ở từng khung, chiếu ngược màu gốc lên khung MP4 thu nhỏ và bỏ qua đoạn hòa cảnh. Dừng nếu mất tiếp xúc trong khi nâng hoặc màu lệch lớn liên tục. Cảnh báo nếu không đủ điểm để đo |
| Lượt dựng, mã gửi và khung hình trước đây phụ thuộc bộ nhớ tiến trình, luồng FFmpeg và thư mục tạm | `ai.py:160,288,407,451`, `checkpoints.py:79,130,146,173,293,309`, `movie.py:101,222`, `segments.py:31` lưu mốc dưới từng ID, khóa theo tiến trình, xác minh dữ liệu, tái dùng đoạn RGB không mất dữ liệu, cấp tên tệp riêng từng lần mã hóa và xuất bản sau kiểm tra |
| Thiếu thông tin phục hồi và ngưỡng tài nguyên | `resources.py:75,84,91`, `templates/index.html`, `static/app.js`, `static/app.css` thêm đo RAM/CPU/VRAM, nút tiếp tục hoặc hủy, báo số khung dùng lại và phần vật thấy được |
| Chưa có dữ liệu học về độ mở tay | `train_reach.py:93,102`, `reach_model.py:36`, `download_reach.py`, `assets/reach_data.json`, `assets/GRASP_LICENSE.txt`, `assets/reach_base.npz`, `assets/reach_candidate0.npz` đến `reach_candidate2.npz`, `assets/reach_best.npz`, `assets/reach_joint.json`, `assets/reach_metrics.json` lưu nguồn, trọng số, các phương án và chỉ số |
| Thiếu tình huống kiểm thử thực | `test_phase2.py`, `test_pickup.py`, `test_resources_win.py`, `test_restart.py`, `test_recovery_ui.py`, `assets/mint.png`, `assets/mint.srt`. Hướng dẫn ở `README.md` và `PHASE2.md` |

## Phạm vi mô hình và huấn luyện

Pipeline dùng CLIP nhận diện, U²-Net tách vật và Depth Anything ước lượng chiều sâu. Linh được dựng từ các ảnh nhân vật, bộ biểu cảm chuẩn bị sẵn, dữ liệu hàm và chuyển động, lưới OpenGL. Piper hoặc bản thu người dùng cấp âm thanh. Các trọng số mặt, môi, CLIP và giọng nói được giữ nguyên.

Đã huấn luyện MLP nhỏ bằng SciPy trên CPU với [Grasp-Dataset của Reyhaneh Sabbagh và cộng sự](https://github.com/Reyhaneh-Sabbagh/Grasp-Dataset/tree/83fa3bdcdda37b5f80978fc7f8c17a1de04dfc7b/reaching_features), kèm [giấy phép MIT](assets/GRASP_LICENSE.txt). Đối chiếu đủ 20 CSV theo kích thước và Git blob của phiên bản đã ghim. Dữ liệu gồm vận tốc và độ mở tay trong pha tiếp cận. Mỗi lần với tay được nội suy về 61 điểm. Kiểm tra nhóm người, nhãn, số mẫu, thứ tự thời gian, giá trị hữu hạn và biên đo. Tách theo người trước khi học.

- Lần đầu dùng người 0, 1, 4, 5 để học, người 6 để chọn và 7 để kiểm tra. Sai số tiến độ tiếp cận tăng từ 4,10 lên 4,19 điểm phần trăm, do đó giữ bản cơ sở. Xem [kết quả lần đầu](assets/reach_joint.json).
- Lần hai giữ nhánh tiến độ cổ tay và bàn tay của mạng cơ sở, ghép nhánh độ mở theo loại vật. Dùng 288 lần với tay của 0, 1, 4, 5 để học, 144 của 8, 9 để chọn và 141 của 10, 11 để kiểm tra, không loại thêm mẫu trong bước chuẩn hóa. MSE giảm từ 0,11717 xuống 0,05540. Sai số tuyệt đối trung bình phần thay đổi khoảng cách từ ngón cái tới bốn ngón giảm từ 1,484 xuống 0,988 cm. Sai số tiến độ tiếp cận giữ ở 3,643 điểm phần trăm. Mô hình dùng phương án số 2 theo chỉ số trong [báo cáo](assets/reach_metrics.json).
- Các con số này đo đầu ra hồi quy trước ràng buộc đồ họa. Dữ liệu kiểm tra cũng tham gia quyết định giữ hay loại phiên bản. Cần tập độc lập khác để đánh giá khả năng khái quát sau khi chọn phiên bản. Chưa đo độ tự nhiên bằng đánh giá mù trên người xem.

Mô hình học thời điểm tiếp cận và độ mở ngón. Lưới tay có khớp dùng tư liệu của cảnh Minh. Màu da, tỷ lệ và vị trí tay có thể khác giữa góc cận với cảnh Linh. Đường nâng, xoay, đưa gần và đặt xuống dùng ràng buộc hình học. Ảnh một mặt giới hạn góc xoay. Kiểm tra chồng lấp vùng trước và sau không chứng minh ngón tay tiếp xúc vật lý hay loại hết xuyên vật. Quai túi mảnh vẫn có thể thiếu độ cuộn ngón. Chưa tái tạo toàn bộ thao tác xỏ đồng hồ, mặc áo hoặc đeo tai nghe từ đầu bằng mô hình sinh video.

## Kiểm thử trên máy

| Thử nghiệm | Kết quả thực tế |
| --- | --- |
| Python | Đạt 74/74 gồm upload, xử lý lỗi và gửi lại, gần hết bộ nhớ, tệp hỏng, mốc phục hồi, tách dữ liệu, mô hình và OpenGL |
| Node, lint và kiểm tra cú pháp | Đạt 16/16. Ruff F và E9, compileall, node --check và git diff --check đều đạt |
| Giao diện Edge | Ảnh giả trả 400 bằng tiếng Việt, giữ ghi chú. Thay bằng ảnh tai nghe trả 202. Phát được 1080 × 1920, tải MP4 và SRT trùng tệp trên máy, tải lại trang đúng ID. [Xem lượt tai nghe](http://127.0.0.1:7860/media/f64e1c28c7404a49b4b4a25965d8f979.mp4) |
| Khôi phục trên Edge | Hai lượt thử trong thư mục tạm. Bấm hủy một lượt, tiếp tục lượt còn lại, phát được video, tải lại trang không còn mốc. Chỉ có một MP4 |
| Cầm vật | Intel Iris Xe dựng thật 80 khung thử qua 16 pha của 5 hình cắt kiểm soát gồm điện thoại, mỹ phẩm, đồng hồ, hộp và túi. Túi đặc hoặc quai hở bị từ chối. Hình thử không đại diện cho mọi sản phẩm thật |
| Dừng tiến trình sau hai đoạn | Đạt, dùng lại 120/237 khung. Gửi tiếp tục hai lần trả cùng ID |
| Dừng rồi phá đoạn thứ hai | Đạt, giữ đoạn đầu 60/240 khung, dựng lại từ đoạn hỏng |
| Dừng trong lúc mã hóa cuối | Đạt, dùng lại 239/239 khung và mã hóa lại. Cả ba ca dừng đột ngột đều hoàn tất 8 mốc, còn đúng một bản ghi và đã dọn thư mục lượt thử |
| RAM thật có giới hạn | Windows Job Object giới hạn tiến trình con 25 MiB. Bộ nhớ riêng 13 → 16 → 13 MiB. Khi còn 11 MiB, bộ kiểm tra chặn công việc và Windows từ chối cấp phát thử 24 MiB với MemoryError. Lúc đó máy còn 3.233 MiB khả dụng trên 16.004 MiB |
| CUDA không khả dụng | Chạy tiến trình con với CUDA_VISIBLE_DEVICES=-1. cuInit trả 100. ONNX image.onnx chạy bằng CPUExecutionProvider, thu vector 512 chiều hữu hạn, chuẩn hóa |
| Thiếu VRAM | NVIDIA RTX 3050 Laptop 4.096 MiB báo còn 3.962 MiB. Hàm kiểm tra từ chối yêu cầu 3.963 MiB trước khi cấp phát. Chưa thử lỗi hết VRAM thật hoặc suy luận CUDA |

Các ca kiểm thử dùng tiến trình thật cho RAM, ẩn thiết bị CUDA trên tiến trình con, đo VRAM bằng nvidia-smi và dừng riêng tiến trình dựng bằng cưỡng bức. Các ca giả lập lỗi I/O, timeout và lỗi worker trong bộ hồi quy là kiểm thử bổ sung. Chưa rút điện hay khởi động lại toàn bộ máy. Không làm đầy RAM hoặc VRAM hệ thống. Máy có thể hỏng dữ liệu nếu mất điện trước khi thiết bị lưu trữ ghi xong.

Máy dựng thực dùng Intel Iris Xe qua OpenGL. Bản Mint cuối có 7 đoạn trung gian. Thời gian worker ghi nhật ký khoảng 31 s. RSS cao nhất tại các lần ghi đoạn là 664 MiB, không tính toàn bộ tiến trình con hay đỉnh giữa hai lần đo. `checkpoint.metrics` và `checkpoint.blocks` ghi khoảng thời gian giữa các lần lấy mẫu. Cộng các đoạn để tính phần dựng, không lấy riêng giá trị kết sổ `render`.

## Cài và chạy trên Windows PowerShell

Trên máy hiện tại chỉ cần vào thư mục ứng dụng và chạy lệnh dưới đây khi chưa mở Linh Studio.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
python -X utf8 ai.py
```

Trên máy mới dùng Python 3.13 x64, Segoe UI, FFmpeg và FFprobe trong PATH. Kiểm tra có libx264, libx264rgb và bộ lọc ass. Cài trình điều khiển hỗ trợ OpenGL 3.3 rồi chạy tại thư mục mã nguồn.

```powershell
ffmpeg -hide_banner -encoders | Select-String 'libx264'
ffmpeg -hide_banner -filters | Select-String ' ass '
ffprobe -version
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_models.py
.\.venv\Scripts\python.exe -X utf8 ai.py
```

Tải các mô hình thiếu cần mạng. Khi đã có trọng số, ứng dụng dựng tại máy. Không cần khóa API. Giữ cả thư mục assets, templates và static. Không cần cài SciPy chỉ để dựng. Nếu muốn dùng GPU rời cho OpenGL, chọn python.exe của môi trường đang chạy trong Cài đặt Windows, Hệ thống, Màn hình, Đồ họa, Hiệu suất cao. Mở lại ứng dụng khi đã hoàn tất các lượt cũ. Đối chiếu `checkpoint.renderer` trong JSON đầu ra. ONNX của cấu hình này chạy trên CPU. Nếu không tạo được ngữ cảnh OpenGL 3.3, ứng dụng dừng và báo lỗi. Không có bộ dựng hoàn toàn bằng CPU.

- `LINH_MAX_JOBS` nhận 1, 2 hoặc 3, mặc định 3 tính cả lượt chờ. Một worker dựng mỗi lần. Hạn chế nhận thêm khi còn dưới 1.100 MiB và có việc đang chạy. Kiểm tra ở ranh giới các bước, thu gom bộ nhớ và dừng nếu còn dưới 512 MiB RAM hoặc hạn mức tiến trình. Kiểm tra ổ đĩa trước mỗi đoạn, dừng nếu trống dưới 768 MiB. Nên dành vài GB cho video dài.
- Khi bộ dựng báo NVIDIA và có số đo, ngưỡng VRAM dự phòng là 480 MiB cho 1080p và 280 MiB cho bản nháp. Đây là ngưỡng phòng ngừa. Cấu hình nhiều GPU có thể trả số liệu của GPU đầu tiên. Ứng dụng giữ nguyên độ phân giải qua các mốc. Đổi sang bản nháp cần tạo lượt mới.
- `LINH_REACH_MODEL` mặc định dùng best. Đặt `$env:LINH_REACH_MODEL='base'` trước khi mở ứng dụng để quay lại bản cơ sở. Dùng `Remove-Item Env:LINH_REACH_MODEL -ErrorAction SilentlyContinue` rồi mở lại để trở về mặc định. Hoàn tất các lượt cũ trước khi thay trọng số hoặc đổi mã.

## Thử tải ảnh và tiếp tục sau gián đoạn

1. Mở [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo), chọn `assets/mint.png`, tên **Điện thoại Mint**, nhóm **Điện tử**, tải `assets/mint.srt`, chọn bản chuẩn. Có thể dùng bản thu cùng lời hoặc để Piper đọc. Đổi giọng hoặc chỉ dùng SRT sẽ thay đổi nhịp so với video đối chiếu.
2. Bấm **Tạo video** một lần. Để có cảnh nhấc cần ảnh đủ rõ, có mặt nạ sử dụng được và lời dài ít nhất 7,6 s. Khi không xác định được cách cầm, ứng dụng chọn cảnh khác và cảnh báo. Các loại khác vẫn đi theo các chế độ có sẵn. Xem lại vùng tay, nhãn sản phẩm, phụ đề, sau đó tải MP4 và SRT.
3. Sau sự cố, mở lại `python ai.py` với phiên bản mã, mô hình và thiết bị dựng cũ. Mở trang chính, xem mục **Video đang dựng dở** và chọn **Tiếp tục dựng**. Không cần tải lại. Nút **Hủy và xóa mốc** xóa dữ liệu tạm của đúng lượt sau xác nhận. Không xóa thủ công thư mục `output/.resume` nếu còn muốn tiếp tục.
4. Nếu bản gốc hoặc cấu hình trong mốc đã hỏng, phải tải lại. Khi một tệp sau đó hỏng, chương trình giữ phần hợp lệ và dựng lại từ bước phụ thuộc đầu tiên. Đoạn chưa ghi trọn vẹn có tối đa 60 khung, tương ứng khoảng 2 giây video. Nếu phát hiện hỏng nhiều đoạn thì phần phải dựng lại sẽ dài hơn. Chưa có mốc cho các lượt chạy bằng phiên bản cũ trước khi nâng cấp.
5. Trạng thái trong `output/.resume/<id>/job.json` gồm ID, mã sản phẩm theo nội dung, thời gian, trạng thái, cấu hình, lỗi, phiên bản, danh sách tệp tương đối, SHA-256, số khung và thông số tài nguyên. Các bước gồm sản phẩm, kịch bản, âm thanh, nhân vật, chuyển động, môi, dựng và mã hóa. Đoạn RGB được FFprobe kiểm tra trước khi ghi mốc. Hoàn tất chỉ sau khi xác minh MP4, có bìa và SRT. Xem báo cáo ở `output/<id>.json` và `output/studio.log`.
6. Để phục hồi, thư mục riêng từng lượt lưu ảnh đã xử lý, lời, bản thu, giọng và dữ liệu trung gian cục bộ trong lúc làm hoặc bị gián đoạn. Tệp này không mã hóa. Chỉ chia sẻ video và phụ đề cần thiết. HTTP bổ sung GET `/api/recovery` và POST `/api/recovery/<id>` với trường action bằng resume hoặc cancel, cùng tiêu đề X-Linh-Studio có giá trị 1. API tạo video và lịch sử giữ đường dẫn cũ. Không có thay đổi lược đồ cơ sở dữ liệu.

## Tái lập phép thử và huấn luyện

Trong môi trường Python đã cài đủ phụ thuộc, có thể chạy độc lập như sau. Các ca restart chỉ dừng tiến trình con do bài kiểm thử tạo ra trong thư mục tmp. Kiểm thử Edge cần Microsoft Edge và playwright-core trong đường dẫn module Node. Bài test_browser cần ứng dụng đang mở trên cổng 7860 và tạo video thật. Bài test_recovery_ui tự mở cổng tạm.

```powershell
python -X utf8 -m unittest test_studio test_reliability test_phase2 test_pickup test_resources_win
node --test --test-isolation=none test_upload.cjs
python -X utf8 test_restart.py
python -X utf8 test_restart.py --corrupt
python -X utf8 test_restart.py --encode
node test_browser.cjs
python -X utf8 test_recovery_ui.py
```

Để huấn luyện lại, cài SciPy riêng, tải dữ liệu công khai và ghi kết quả vào hai thư mục thử. Kiểm tra các báo cáo và video trước khi thay trọng số. Dữ liệu CSV khoảng 229 MB. Trình tải kiểm tra tệp cục bộ và từ chối ghi đè nếu không khớp.

```powershell
python -m pip install scipy==1.18.1
python download_reach.py tmp/grasp
python train_reach.py tmp/grasp tmp/joint
python train_reach.py tmp/grasp tmp/frozen --freeze-wrist
Get-Content -Raw tmp/frozen/reach_metrics.json
```

## Ưu tiên tiếp theo

1. Thu các cảnh có quyền sử dụng với người, tay, mặt hàng và góc nhìn đồng bộ. Đánh dấu điểm chạm và pha đeo. Đối chiếu hướng dùng tư thế toàn thân và tiếp xúc như [GRAB](https://arxiv.org/abs/2008.11200) trước khi học động học cầm vật 3D.
2. Theo dõi các điểm logo, khớp tay và vật qua các khung trên video thực. Kiểm tra đồng bộ âm vị tiếng Việt bằng bộ nhãn độc lập, đặc biệt khi xoay đầu. Thêm đánh giá người xem trên nhiều hình dáng vật.
3. Đo trên máy có GPU phù hợp trước khi thử sinh video từ ảnh. Tài liệu [Wan2.1](https://github.com/Wan-Video/Wan2.1) nêu 8,19 GB VRAM cho bản T2V 1.3B. Đó là mẫu sinh từ chữ. Máy hiện có 4 GiB VRAM. Chưa cài, chạy hoặc tinh chỉnh Wan hay mô hình sinh toàn thân.
