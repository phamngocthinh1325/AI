# Linh Studio · Đánh giá chuyển động V3

Ngày 22/12/2026 · Windows x64 · mã cơ sở `2246dcf`. **Giữ Tiêu chuẩn làm mặc định** cho tới khi có người đánh giá trực tiếp. Đã thử Nâng cao trong luồng nhiều góc, trên máy cục bộ. Chưa có bằng chứng cho kết luận giống người thật.

## Xem và đánh giá

- Mở [Linh Studio](http://127.0.0.1:7860/?mode=demo) trên máy chạy ứng dụng. Để đánh giá mù, hãy dùng phiếu riêng trước khi xem các liên kết có nhãn dưới đây. Hướng dẫn tạo phiếu nằm cuối báo cáo.
- [MP4 cũ mà người dùng chỉ định](http://127.0.0.1:7860/media/8e60e56274c2444f8adb4bf3dd36ec02.mp4) là bản ghép ngang 1080 × 960. Đã đọc trực tiếp trong `output` và đối chiếu bản dọc từ nửa phải, không dùng nửa trái làm mốc V3.
- [Mint trước](http://127.0.0.1:7860/media/ab4be8b0d1664bf5830b90126fbecfb6.mp4) · [Mint Nâng cao](http://127.0.0.1:7860/media/8b1e98606fed40eab05cec3af2648590.mp4) · [Phụ đề](http://127.0.0.1:7860/media/8b1e98606fed40eab05cec3af2648590.srt) · [Tai nghe với SRT và giọng Piper](http://127.0.0.1:7860/media/4057d018c8bf4a07b0079fbf95c63733.mp4).
- [Khung video ban đầu](output/motion_v3/source.jpg) · [Đối chiếu 12 mốc mỗi bản, hai hàng trên là bản cũ](output/motion_v3/frames.jpg) · [Chỉ số đo từ MP4](output/motion_v3/measurements.json). Tệp trong `output` chỉ có trên máy thử và được Git bỏ qua. Các URL 127.0.0.1 cần ứng dụng đang chạy.

## A. Bằng chứng trước khi sửa

Đã đọc MP4 gốc bằng FFprobe và lấy mẫu FFmpeg. [Video tham chiếu trên YouTube](https://youtu.be/LqQzh6wakmE) dài khoảng 2 giờ 4 phút 39 giây. Trình phát công khai cho xem được. Đã lấy 20 khung theo thời gian phát trong mỗi cửa sổ dưới đây. Khoảng lấy mẫu có dao động do tải trang. Phân tích giới hạn ở những đoạn này, không có MP4 đầy đủ, không đo âm thanh của video tham chiếu, không trích danh tính hoặc dùng hình người trong đó để huấn luyện. Đây là đối thoại nhân vật có phong cách minh họa. Cảnh ôm bó hoa cung cấp ví dụ về giữ vật, không phải mẫu chuẩn cho động tác nhấc điện thoại từ mặt bàn.

| Cửa sổ và khung trích trên máy | Quan sát | Quyết định triển khai |
| --- | --- | --- |
| [00:43,072–00:46,036](output/motion_v3/snap.jpg) | Chuyển từ toàn cảnh quầy sang hai người. Một người khoanh tay khá ổn định, người nói thay đổi miệng, mắt, góc cằm và độ nghiêng đầu. | Tách nhấn giọng khỏi nâng tay. Không buộc nhân vật cử động tay ở mọi câu. |
| [01:24,000–01:30,037](output/motion_v3/shotA.jpg) | Từ góc gần hai nhân vật sang góc nghiêng. Có lúc nhìn xuống, nghiêng đầu, mở miệng rồi trở về trạng thái lắng nghe. | Dùng tín hiệu ngữ điệu cho đầu, vai, và chọn cảnh trở lại người nói thay vì lặp động tác tay lúc chốt câu. |
| [03:57,208–04:03,067](output/motion_v3/shotB.jpg) | Từ cận mặt với người cầm hoa đi tới ở nền xa sang cảnh ngang hai người. Bó hoa giữ gần thân, tay ít đổi tư thế khi nói. | Giữ vật theo điểm đỡ khi trình bày. Cảnh nhấc và xoay chỉ xuất hiện khi lời và hình học cho phép. |

### Đối chiếu 12 tiêu chí

| Tiêu chí | Vấn đề của bản Mint cũ so với mẫu đã xem | V3 và giới hạn |
| --- | --- | --- |
| Đầu và cổ | Hướng mặt có thêm góc quay sau khi cổ đã được suy ra. Mẫu đổi hướng có chủ đích. | Tính hướng trước khi suy cổ và ngực. Giới hạn góc và độ thay đổi. |
| Vai và thân | Đảo trục cân bằng theo nhịp tạo sẵn. Mẫu có những lúc giữ dáng. | Tư thế sau bắt đầu từ tư thế trước, kết hợp nhấn giọng và quán tính. |
| Cánh tay | Phần tay đỡ và thân có thể di chuyển lệch trục. Mẫu thường giữ điểm tựa. | IK hai đoạn trên mặt phẳng ảnh đã hiệu chuẩn. Chưa quan sát được khớp khuất. |
| Cổ tay và ngón | Tay hở ở cạnh trái điện thoại, cùng cách khép ngón cho nhiều vật. | Chọn dải kẹp, điều chỉnh từng ngón từ dữ liệu đã học và đồng bộ cổ tay. |
| Tư thế | Linh đứng trong ảnh gốc. Mẫu có cảnh đổi vị trí và đi lại. | Chỉ chuyển trọng tâm thân trên. Không dựng đứng dậy hoặc bước đi. |
| Hướng nhìn | Cử chỉ theo cảnh có thể ghi đè hướng mắt. | Lịch nhìn theo vật, mắt dẫn hướng đầu khoảng 135 ms trước khi lọc, rồi trở về camera. |
| Biểu cảm | Nhịp thay đổi có xu hướng lặp. Mẫu có khoảng chờ và đáp lời. | Kết hợp cao độ, câu hỏi, chân mày, má, khóe môi và chớp mắt theo khoảng nghỉ. |
| Khẩu hình | Hình tham chiếu có cả pha đóng và hé miệng. Không đo được độ khớp tiếng của mẫu. | Giữ đường âm vị cũ, hiệu chỉnh thời điểm lấy mẫu và đóng môi khi im lặng. |
| Tương tác | Sản phẩm trong cảnh cũ thiếu điểm bám ở một số vị trí. | Thử độ che và tiếp xúc trước khi quyết định nâng. Bóng chân vật giảm dần khi rời bàn. |
| Camera | Nhiều góc nhưng camera cũ thường lặp chuyển động. | Dolly nhỏ theo phong cách, đảo chiều nhẹ ở cảnh kết. Không thêm rung giả. |
| Nhịp dựng | Mẫu đổi góc theo đối thoại. Cảnh ngắn khó đủ chỗ cho trọn động tác. | Căn theo câu và SRT. Cả hai bản Mint giữ mốc 3,388 / 8,223 / 10,025 s để so sánh cùng thời điểm. |
| Ánh sáng và chiều sâu | Mẫu có tiền cảnh, hậu cảnh và vùng khuất. Lớp tay cũ chưa làm rõ áp lực tại mặt vật. | Đọc độ sâu tay, bóng tiếp xúc ngón trước và chân vật. Nguồn sáng, màu da và mặt bàn giữa hai góc vẫn có thể khác. |

## B. Kiến trúc, nguyên nhân và mã đã sửa

- `ai.py:78`, `direction.py:14,34,91,126` kiểm tra cấu hình, chọn cảnh và điều kiện dùng vật. Giữ nguyên các đường dẫn tạo video, SRT, phát và tải xuống. `templates/index.html`, `static/app.js`, `static/app.css` hiển thị thiết lập, lý do chọn cảnh và khôi phục từ lịch sử. Gửi Cinematic AI qua API bị từ chối rõ ràng.
- `filming.py:176,368`, `movie.py:93,101,222`, `choreography.py:90` lập kế hoạch trên đồng hồ chung trước khi vẽ. Dùng phụ đề, vị trí từ, biên độ, F0 ước lượng bằng tự tương quan, khẩu hình, kiểu sản phẩm và tư thế. Lọc riêng mắt, tay, đầu, thân với lò xo giảm chấn. Dùng đường chuyển bậc năm có vận tốc và gia tốc bằng 0 ở hai đầu cho pha vào và ra. Giới hạn sai phân khi có đột biến. Không bảo đảm liên tục đạo hàm cho toàn bộ hình sau dựng hoặc tại điểm cắt.
- `choreography.py:33,54`, `motion.py`, `scenes.py` giải hai đoạn tay đỡ theo một nhánh khuỷu cố định, kiểm tra lại bằng động học thuận. Đồng bộ điểm tựa và mặt hàng khi chuyển trọng tâm. Không có xương toàn thân 3D. `interaction.py` vẫn bám điểm chạm đệm tai bằng phép chiếu, `presenter.py` vẫn dùng lớp cẳng tay có khớp trên nền bàn.
- `pickup.py:83,200,234,317`, `everyday.py`, `quality.py:133` phân tích mặt nạ, lập lịch đóng ngón, biến đổi cổ tay và đo tiếp xúc, kiểm tra màu từ MP4 theo **đúng** hình học V3. Mint dùng chuyển động mắt bắt đầu ở 1,694 s, hướng đầu từ 1,829 s, nhấn từ “đây” ở 2,214 s. Khi hỏi ở cuối, giữ tay yên.
- `checkpoints.py:59` lưu cấu hình, kế hoạch và khẩu hình tính sẵn, đọc lại bản kê Windows với tối đa ba lần thử bổ sung cách nhau 25/50/100 ms khi gặp lỗi quyền truy cập tạm thời. `segments.py` và `resources.py` giữ cơ chế kiểm tra RAM, VRAM và từng đoạn 60 khung, giới hạn một worker. Mã hóa H.264 sau xác minh từng đoạn.
- `measure_motion.py:112,197` đo từ MP4 sau giải mã. `blind_review.py:127`, `templates/blind.html`, `static/blind.css`, `static/blind.js` mở phiếu A/B cục bộ và ẩn ID gốc. Các kiểm thử được bổ sung hoặc cập nhật ở `test_direction.py`, `test_grasp_v3.py`, `test_measure_motion.py`, `test_blind_review.py`, `test_motion_ui.cjs`, `test_restart.py`, `test_upload.cjs`. Tài liệu ở `README.md` và tệp này.

### Phần đã học và phần nội suy

`products.py` dùng CLIP cục bộ cùng nhóm và tên. `presentation.py` ưu tiên alpha, dùng tách nền nếu cần. `scenes.py` dùng độ sâu từ ảnh cho hình chiếu 2.5D. `expressions.py` chuẩn bị trước tài nguyên biểu cảm. Không chạy lại LivePortrait trên mọi khung. Nền, tóc, trang phục và gương mặt dựa trên ảnh nhân vật có sẵn. Cảnh Minh, chế độ liền cảnh và các tư thế mặc thử cũ được giữ.

`speech.py` giữ Piper và bản thu hiện có. `timed.py` căn thời gian bản thu với giọng mẫu bằng đường thời gian biến đổi động theo từng đoạn SRT. `cinema.py` dùng đặc trưng phổ, lớp âm vị và hai mạng có sẵn. `prosody.py` trích F0 và vẫn cung cấp thành phần nhỏ từ tư thế có sẵn. V3 không cài mô hình forced alignment tiếng Việt mới. Giữ tiếp xúc môi với âm hai môi, giảm trộn qua điểm đóng, căn mức dự đoán trước tiếng từ 25 xuống khoảng 15 ms, khử cử động trong khoảng yên. Đây là điều chỉnh điều khiển hình, không sửa PCM.

`reach_model.py` dùng MLP đã học trong `train_reach.py` về tiến độ tay, cổ tay và độ mở ngón. Đường tiến gần dùng nội suy Bernstein từ 61 mẫu. `coupling.py` và trọng số từ `train_coupling.py` suy ra cổ, ngực từ đầu và tay, kèm độ trễ tóc và phụ kiện. Đó là tái sử dụng dữ liệu chuyển động, chưa có bộ nhận dạng tư thế người mới trong từng khung. V3 không huấn luyện lại vì chưa có bộ nhãn độc lập cho các tiếp xúc và biểu cảm này. Các pha nâng, đặt và góc nghiêng là thuật toán ràng buộc, không học toàn bộ đoạn video từ ảnh.

## C. Quy tắc cầm và chuyển cảnh

1. Với 1–5 ảnh, ảnh đầu làm nguồn chính. Đánh giá đường viền các góc bổ sung cho loại có tư thế cầm. Nếu ảnh đầu thiếu vùng kẹp và một ảnh sau đạt, có thể dùng ảnh sau cho cảnh cận. Người dùng cần chọn các ảnh cùng một món. Chưa tái dựng nhiều mặt và chưa xác nhận tự động mọi ảnh là cùng mẫu.
2. Kiểm tra vùng liền mạch, cạnh đối diện, tỷ lệ, độ rộng và khoảng hở dưới quai. Điểm hình học từ 0 đến 1 dùng để ra quyết định, không phải xác suất. Loại bỏ khi dưới 0,78 hoặc vi phạm điều kiện hình dạng. Cảnh nhấc cần ít nhất 7,6 s lời thoại. Tự chọn dựa vào từ và phong cách. Cầm trên tay giảm góc xoay, minh họa cách dùng ưu tiên thao tác. Không ép cầm vật thiếu dữ kiện.
3. Thử 9 pha bằng OpenGL trước khi lưu cảnh. Nếu thiếu điểm tựa, chuyển sang cảnh bàn và ảnh gốc kèm thông báo. Tiếp tục kiểm tra khi vẽ, dừng nếu mất tiếp xúc bất thường. Các pha lần lượt là tiếp cận, chạm, khép ngón, nâng, giữ, xoay, đặt về, thả và nghỉ. Trong khi nâng, điểm kẹp giữ nguyên trong hệ tọa độ của vật, ngón giữ đóng. Chỉ dùng một mặt thực của sản phẩm.
4. Kiểm tra màu theo phép chiếu ngược sau mã hóa, loại vùng viền và lấy trung vị nhằm giảm ảnh hưởng của ngón che. Kiểm tra này có thể bỏ sót chữ nhỏ. Cần người xem xác nhận logo, mặt sau, cạnh vật và cổ tay. Tay ở góc cận dùng tư liệu bàn tay có sẵn của Minh, có thể lệch màu da với Linh. Chưa có dữ liệu hình học đủ để đo xuyên vật theo mm, đeo đồng hồ từ đầu, xỏ tay áo hoặc cầm mọi vật theo cơ học 3D.

## D. Đánh giá backend sinh video cho Cinematic AI

**Chọn nâng cấp bộ dựng hiện tại và giữ Cinematic AI ở trạng thái chưa khả dụng.** Khi kiểm tra, RTX 3050 Laptop còn 3.962/4.096 MiB VRAM, Windows còn 3.628/16.004 MiB RAM. Python 3.13.3 dùng ONNX Runtime 1.29.0 có CPU và Azure, thiếu CUDAExecutionProvider, PyTorch, Diffusers và Accelerate. Không tìm thấy trọng số các ứng viên trong thư mục models của dự án. Chưa cài hoặc chạy bốn dòng mô hình dưới đây. Số liệu tham khảo do nhà phát triển công bố, chưa đo thời gian hay chất lượng trên máy này.

| Phiên bản và điều kiện sử dụng | Chuyển động, nhận diện và giới hạn khi review | Tài nguyên tham khảo |
| --- | --- | --- |
| [Wan 2.2 TI2V-5B, Apache 2.0](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Sinh từ ảnh và lời mô tả, 720p 24 fps. Phù hợp thử các cú máy ngắn. Cách gọi cơ bản thiếu ràng buộc ngón tay và logo qua từng khung. | [Nhóm Wan](https://github.com/Wan-Video/Wan2.2) nêu cấu hình 5B với 24 GB VRAM khi chuyển bớt mô hình sang CPU và thời gian dưới 9 phút cho 5 giây 720p trên GPU phổ thông. Ví dụ I2V-A14B riêng dùng ít nhất 80 GB. |
| [CogVideoX1.5-5B-I2V](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V) | Ảnh đầu và văn bản hướng dẫn video 5 hoặc 10 giây. Cần kiểm tra trôi mặt, nhãn và độ liên tục khi nối đoạn. [Giấy phép trọng số](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/blob/main/LICENSE) yêu cầu đăng ký và nhận giấy phép cơ bản khi dùng thương mại, kèm hạn mức lượt truy cập. | BF16 tối thiểu 9 GB với tối ưu. Mẫu 5 giây, 50 bước tốn khoảng 1.000 giây trên A100 hoặc 550 giây trên H100. [Bản 5B-I2V đời trước](https://huggingface.co/zai-org/CogVideoX-5b-I2V) công bố từ 4,4 GB ngay cả với INT8. |
| [Stable Video Diffusion XT 1.1](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1) | 25 khung 1024 × 576, tinh chỉnh ở 6 fps. Tác giả lưu ý lỗi người, mặt và chữ, thiếu điều khiển bằng lời. Rủi ro cao với tên sản phẩm. Tải có điều kiện. Community License yêu cầu đăng ký thương mại và quy định ngưỡng doanh thu 1 triệu USD/năm. | [Diffusers](https://huggingface.co/docs/diffusers/main/en/api/pipelines/stable_diffusion/svd) ước tính dưới 8 GB cho ví dụ SVD tối ưu, chưa xác nhận 4 GiB cho XT 1.1. Giải mã từng khung có thể gây nhấp nháy. |
| [Wan 2.2 Animate-14B, Apache 2.0](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B) | [Điều khiển bằng xương, biểu cảm và khung trước](https://humanaigc.github.io/wan-animate/). Phù hợp nhất để thử phối hợp thân và mặt. [Bài báo](https://arxiv.org/html/2509.14055v1) đo tái dựng người, chưa xác minh giữ mẫu sản phẩm hoặc va chạm ngón tay. | Bốn phần trọng số khuếch tán tổng cộng khoảng [34,55 GB trên đĩa](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/main). Mức VRAM đỉnh và thời gian chạy cho cảnh Linh chưa xác định. |

[PyTorch hỗ trợ Windows và CUDA](https://pytorch.org/get-started/locally/). Chưa xác minh cả chuỗi thư viện trên Windows cho từng mô hình. [Wan gốc](https://github.com/Wan-Video/Wan2.2/blob/main/requirements.txt) dùng [FlashAttention](https://github.com/Dao-AILab/flash-attention), có hạn chế biên dịch trên Windows. [Chuyển trọng số sang CPU](https://huggingface.co/docs/diffusers/main/en/optimization/memory) tăng nhu cầu RAM và thời gian truyền dữ liệu.

Khi đủ phần cứng, ưu tiên thử Animate trong tiến trình riêng với tư thế từ nguồn được phép, khuôn mặt Linh và bản thu hiện có. Các luồng trên không trực tiếp căn âm vị tiếng Việt theo WAV. Cần đo lại môi, đường đi ngón tay, độ ổn định logo, RAM, VRAM và thời gian dựng trên cùng cảnh. Chỉ bật tùy chọn sau khi kiểm tra đầu ra và so sánh mù với bản ổn định.

## E. Đo chất lượng và kết quả kiểm thử

Hai lượt Mint dùng cùng sản phẩm, kịch bản, âm thanh và thời lượng. Chạy bản Nâng cao từ Edge qua multipart, nhóm Điện tử, tự chọn tương tác, mức và phong cách tự nhiên, tắt nhạc. Bản thử đầu đạt gia tốc p95 0,4242 nhưng tốc độ trung bình của mốc mặt còn 0,4167 px/khung. Đã bổ sung phản ứng theo độ dốc cao độ, nhịp câu hỏi và dịch chuyển thân, sau đó dựng lại. Bảng dưới ghi lượt cuối trên ứng dụng đã cài.

| Số đo | Mint cũ | Mint V3 |
| --- | ---: | ---: |
| Khung hình và thời lượng hình | 368 / 12,2667 s | 368 / 12,2667 s |
| Chênh thời lượng âm thanh và hình ảnh | 6 ms | 6 ms |
| SRT, số đoạn và từ | 11 / 51 | 11 / 51 |
| Tốc độ trung bình của mốc mặt | 0,7298 | 0,5273 px/khung |
| Tốc độ lớn nhất của mốc mặt | 2,3944 tại 10,533 s | 2,5608 tại 2,100 s |
| Gia tốc p95 của mốc mặt | 0,5987 | 0,4957 px/khung² |
| NCC trung vị | 0,9553 | 0,9671 |
| Khoảng p95 trừ p5 của bề ngang hai mày, lớn nhất | 3,2497 | 3,0917 px |
| Độ dẫn của môi ước lượng từ tương quan | 33 ms | 0 ms |
| Tương quan cao nhất giữa vùng môi tối và năng lượng tiếng | 0,461 | 0,453 |
| Chuỗi khung gần tĩnh dài nhất | 4 | 3 |
| Vùng vật nhìn thấy tối thiểu theo mặt nạ GPU | 92,58% | 91,77% |
| Sai số màu trung vị ở 141 mẫu MP4 trong cảnh nhấc | 2,67 / 255 | 2,67 / 255 |
| Khung nhấc trong cảnh 145 khung | 72 | 71 |

- Đo ở 540 × 960, theo dõi 5 vùng mày, thái dương và mũi bằng tương quan chéo chuẩn hóa, cùng khuôn mẫu ảnh cố định của bản cũ. Hai cảnh có mặt, bỏ bốn khung mỗi đầu và không tính sai phân bắc qua điểm cắt. 153 khung, 100% mốc qua ngưỡng NCC 0,72 ở cả hai bản. Lấy chuẩn dịch chuyển trung vị các mốc theo trục và phân vị 95 của sai phân bậc hai. Chỉ số bao gồm chuyển động camera. Gia tốc p95 giảm khoảng 17,2%, tốc độ trung bình giảm 27,7%. Tốc độ đỉnh tăng ở pha xoay đầu theo từ “đây”. Không dùng độ mượt để khẳng định chân thực.
- Đo 133 mẫu vùng miệng tối với log năng lượng tiếng, độ phân giải mỗi bước là 1/30 giây. Tương quan đỉnh giảm nhẹ và ở mức vừa. Mốc 0 ms chỉ nói về cực đại của phép đo, chưa xác nhận từng âm vị. V3 báo 0 ms cử động hàm trong khoảng yên theo bộ kiểm tra. Giải mã hai bản về mono 48 kHz cho kết quả PCM trùng từng mẫu, SRT trùng chữ và mốc với chênh tối đa 0 ms.
- Phép thử riêng ở 720 × 1280 quét 145 pha cho mỗi bản với ảnh Mint. Dải đo sát bên ngoài cạnh trái rộng 7 điểm, cao 86 điểm, từ 39–55% chiều cao vật. Trong pha nâng, tỷ lệ điểm không có lớp tay trung bình giảm từ 76,95% xuống 0% trong dải này. Điểm ảnh màu da không đi vào vùng chữ Mint theo phép thử màu trên ảnh xanh. Dải đo hữu hạn và tỷ lệ vật nhìn thấy giảm nhẹ vì tay che nhiều hơn. Không suy rộng con số này cho toàn bộ bàn tay hoặc sản phẩm khác.
- Đã xem lại bảng khung hình. Không thấy mất sản phẩm hoặc ngón xuyên rõ rệt ở mẫu được chấp nhận. Không có số đo va chạm hình học đầy đủ. Trong cảnh chỉnh tai nghe, đệm và ngón vẫn theo tư thế hiệu chuẩn, không mô phỏng trọn thao tác từ tay lên đầu.

### Tài nguyên, thời gian và lỗi đã gặp

Intel Core i5-12500H, 12 nhân vật lý, 16 luồng. RAM 16.004 MiB. Bộ dựng báo Intel Iris Xe Graphics qua OpenGL. GPU rời RTX 3050 Laptop 4.096 MiB. ORT dùng CPU. Không đổi độ phân giải khi thiếu bộ nhớ, không tự cài CUDA hay thư viện mô hình lớn, không bật mixed precision trên CPU.

- Mint V3, 7 đoạn, 8 mốc. Worker 31,9 s, khoảng 34,05 s từ bấm tạo tới trình phát sẵn sàng. RSS lớn nhất tại mốc đoạn 678 MiB, không gồm toàn bộ bộ nhớ trình điều khiển hoặc tiến trình con. H.264 1080 × 1920, 30 fps, yuv420p, 10,74 Mbps, AAC 48 kHz, đỉnh âm thanh −4,9 dB. Ảnh Mint chỉ 456 × 900 nên có thể mềm khi phóng gần.
- Tai nghe Nâng cao, 544 khung, 6 cảnh, âm thanh từ Piper căn theo SRT, 10,4 Mbps, chênh luồng dưới 1 ms, 62,7 s trong lúc kiểm thử khác cũng đang chạy. Ứng dụng cảnh báo khoảng nghỉ dài và độ tin cậy của tư thế đeo. Kiểm tra thêm chế độ Không tương tác với bản nháp Mint, chỉ có cảnh bàn và ảnh gốc.
- Cả 2/2 lần xuất chính trên máy đều thành công. Tỷ lệ này chỉ mô tả 2 ca trên, không bao gồm thử ngắt có chủ ý. Không có người đánh giá thật tại thời điểm lập báo cáo, 0 phiếu. Chưa thể xác nhận cải thiện cảm nhận người xem. Tiêu chuẩn vẫn là cấu hình mặc định.

### Kiểm thử hồi quy

| Hạng mục | Kết quả |
| --- | --- |
| Python unittest discover | 96/96 đạt |
| Node test_upload.cjs | 20/20 đạt |
| Biên dịch, Ruff F/E9, node --check, git diff --check | Đạt |
| OpenGL | 5 dạng hình cắt × 41 pha ở mức biểu cảm, 3 mức biên độ qua kiểm thử quỹ đạo, thử mặt nạ xấu và trường hợp từ chối tiếp xúc |
| Edge thật | Tải ảnh Mint, SRT, WAV, tạo, phát, tải MP4 và SRT so byte, tải lại khôi phục Nâng cao. Thử nút hủy và tiếp tục trên server riêng cũng đạt |
| Edge với phản hồi API mô phỏng | Giao diện 1.280 / 840 / 500 / 375 px, lựa chọn bị khóa, lịch sử cũ và multipart đạt |
| Khôi phục sau ngắt | Nâng cao dùng lại 120/238 khung, ngắt khi mã hóa dùng lại 241/241, phá đoạn thứ hai giữ 60/239. Tiêu chuẩn giữ 120/239. Không tắt nguồn máy |
| Windows Job Object | Hạn mức con 25 MiB, còn 11 MiB thì cảnh báo, hệ điều hành từ chối cấp phát thử 24 MiB, bộ nhớ riêng 13 → 16 → 13 MiB |
| GPU | Ẩn CUDA ở tiến trình thử, mã 100 và nhận dạng ảnh CPU trả vector 512 chiều. Từ chối yêu cầu VRAM vượt mức còn trống 3.962 MiB. Chưa thử CUDA inference hoặc ép cạn VRAM |

Lần đầu theo dõi mốc từ tiến trình thử gặp PermissionError khi Windows thay job.json. Mở lại đúng lượt đó dựng xong 241 khung, dùng lại các mốc trước đoạn đầu. Sau khi bổ sung thử đọc lại có giới hạn, đã chạy lại bốn tình huống khôi phục nêu trên. Một kiểm thử dừng tay ban đầu so số thực với 0 tuyệt đối, đã sửa sang sai số 10⁻⁸ vì lò xo còn dư khoảng 10⁻⁶⁴.

## Cách chạy trên Windows

Nếu máy này đang mở Linh Studio, dùng [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo). Khi cần khởi động lại, chạy trong PowerShell.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
python -X utf8 ai.py
```

Máy mới cần Python 3.13 x64, OpenGL 3.3, FFmpeg với libx264, libx264rgb và libass, FFprobe, Segoe UI. Chạy `python -m pip install -r requirements.txt` rồi `python prepare_models.py` nếu thiếu mô hình. Xem [cấu hình CPU, GPU và khôi phục](PHASE2.md). Mặc định không cần khóa API. Khi gặp gián đoạn, dùng cùng phiên bản mã và trọng số, mở mục **Video đang dựng dở** rồi **Tiếp tục dựng**. Chương trình giữ các đoạn 60 khung đã xác minh, không tiếp tục từ giữa một khung chưa ghi xong.

1. Chọn **Chuyển động → Nâng cao**. Bốn phong cách là Tự nhiên, Dùng thử sản phẩm, Phòng thu, Đời thường. Chọn mức cử chỉ và tương tác. Chế độ này chỉ bật trong luồng nhiều góc. Chọn **Tiêu chuẩn** để về bộ dựng trước.
2. Dùng 1–5 ảnh cùng mặt hàng, ưu tiên ảnh đầu rõ viền. Thử với `assets/mint.png`, `assets/mint.srt`, nhóm Điện tử, tên Điện thoại Mint. Trên máy thử có thể dùng lại `output/motion_v3/mint.wav`. Bỏ bản thu để dùng Piper.
3. Xem quyết định cầm vật và cảnh báo dưới video rồi kiểm tra tay, mặt, vùng logo và phụ đề. Hai bản dùng chung giọng và nhịp dựng để so sánh. Xem lại SRT nếu bản thu không khớp.

### Đo và mời đánh giá

Mỗi người dùng một liên kết riêng, cùng máy hoặc xem trực tiếp trên máy chạy ứng dụng. Lệnh dưới tạo một phiếu mới, còn lệnh cuối đọc kết quả. Giao diện xáo thứ tự A/B, ghi lựa chọn cho chuyển động, biểu cảm, tương tác, khẩu hình và cảm giác review. Lưu phiếu ẩn danh ở `output/.blind`, không gửi đi. Mỗi mã ghi được một phiếu, chưa có cơ chế nhận diện người duy nhất giữa nhiều mã.

```powershell
$base = 'ab4be8b0d1664bf5830b90126fbecfb6'
$trial = '8b1e98606fed40eab05cec3af2648590'
python measure_motion.py "output/$base.mp4" "output/$trial.mp4"
python blind_review.py $base $trial
python blind_review.py $base $trial --summary
python -X utf8 -m unittest discover
node --test --test-isolation=none test_upload.cjs
python test_restart.py --enhanced
python test_restart.py --enhanced --corrupt
python test_restart.py --enhanced --encode
python test_restart.py
```

Edge và playwright-core cần cho `node test_motion_ui.cjs`, `node test_browser.cjs` và `python test_recovery_ui.py`. Không dùng phiếu thật để chạy thử. Ưu tiên tiếp theo là thu nhiều lượt đánh giá độc lập, dữ liệu đa góc có nhãn tay–vật và kiểm thử mô hình điều khiển tư thế trong máy riêng đủ VRAM. Giữ bộ dựng ổn định nếu người xem chưa đánh giá tốt hơn.
