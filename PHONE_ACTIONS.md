# Linh Studio · Thử nghiệm thao tác điện thoại

[Xem cả ba cặp video](output/pilot/phone-actions-01/index.html) trên máy đã dựng. A bên trái là phiên bản `c972a16`. B bên phải dùng trọng số mới cùng các ràng buộc tiếp xúc và lịch cắt cảnh mới. Các tệp video và kết quả đo chi tiết nằm dưới `output/pilot/phone-actions-01`, ngoài Git.

## Cách chạy trên Windows

Sau khi [cài Linh Studio và các model ngoại tuyến](README.md), chạy từ PowerShell.

```powershell
Set-Location D:\ATN\AI
python ai.py
```

Chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng** hoặc để tương tác tự động. Nhập tên có chữ “điện thoại”. Tải ảnh một máy đặt dọc, thẳng, thấy rõ hai cạnh và đáy. Chọn lời thoại hoặc SRT dài ít nhất 7,6 giây. Đặt một câu thao tác ở khoảng giữa clip, nên chừa khoảng 3 giây ở cả hai đầu. Mỗi video dùng tối đa một lệnh, ưu tiên câu đầu tiên nhận ra. Chế độ **Cầm trên tay** giữ cách cầm thông thường.

| Lời thoại thử | Ảnh cần có | Video |
|---|---|---|
| Mình đổi tay để bạn nhìn rõ phần viền. | Một mặt rõ cạnh | [Đổi từ tay phải sang trái](output/pilot/phone-actions-01/transfer/trial.mp4) |
| Giờ mình vuốt lên trên màn hình. | Mặt trước | [Vuốt màn hình](output/pilot/phone-actions-01/swipe/trial.mp4) |
| Mình đưa máy lên tai như lúc nghe điện thoại nhé. | Mặt lưng | [Đưa máy lên tai phải](output/pilot/phone-actions-01/ear/trial.mp4) |

Không cần API đám mây. `phone_cues.py` lấy mốc động từ theo từ hoặc ước lượng từ phụ đề. Bộ nhận dạng CLIP cục bộ xét từng ảnh cho thao tác cần biết mặt trước hoặc sau. Câu phủ định, hướng chưa hỗ trợ, mốc sát mép, ảnh không chắc chắn, thiếu dữ liệu hoặc kiểm tra tiếp xúc thất bại có thể khiến hệ thống giữ tư thế cầm cũ hoặc chuyển sang cảnh bàn. Kiểm tra quyết định và cảnh báo trong kết quả. Đừng đổi trọng số giữa lúc đang dựng vì checkpoint có kiểm tra phiên bản mã và các tệp NPZ.

## Phần nào do mô hình học

Bản cũ đặt cùng một tay quanh điện thoại từ đầu tới cuối và chỉ nâng, nghiêng máy. Đã huấn luyện lớp đầu ra trên dữ liệu đưa tay đến vật, tổng cộng 80 trọng số cho tiến độ và 160 cho độ mở ngón. `phone_reach.py` sử dụng đúng đường nội suy đã đo khi huấn luyện. Bộ dựng dùng giá trị độ mở tương đối cho cử động phần ngón ở cảnh đổi tay và vuốt. Khi nghe điện thoại, chỉ dùng hai kênh tiến độ đưa tay và cổ tay. [Chi tiết dữ liệu, giới hạn, lệnh và trọng số](PHONE_REACH_TRAINING.md).

Ba thao tác là ràng buộc hình học 2.5D trong `phone_actions.py`, `phone_grip.py` và `pickup.py`. Khi đổi tay, bàn tay nhận áp vào máy trước lúc tay cũ rời ra. Giai đoạn cùng đỡ kéo dài khoảng 0,38 giây. Khi vuốt, đầu ngón trỏ đi theo tọa độ màn hình, sau đó nhấc ra. Nội dung ảnh không cuộn. Khi nghe, điểm đặt máy bám theo hình chiếu vùng tai của nhân vật. Tư thế tay trái sau khi chuyển dùng bề mặt tay đối xứng, ảnh điện thoại và chữ giữ hướng gốc. `direction.py`, `filming.py`, `movie.py`, `choreography.py`, `presenter.py` và `static/app.js` phối hợp chọn cảnh, hướng nhìn, tay còn trống và nhãn trong thư viện.

Tệp `assets/phone_actions.npz` chứa bề mặt tạo trên máy bằng FLUX.2 klein 4B Q4_0. `pilot/bake_actions.py` cần ba ảnh nền xanh đã hiệu chỉnh, kích thước 640 × 896, số hạt 716, 8839 và 6312. Bản chạy dùng trực tiếp tệp NPZ. Ảnh nguồn và checkpoint FLUX không nằm trong Git. Không huấn luyện lại mô hình sinh hình hoặc sử dụng phim người dùng làm dữ liệu huấn luyện.

## Kết quả dựng thử

Dùng cùng ảnh đầu vào, PCM giọng Piper tiếng Việt, quỹ đạo khẩu hình, thời lượng và phụ đề. Các điểm cắt có thay đổi để thao tác đủ thời gian. Bản so sánh đo cả thay đổi mô hình lẫn thay đổi bộ dựng. Ảnh mẫu là hai thiết kế thử nghiệm, chưa kiểm chứng mọi thiết bị tải lên.

| Thao tác | Số khung | Dựng A / B (giây) | Khung cận có tiếp xúc B | Diện tích máy còn thấy ít nhất trong cảnh cận | Chênh thời lượng hình và tiếng B |
|---|---:|---:|---:|---:|---:|
| Đổi tay | 290 | 18,11 / 27,34 | 136/136 | 94,99% | 7,016 ms |
| Vuốt | 296 | 31,09 / 25,42 | 147/147 | 76,00% | 21,016 ms |
| Đưa lên tai | 288 | 17,57 / 19,12 | 68/68 | 98,14% | 26,000 ms |

Thời gian đo từ lúc đọc đầu vào đã có giọng đến sau kiểm tra dựng, trước khi đóng gói bản so sánh. Bộ dựng OpenGL báo Intel Iris Xe. Máy cũng có RTX 3050 Laptop 4 GB và khoảng 16 GB RAM. Mô hình nhỏ huấn luyện trên CPU. Không suy luận mức tăng tốc từ một lượt chạy.

Mỗi thư mục con chứa `fixture.png`, `review.srt`, `before.mp4`, `trial.mp4`, `compare.mp4`, `frames.jpg` và `checks.json`. Đã giải mã cả hình và tiếng của 9 MP4 bằng FFmpeg. Bản dọc dùng H.264 yuv420p, 1080 × 1920, 30 fps và AAC 48 kHz. Bản song song có kích thước 1440 × 1280. So khớp âm thanh đã giải mã và SRT giữa hai bản. Chênh lệch thời lượng hai luồng không đo độ khớp môi. Chỉ số tiếp xúc lấy từ bộ đệm độ sâu của cảnh cận. Ở cảnh nghe điện thoại, cảnh cận xảy ra trước khi nâng máy, nên 68 khung này không đo tiếp xúc với tai.

## Kiểm tra lặp lại và phục hồi sau thiếu RAM

Sau khi điều chỉnh mốc cắt ở clip sát 7,6 giây, đã dựng lại cả ba trường hợp trên mã cuối. Khi chạy đồng thời với bộ kiểm thử, lượt dựng lại cảnh vuốt đã dừng tại chốt bảo vệ RAM 512 MB. Sau khi bộ kiểm thử kết thúc, Linh Studio xác minh bốn đoạn đã lưu bằng mã kiểm tra và dùng lại 240 khung, chỉ dựng 56 khung còn thiếu. Không tắt giới hạn bộ nhớ.

Đã giải mã, so sánh SRT, âm thanh và dữ liệu môi giữa hai lượt của từng video. Cả ba khớp. Ở bản vuốt, sai số tuyệt đối trung bình RGB của 296 khung sau khi thu về 144 × 256 là 0,063 trên thang 255, riêng khung thứ 241 là 0,046. Số đo này kiểm tra có nhảy hình lớn khi tiếp tục hay không. MP4 nén không trùng từng byte. Tệp `checks.json` ghi bản đem so sánh, `repeat.json` ghi lượt xác minh cuối.

## Giới hạn và kiểm thử

Cẳng tay và cổ tay còn có thể trông dài hoặc cứng, màu da giữa cảnh cận và cảnh nhân vật có thể khác. Bộ kiểm tra lấy mẫu vùng ngón, độ che khuất và màu sản phẩm. Nó không phát hiện được mọi lỗi xuyên vật hoặc xác nhận giải phẫu. Mặt lưng hay màn hình được nhận dạng theo độ tin cậy của CLIP. Chưa có dữ liệu đánh giá từ người xem. Muốn huấn luyện trực tiếp các động tác cần video được phép dùng với nhãn thời gian đổi tay, vuốt và chạm tai, vị trí các ngón, cạnh máy cùng người đánh giá mới.

Đã chạy 223 kiểm thử Python và 20 kiểm thử JavaScript, tất cả đều đạt. Kiểm tra cú pháp JavaScript đạt.

```powershell
python -B -m unittest -v test_phone_actions test_phone_cues test_phone_reach test_phone_grip
python -B -m unittest discover -v
node --check static/app.js
node --test --test-isolation=none test_upload.cjs
```
