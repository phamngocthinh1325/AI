# Linh Studio

Ứng dụng Windows dựng video review từ ảnh sản phẩm với hai nhân vật ảo, Linh và Minh. Video dọc mặc định 1080 × 1920, 30 hình/giây khi dựng trên máy, giọng nữ tiếng Việt, có tùy chọn nhạc nền và phụ đề.

## Chat AI và dựng từ kịch bản

Trên máy đã cài, đóng phiên cũ sau khi hoàn tất công việc. Mở PowerShell ở thư mục Linh Studio.

```powershell
Set-Location 'D:\ATN\AI'
& '.\Linh Studio - Motion 3.cmd'
```

Chọn **Chat AI** ở trang chính hoặc mở [trang Chat trên máy](http://127.0.0.1:7860/chat). Chế độ Motion 3 dùng các bộ điều khiển tay và lời thoại đã huấn luyện. Máy mới cần làm theo mục **Cài trên máy Windows khác** bên dưới.

1. Chọn **Dự án mới**, đính kèm từ 1 đến 5 ảnh JPG, PNG, WebP cùng sản phẩm, tối đa 10 MB mỗi ảnh. Ảnh tham chiếu ở mục riêng chỉ để người dùng đối chiếu. Nhập tên nếu khó nhận dạng. Chọn nháp 720p hoặc bản 1080p.
2. Thử nhắn “Tạo video cho Linh mặc áo thun, chạm vào cổ áo rồi xoay nhẹ. Không nhạc.” Với ảnh mặt trước điện thoại, thử “Cho Linh cầm điện thoại và chỉ vào màn hình.” Dùng lời thoại dài hơn 8 giây để có đủ thời gian cho cận cảnh cầm. Cần ảnh đủ viền và đúng mặt sản phẩm.
3. Có thể gửi TXT UTF-8 tối đa 600 ký tự hoặc nhập lời đọc sau `Kịch bản:`. Với Linh, dùng SRT tối đa 120 giây và bản thu tùy chọn tối đa 64 MB. Muốn đổi lời khi dùng bản thu, gửi lại SRT và âm thanh khớp hoặc thay bằng TXT. Khi đủ dữ liệu, lệnh dựng vào hàng đợi ngay. Thiếu ảnh thì gửi ảnh tiếp trong cùng dự án.
4. Hỏi “Tiến độ thế nào?” hoặc “Xem lịch sử”. Thử “Giữ nguyên mọi thứ nhưng đổi sang giọng nhẹ nhàng.” hoặc nhấn **Sửa lời** ở một cảnh. Lệnh sửa tác động lên phiên bản mới nhất. Hệ thống dựng phiên bản mới và căn lại mốc theo lời mới. Phiên bản trước vẫn có trong danh sách.
5. Xem cảnh và cảnh báo, tải MP4, SRT, ảnh bìa hoặc JSON. Nếu bị gián đoạn, mở lại đúng phiên bản và cấu hình rồi chọn tiếp tục trong dự án. Không thay trọng số giữa lượt dựng. Dữ liệu hội thoại và tệp đính kèm nằm tại `output/.chat`, mốc lưu tại `output/.resume` và thành phẩm tại `output`. Máy dùng chung cần bảo vệ quyền truy cập các thư mục này.

### Cấu hình ngoại tuyến

Ứng dụng mặc định dùng bộ phân loại Việt–Anh cục bộ, quy tắc chỉ dẫn và lời tiếng Việt qua Piper. Không cần API key. Khi cần thêm trợ lý văn bản, sao chép `.env.example` thành `.env` nếu chưa có, đặt `LINH_LLM_PROVIDER=openai-compatible`, `LINH_LLM_BASE_URL` trỏ tới máy chủ do bạn quản lý ở 127.0.0.1 hoặc [::1] kèm đường dẫn gốc API, `LINH_LLM_MODEL` và nếu cần `LINH_LLM_API_KEY`. Chỉ dùng máy chủ thực sự xử lý tại chỗ. Khởi động lại để đọc cấu hình. Adapter gửi nội dung tin hiện tại, không gửi các tệp. Nó dùng [giao thức Chat Completions](https://platform.openai.com/docs/api-reference/chat/create) để trả lời và gợi ý góc nhìn có giới hạn. Đặt lại `LINH_LLM_PROVIDER=offline` để tắt.

Bộ lọc chuyển động phụ là tùy chọn. Trước khi mở ứng dụng, dùng `$env:LINH_CONTINUITY='residual'` để thử, `$env:LINH_CONTINUITY='1'` để dùng lại trọng số mặc định. Bộ dựng 2.5D không tạo chuyển động đi bộ, góc sau chưa có ảnh hay video điện ảnh tạo sinh. Mỗi clip chỉ hỗ trợ một thao tác điện thoại chính. Chưa có kiểm tra hình học tay 3D hay bộ chấm điểm giống người.

[Xem kiến trúc và kiểm thử](ARCHITECTURE_UPGRADE.md) · [Huấn luyện và đối chiếu](CHAT_TRAINING.md)

## Chuyển động và thao tác sản phẩm

Đóng phiên cũ, mở `Linh Studio - Motion 3.cmd` để dùng bộ trọng số ngoại tuyến cho đầu, thân, cổ và cổ tay. Để thử với điện thoại, chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng**. Dùng ảnh mặt màn hình cho động tác vuốt. Với áo, giữ **Mặc thử trên Linh** và nhắc đến cổ áo trong câu đủ dài để kiểm tra động tác chạm.

[Đối chiếu sáu cặp video trên máy dựng](output/pilot/continuity-01/index.html) · [Kết quả huấn luyện, kiểm thử và cách tắt bộ lọc](MOTION_CONTINUITY.md). Trang xem nằm trong `output` và không đi cùng bản Git.

## Mặc thử trên Linh

Đóng phiên cũ, chạy `& '.\Linh Studio - Motion 3.cmd'` trong PowerShell từ thư mục dự án. Chọn Linh và giữ **Mặc thử trên Linh** bật. Tải ảnh áo chính diện, đủ thân và hai tay ngắn, nền trơn hoặc PNG trong suốt. Với ảnh áo phù hợp, mỗi góc quay dùng cùng bề mặt trang phục, kể cả cảnh cận và cảnh kết. Hãy xem kỹ phần cổ, tay áo, màu và tỷ lệ hình in trước khi đăng.

- [Video đối chiếu và kết quả huấn luyện](WEAR_REPORT.md) · [Mặc định](output/pilot/wear-02/direct.mp4) · [Trọng số thử nghiệm](output/pilot/wear-02/ridge.mp4) · [Chỉ tải ảnh](output/6d8a771fac1f4800bfe5cc3c51314177.mp4). Các video thử nằm trên máy dựng, ngoài Git.
- Chế độ này dùng ảnh Linh và khuôn 2.5D cố định. Không đo size, suy ra mặt sau hay tạo dáng đi. Hỗ trợ tốt nhất hiện tại là áo thun tay ngắn. Các khuôn khác đang thử nghiệm. Khi ảnh đã nhận diện là đồ mặc hoặc đeo nhưng không khớp khuôn, hãy dùng ảnh khác, sửa nhóm hoặc chủ động tắt mặc thử.
- Chế độ mẫu, Minh, bố cục thủ công và chính sách chỉ cầm, để bàn hoặc không tương tác giữ cách dựng riêng. Với ảnh tải lên của Linh, `try_on=1` mặc định ở `auto`, `flow`, `demo`. Gửi `try_on=0` hoặc chạy `python ai.py --render anh.png --no-try-on` để dùng bộ dựng cũ. `checks.try_on` ghi nhóm khuôn, số thứ tự ảnh, mã bề mặt và số cảnh nếu mặc thử thực sự được dùng.
- Không cần tải mô hình mới hay nhập khóa API để mặc thử. Cách cài Python, FFmpeg và mô hình nền có ở mục **Cài trên máy Windows khác**. Trọng số tùy chọn `assets/drape.npz` đi cùng mã. Đổi `LINH_DRAPE_MODEL` trước khi khởi chạy, giữ cùng cấu hình khi tiếp tục một lượt bị gián đoạn.

[Motion 3 · Nhịp tay, ánh mắt và lời thoại](MOTION_3.md) · Đóng phiên cũ rồi mở `Linh Studio - Motion 3.cmd`. Thử **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng** hoặc chọn Minh để chỉ vào sản phẩm. [Xem sáu cặp A/B trên máy đã dựng](output/pilot/motion-3-01/index.html). Chỉ số quỹ đạo đo nhịp, chưa đánh giá được mức độ giống người thật.

[Motion 2 · Đầu, cổ tay và điện thoại](MOTION_2.md) · Sau khi đóng phiên trước, mở `Linh Studio - Motion 2.cmd` và chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng**. [Xem năm cặp video A/B trên máy đã dựng](output/pilot/motion-2-01/index.html).

[Bản Motion và bốn cặp video so sánh](MOTION_REFINED.md) · Huấn luyện cục bộ cho thân và cổ, nhịp cẳng tay, khẩu hình và độ mở ngón lúc cầm chai hoặc hộp. Sau khi đóng phiên cũ, chạy `Linh Studio - Motion.cmd` rồi chọn **Nhiều góc · Dùng thử → Nâng cao → Minh họa cách dùng**. Chạy `Linh Studio.cmd` để dùng cấu hình mặc định.

[Báo cáo Motion V3, video đối chiếu và cách đo](MOTION_V3_REPORT.md)

Trong [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo), chọn **Chuyển động → Nâng cao** để điều chỉnh phong cách, mức cử chỉ và cách tương tác với sản phẩm. Tiêu chuẩn vẫn được chọn mặc định. Với vật cầm tay, khi không xác nhận được điểm cầm, Linh có thể dùng cảnh bàn và ảnh gốc. Cinematic AI chưa khả dụng trên cấu hình đã thử.

[Cầm điện thoại bằng một tay](HANDHELD_PHONE.md) trong cảnh nói và cảnh cận. Chọn **Nhiều góc · Dùng thử → Nâng cao**, nhập tên có chữ “điện thoại”, tải một ảnh thẳng thấy hai cạnh và đáy máy. Dùng lời dài ít nhất 7,6 giây. Chọn **Cầm trên tay** để giữ ổn định hoặc **Minh họa cách dùng** để [đổi tay, vuốt màn hình hoặc đưa máy lên tai](PHONE_ACTIONS.md). Mỗi video hỗ trợ một thao tác theo câu nói ở khoảng giữa đoạn. Dùng ảnh màn hình để vuốt hoặc mặt lưng để nghe. [Kết quả huấn luyện độ mở ngón và nhịp tay](PHONE_REACH_TRAINING.md).

[Chuyển động đồng bộ và chọn điểm cầm theo ảnh tải lên](NATURAL_PRESENTATION.md) trong chế độ Nâng cao. Để xem cảnh cầm, chọn **Minh họa cách dùng**, dùng lời thoại dài ít nhất 7,6 giây và ảnh một vật có đường viền rõ. Cảnh áo đã hỗ trợ thử cả `--shirt --body` với `pilot.compare_models`.

[Thử biểu cảm, mặc áo, đeo kính và trọng số ngón tay](MOTION_PRODUCT_TRIAL.md) trong chế độ Nâng cao. Với áo thun tay ngắn, chọn ảnh chính diện có hai tay áo tách rõ khỏi thân. Mô hình ngón tay mới cần bật riêng bằng `LINH_REACH_MODEL=trial`.

[Huấn luyện ngoại tuyến và so sánh A/B trên điện thoại, áo đỏ](OFFLINE_TRAINING.md). Hai mô hình thử được bật riêng bằng `LINH_BODY_MODEL=trial` và `LINH_LIP_MODEL=trial`. Hãy hoàn tất lượt dựng đang chạy trước khi đổi cấu hình và khởi động lại.

[Bản nâng cấp giai đoạn 2, thử cầm sản phẩm, tiếp tục dựng và kết quả huấn luyện](PHASE2.md)

[Báo cáo giai đoạn 1, vị trí sửa lỗi và hướng dẫn xác minh trên Windows](BAO_CAO.md)

## Dùng ngay trên máy này

Mở **Linh Studio.cmd** hoặc chạy `python ai.py`. Ứng dụng chỉ lắng nghe trên [127.0.0.1:7860](http://127.0.0.1:7860/). Tệp CMD mở lại phiên đang chạy nếu có.

1. Kéo vào từ 1 đến 5 ảnh của cùng một sản phẩm. Đặt góc chính diện trước. Khi mặc thử, ứng dụng dùng góc đầu tiên khớp khuôn xuyên suốt video. Chọn ảnh chụp chính diện với nền trơn, sản phẩm nằm trọn trong khung. Với áo, trải phẳng và để thấy rõ cả hai tay áo.
2. Mặc định ứng dụng tự tạo video cục bộ sau khi thêm ảnh. Có thể tắt **Tự tạo khi tải ảnh** để chọn loại sản phẩm, đặt tên, thêm thông tin, chọn giọng và nhập lời đọc riêng. Nếu đã nhập lời riêng, Linh sẽ ưu tiên nội dung đó.
3. Xem kết quả, nghe lại phát âm, kiểm tra màu, logo, chi tiết và độ khớp trước khi sử dụng. Có thể sửa lời rồi tạo lại.
4. **Thư viện** mở các video đã tạo. Thư mục `output` chứa MP4, SRT, ảnh bìa JPG và thông tin JSON. Trong khi dựng, `output/.resume/<id>` giữ ảnh đã xử lý, nội dung, bản thu và các đoạn đã xác minh trên máy. Nếu bị gián đoạn, mở lại ứng dụng rồi chọn **Tiếp tục dựng** hoặc **Hủy và xóa mốc**. Sau khi hoàn tất hoặc hủy, ứng dụng dọn dữ liệu tạm của lượt đó. Ảnh sản phẩm có thể xuất hiện nguyên vẹn trong video. Tắt phụ đề trên hình vẫn giữ tệp SRT riêng.

Trong phần tùy chọn, có thể nhập giá bằng số đồng và chọn giới hạn ước tính 15 hoặc 30 giây cho lời tự viết. Lời riêng và SRT ưu tiên giữ nguyên. Bấm × để thay một ảnh mà giữ mô tả. Khi tạm mất kết nối sau khi gửi, bấm **Xem tiếp tiến độ** để theo dõi đúng video. Biến môi trường tùy chọn `LINH_MAX_JOBS` đặt giới hạn 1–3 lượt gồm cả lượt đang dựng, mặc định 3.

## Linh dùng thử sản phẩm ở nhiều góc quay

Mở [Nhiều góc · Dùng thử](http://127.0.0.1:7860/?mode=demo) hoặc bật **Dựng theo lời thoại và SRT** rồi chọn **Nhiều góc · Dùng thử**. Chọn 1–5 ảnh cùng sản phẩm, thêm SRT và bản thu nếu có rồi bấm **Tạo video**. Khi tắt mặc thử, các ảnh khác có thể dùng làm góc cận sản phẩm. Lời thoại ngắn có thể không đủ thời gian cho mọi góc. [Xem bản dựng mẫu](static/linh-demo.mp4) và [tải phụ đề mẫu](static/linh-demo.srt).

- Với tai nghe chụp tai, chọn ảnh có cả hai bên đệm, khoảng trống dưới vòm và nền dễ tách. Khi mặc thử, Linh đeo cùng mẫu tai nghe xuyên suốt. Tắt mặc thử để dùng cách dựng có góc nghiêng hoặc chuyển sang ảnh gốc khi thiếu dữ liệu. Phối cảnh đeo, mặc thử, tỷ lệ tay và điểm chạm là mô phỏng. Góc nghiêng dùng nền có sẵn và lấy màu cùng bề mặt chụp tai từ ảnh đầu tiên. Luôn kiểm tra đường viền, chữ và logo.
- Áo quần, kính và mũ có thể ghép lên nhân vật. Một số đồ nhỏ được giới thiệu trên lòng bàn tay. Với đồ lớn nhận diện được như tủ lạnh, Linh đứng cạnh sản phẩm. Ứng dụng không tự suy ra mọi thao tác sử dụng từ ảnh tĩnh. Xem các mốc cắt và cảnh báo dưới video.
- Khi gọi `POST /api/create`, đặt `presentation=demo`, gửi các ảnh qua trường `images`. Quy định về `srt` và `voice` giống chế độ liền cảnh bên dưới. Kết quả có tên góc trong `checks.angles` tương ứng với từng khoảng thời gian giữa hai mốc `checks.cuts`.

### Phối hợp đầu, cổ, vai và tóc

Các cảnh đeo, cầm và giới thiệu ở bàn dùng chung trục thời gian của lời đọc. Mô hình hồi quy trong `assets/coupling.npz` dự đoán góc cổ và thân trên từ hướng đầu và độ nâng tay ở bảy thời điểm quanh mỗi khung. Búi tóc, tóc mai và khuyên tai dùng mô phỏng lò xo có giảm chấn. Hệ thống giữ mô hình khẩu hình hiện có.

Dữ liệu chuyển động do [CMU Graphics Lab](https://mocap.cs.cmu.edu/) cung cấp với hỗ trợ của NSF #0196217. Dùng [bản BVH](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871/data) của người diễn 18 và 19, mỗi người bốn đoạn 08–11. Để huấn luyện lại, chép tám tệp từ `018/18_08.bvh` đến `018/18_11.bvh` và `019/19_08.bvh` đến `019/19_11.bvh` vào cùng một thư mục. Cài thêm SciPy cho bước huấn luyện rồi chạy `python train_coupling.py <thu_muc_BVH>`. Có thể đặt `--output <tep.npz>` để giữ bản đang dùng.

Mô hình học trên người 18 và kiểm tra trên người 19 trong cùng bốn hoạt động. So với tư thế trung tính, sai số góc tuyệt đối trung bình của cổ giảm từ 5,11° xuống 3,59° và thân trên từ 3,41° xuống 3,13°. Đây là phép đo dự đoán góc khớp trên dữ liệu ghi chuyển động. Chất lượng hình ảnh, ngón tay và độ khớp sản phẩm vẫn cần xem trên video.

## Linh quay liền cảnh theo SRT và giọng đọc

Mở [chế độ quay liền cảnh](http://127.0.0.1:7860/?mode=flow). Chọn một ảnh chính diện của sản phẩm, ưu tiên PNG đã tách nền. Chọn SRT rồi bấm **Tạo video**. Chế độ này đợi người dùng bấm tạo, kể cả khi “Tự tạo khi tải ảnh” được bật ở chế độ nhiều cảnh. [Xem video thử](static/linh-flow.mp4) và [tải SRT tiếng Việt mẫu](static/linh-flow.srt).

- **Ảnh và SRT** dùng giọng nữ Piper cục bộ. Các đoạn phụ đề nối nhau được đọc theo cụm. Ứng dụng căn từng đoạn bằng bộ lọc atempo, giữ cao độ và dừng ở mốc cuối của SRT. Nếu nội dung không thể đọc đủ trong thời gian cho phép, ứng dụng báo số đoạn cần sửa.
- **Ảnh, SRT và giọng đọc** dùng bản thu gốc. WAV, MP3, AAC, M4A và MP4 được hỗ trợ tới 64 MB. MP4 chỉ cung cấp âm thanh từ luồng tiếng đầu tiên. Dùng giọng thu riêng, trùng nội dung và thời gian với SRT. Nhạc hoặc nhiều người nói có thể làm sai lệch khẩu hình. Tệp âm thanh tạm được dọn sau giải mã. Tiếng vẫn có trong video thành phẩm.
- **Chỉ có ảnh** dùng lời tự viết hoặc lời đã nhập. Tắt **Phụ đề** để giữ SRT riêng. Tắt **Dựng theo lời thoại và SRT** để dùng lại các bố cục nhiều ảnh hoặc chuyển sang Minh.
- **Phụ đề** nhận UTF-8 hoặc UTF-16 có BOM, tối đa 128 KB, 200 đoạn và 120 giây. Mỗi đoạn cần mốc bắt đầu nhỏ hơn mốc kết thúc, không chồng lấn. Giữ nguyên mốc trên SRT xuất. Chữ trên video được chia nhỏ để đọc dễ hơn. Phần hình có thể dài hơn tiếng tối đa một khung do xuất ở 30 fps.

`POST /api/create` nhận thêm hai trường multipart `srt` và `voice` bên cạnh `images`. Trường `voice` cần `srt`. Chọn `presentation=flow` để dùng chế độ này kể cả khi không có SRT. Ứng dụng chỉ phục vụ trên máy cục bộ và vẫn kiểm tra tiêu đề `X-Linh-Studio`.

`timed.py` căn dải phổ của bản thu với mẫu phát âm tiếng Việt bằng DTW trong từng đoạn. Mô hình khẩu hình cục bộ và tín hiệu giọng tạo sáu thông số cho hàm và môi mỗi 10 ms. Căn chỉnh này giả định lời khớp SRT, chưa tự nhận dạng hay sửa từ đọc sai. `presenter.py` kết hợp độ mở môi dự đoán, nhấn âm và từ gợi ý để chọn mốc liếc, chuyển trọng tâm và đưa tay. Cẳng tay, cổ tay và các ngón có trục riêng trong lưới đã hiệu chỉnh cho Linh. Đây là nhân vật dựng từ ảnh có sẵn với phạm vi chuyển động giới hạn, chưa tái tạo được góc khuất, cầm nắm mọi sản phẩm hay thay diễn xuất của người thật trong MP4. Máy quay cố định, sản phẩm ở lớp độc lập.

Báo cáo kiểm tra lưu trong JSON của video, gồm thời điểm cử chỉ, chớp mắt, thời lượng môi còn mở khi tín hiệu im và sai số màu vùng sản phẩm trên bản giải mã thu nhỏ. Các phép đo này không xác nhận từng âm vị, hình dáng ngón tay hay mọi chi tiết logo.

## Minh và ba cảnh sinh hoạt

Chọn **Minh** ở mục **Nhân vật & giọng đọc** trước khi tải ảnh. Bấm phát để xem [bản ghép](static/minh.mp4) hoặc mở từng cảnh bên dưới. Trên máy mới, chạy `python prepare_models.py --minh` để cài thêm giọng nam đã kiểm tra SHA-256. Không cần mạng trong lúc dựng. Linh vẫn là mặc định.

- [Nói và chỉ tay](static/minh-talk.mp4) dùng lời thoại tiếng Việt để căn thời điểm liếc, đưa tay và hạ tay. Khi đưa ảnh vào, Minh hướng ngón trỏ đến gần viền sản phẩm trên bàn. Tỉ lệ đặt trên bàn chỉ để minh họa. Nếu việc tách nền không đáng tin cậy, chương trình giữ nguyên ảnh. Lời quá ngắn (dưới 1,45 giây) sẽ bỏ động tác chỉ tay.
- [Cầm và xoay](static/minh-lift.mp4) dùng một quả cầu mờ có dấu lõm. Ngón cái và ngón trỏ khép trước khi nhấc. Vật và bàn tay xoay cùng trục, sau đó tay thả vật trên bàn. Đây là cảnh thử với hình học đã biết. Một ảnh sản phẩm chưa đủ để tái tạo mặt khuất và lực tiếp xúc.
- [Quay đầu](static/minh-turn.mp4) dùng ánh mắt dẫn chuyển động, một cái chớp mắt rồi đổi tư thế ngồi. Hai cảnh sau chỉ có tiếng môi trường mô phỏng.

Ảnh nhân vật, tay và bàn là tài nguyên AI tạo sẵn. `build_minh.py` hiệu chỉnh biểu cảm bằng MediaPipe và các mô hình chân dung cục bộ. Ứng dụng dùng sẵn `assets/minh_face.npz`. `everyday.py` điều khiển lưới mặt, bàn tay, ánh sáng và camera. Đây là chuyển động lập trình theo từng cảnh, chưa mô phỏng cơ toàn thân hay mọi kiểu cầm. Chạy `python render_minh.py` để dựng và kiểm tra lại các video mẫu trong `static`. Lệnh này thay các tệp mẫu Minh sau khi kiểm tra. Độ dài có thể thay đổi nhẹ giữa các lần tổng hợp giọng.

Để dựng từ ảnh bằng dòng lệnh, dùng `python ai.py --render anh.png --presentation minh`. Minh giữ phụ đề ở tệp SRT riêng và không chèn thêm chữ lên hình. Chữ trên ảnh gốc vẫn được giữ.

Giọng [Điềm Đạm của vnhellboy](https://huggingface.co/vnhellboy/vietnamese-piper-voices) là giọng tổng hợp dùng Piper. Tác giả ghi nhận mô hình kế thừa VAIS-1000 (CC BY 4.0) và một phiên bản cũ dùng dữ liệu Lessac / Blizzard 2013 chỉ dành cho nghiên cứu. Cần kiểm tra điều kiện sử dụng trước khi khai thác thương mại.

## Xuất video dọc và kiểm tra chất lượng

Trong **Nội dung và chất lượng xuất**, chọn cấu hình trước khi bấm tạo. Mức mặc định dựng trực tiếp trên bộ đệm OpenGL 1080 × 1920, lưới 270 × 480 và phụ đề ở độ phân giải đầu ra. Các mốc hình học vẫn dùng hệ tọa độ 720 × 1280 để tương thích với các tư thế cũ. Độ nét thực tế của nhân vật phụ thuộc vào ảnh mẫu. Các ảnh có kích thước nhỏ hơn khung xuất vẫn phải nội suy.

| Cấu hình | Kích thước | Tốc độ bit video mục tiêu |
| --- | --- | --- |
| standard | 1080 × 1920 | 10 Mbps |
| high | 1080 × 1920 | 11 Mbps |
| draft | 720 × 1280 | 5 Mbps |

MP4 dùng H.264, 30 hình/giây, yuv420p, BT.709 và AAC 48 kHz. FFmpeg lấy mẫu lại từ giọng Piper 22,05 kHz. Tốc độ bit thực tế được đo sau khi xuất. Trong thư viện, mỗi video mới có số liệu và cảnh báo bên dưới khung xem.

- **Sản phẩm**. Khi tắt mặc thử và bật giữ dáng gốc, ảnh tải lên vốn cần ướm sẽ được đặt trên bàn. Hãy chọn **Giữ nguyên ảnh** để bỏ qua cả bước tách nền. Hai bộ mẫu dùng nhân vật minh họa riêng, ảnh chụp gốc ở giữa và cảnh cận lấy từ cùng ảnh. Một ảnh đơn không cho biết kích thước vật lý hoặc chi tiết ở mặt khuất.
- **Lời đọc**. Câu tự viết được ưu tiên. Nếu để trống, ứng dụng dùng mẫu câu theo nhóm, màu ước lượng và thông tin nhập ở ô điểm nổi bật. Hãy kiểm tra tên và màu do máy suy đoán. Phần mềm không suy ra công suất, giá bán hay các thông số kỹ thuật từ ảnh.
- **Phụ đề**. Mốc từ ưu tiên căn theo các âm vị Piper. Nếu số khoảng trắng khác số từ, chẳng hạn khi đọc chữ số, ứng dụng ước lượng bằng độ dài từ và mốc âm gần nhất. Tệp SRT giữ văn bản thuần. Phần tô từ chạy trên phụ đề ghi vào hình. Cảnh đứng cạnh dùng vùng trống phía trên bên phải.
- **Kiểm tra tự động**. Trước khi lưu, ứng dụng kiểm tra kịch bản với các câu và từ phụ đề, mốc lời, khoảng nghỉ, điều khiển hàm, nguồn ảnh nhân vật và thứ tự cảnh. Sau mã hóa, chương trình giải mã toàn bộ hình ở 72 × 128 để dò khung đen, đứng hình, lặp, nhấp nháy, thay đổi cục bộ đột ngột và so ảnh sản phẩm giữa cảnh với ảnh đã bố cục. Âm thanh được kiểm tra tín hiệu, đỉnh âm lượng, ngắt tiếng và độ dài. Cấu hình sai, thiếu khung, mất tiếng hoặc lệch thời lượng trên 50 mili giây sẽ chặn công bố tệp. Cảnh báo còn lại có trong trường `checks.warnings` của kết quả.
- **Phạm vi kiểm tra**. Các phép đo dùng ngưỡng và dữ liệu điều khiển. Chúng có thể bỏ sót méo ngón tay, chữ nhỏ, khác biệt nhận diện, phát âm sai hoặc lệch môi cục bộ. Cần nghe và xem lại bản xuất trước khi đăng.

Các tùy chọn mới cho `POST /api/create` gồm `quality` với ba mức trên, `highlight` và `faithful` nhận 1 hoặc 0. Hai cờ mặc định bật. Dòng lệnh hỗ trợ `--quality high`, `--plain-captions` và `--try-on`. Máy cần cả FFmpeg và FFprobe trên PATH.

[Xem so sánh trước và sau](static/so-sanh.mp4). Hai bên dùng cùng lời và cùng tín hiệu giọng nói. Nhánh cũ dùng bộ điều khiển miệng và bộ dựng cũ với mốc câu đã đồng bộ để đối chiếu. Bản ghép đã thu nhỏ để xem cạnh nhau. Dùng [video tai nghe](static/headphones.mp4) hoặc [video áo len](static/cardigan.mp4) để xem độ phân giải thực.

## Dựng video hoàn toàn trên máy

Sau khi cài mô hình, Linh Studio đọc ảnh, tổng hợp giọng và dựng hình tại máy. Ứng dụng kiểm tra tệp cục bộ khi khởi động. Lệnh cài đặt riêng `python prepare_models.py` cần mạng nếu thiếu tệp.

- CLIP nhận diện, U²-Net tách nền, Depth Anything ước lượng chiều sâu. Linh Studio dùng OpenGL để dựng chuyển động, Piper đọc tiếng Việt và FFmpeg xuất MP4.
- Hai mạng cục bộ phối hợp khi Linh nói. Mạng đầu dự đoán sáu chuyển động từ âm thanh và các mốc phát âm. Mạng thứ hai điều chỉnh độ mở và độ rộng của môi theo các khung liền kề. Các bộ phận được điều khiển gồm hàm, độ tròn và rộng môi, độ mím, mức lộ răng và độ cuộn môi dưới. Bộ biểu cảm theo góc mặt được dựng trước bằng LivePortrait.
- Chọn **Tự nhiên**, **Nói khẽ** hoặc **Nhấn rõ âm** để thay đổi biên độ khẩu hình, độc lập với giọng đọc. [So sánh hai phiên bản trên cùng một đoạn thoại](static/khau-hinh.mp4).

### Đầu, mắt và hàm khi nói

Linh Studio đo cao độ trên các cửa sổ 44 mili giây, kết hợp với cường độ giọng và khoảng nghỉ để chọn thời điểm đổi tư thế. Nhịp nhướng mày có thể đến sớm hơn cái gật đầu. Các chuyển động giữa hai tư thế tăng tốc và giảm tốc từ từ. Hướng nghiêng do chương trình chọn để dàn cảnh. Hai mạng khẩu hình vẫn phụ trách môi và hàm.

Mỗi góc nói dùng một bề mặt dựng từ 468 mốc của chính ảnh Linh. Hàm dưới chuyển động riêng trước khi xoay đầu quanh trục cổ. Khi chớp mắt, mí trên che dần con ngươi. Các góc quay lớn vẫn bị giới hạn bởi ảnh gốc. Cảnh cận tai nghe nhìn nghiêng là cảnh nghe, có lời thuyết minh bên ngoài.

Tư liệu đối chiếu gồm [cảnh nói trước ống kính](https://www.pexels.com/video/woman-talking-in-front-of-camera-8048249/), [cảnh đeo tai nghe](https://www.pexels.com/video/woman-looking-at-the-camera-while-talking-8048254/) và [nghiên cứu về thời điểm chuyển động chân mày và đầu](https://www.sciencedirect.com/science/article/pii/S0167639313000691). Hai video chỉ dùng để quan sát và đo biên độ. Ứng dụng không lưu hình ảnh hay giọng của người trong video tham chiếu.

Tệp `assets/head_geometry.npz` đã chứa bề mặt và tâm xoay của 11 góc quay. Khi thay ảnh Linh, cập nhật mốc trong `motion.py` và `presentation.py` rồi dùng `python build_head.py --landmarker face_landmarker.task` để tạo lại. Bước tạo dữ liệu cần SciPy, MediaPipe và [tệp Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). Khi xuất video, chương trình đọc trực tiếp dữ liệu đã tạo trên máy.

### Cách giới thiệu trên máy

Hai nút **Áo len** và **Tai nghe** dùng bộ cảnh mẫu riêng. Với ảnh bạn tải lên, Linh nhận diện theo 19 nhóm và chọn bố cục tương ứng. Tắt **Tự tạo khi tải ảnh** để chọn bố cục trước khi dựng. Trong **Nội dung và chất lượng xuất**, bạn có thể ghi tên hoặc sửa loại sản phẩm nếu nhận diện chưa chính xác.

| Lựa chọn | Phù hợp với |
| --- | --- |
| Tự chọn theo sản phẩm | Nhận diện nhóm và chọn khuôn phù hợp. Mặc thử được bật sẵn với Linh. |
| Trên lòng bàn tay | Vật nhỏ như mỹ phẩm, điện thoại, ví và đồng hồ. |
| Đặt trên bàn | Túi, giày, thiết bị bếp, thực phẩm đóng gói, sách, đồ chơi và dụng cụ. |
| Đứng cạnh sản phẩm | Nội thất, tủ lạnh, máy giặt và các món lớn. |
| Giữ nguyên ảnh | Món khó xác định kích thước, bộ nhiều món, ảnh có người mẫu hoặc phông nền phức tạp. |

Ưu tiên ảnh PNG hoặc WebP có nền trong suốt. Ngoài chế độ mặc thử, ứng dụng có thể giữ nguyên ảnh khi tách nền không đạt. Nhãn ở khung xem trước cho biết bố cục thực tế. Một số ảnh có thể bị nhận nhầm hoặc tách thiếu. Hãy kiểm tra tỉ lệ, màu, bao bì và lời đọc trước khi dùng video.

Trên máy, Linh có các cử chỉ đã thiết kế sẵn theo bố cục. Trong cảnh cận, đường chỉ tay được giới hạn theo vùng sản phẩm nhìn thấy. Ảnh gốc được giữ phẳng để tránh làm cong chữ. Lời ngắn dưới 3 giây chỉ có cảnh đầu. Cử chỉ toàn thân phụ thuộc vào các tư thế đã thiết kế. Phần mềm chưa tự tạo được mọi thao tác theo lời mô tả.

## Huấn luyện lại khẩu hình

`cinema.py` thực hiện suy luận bằng NumPy với trọng số trong `assets/articulation.npz`. Mạng dùng hai lớp ẩn 96 và 48 nút, đọc ngữ cảnh trong khoảng 130 mili giây trước và sau mỗi mốc. Nó dự đoán một bộ sáu giá trị mỗi 10 mili giây. Mô hình giọng nói, nhận diện và xử lý ảnh nền được giữ nguyên.

Bản kèm theo được huấn luyện trên 88 câu do Piper đọc ở ba tốc độ. Nhãn chuyển động do người thiết kế quy định theo âm vị và cường độ âm thanh. Tất cả các lượt đọc của cùng câu luôn thuộc một tập duy nhất. 77 câu được dùng để học và 11 câu để chọn trọng số. Sai số lưu trong trường `metrics` của tệp trọng số chỉ đo mức khớp nhãn tổng hợp. Mạng thứ nhất học cách phát âm từ các nhãn tổng hợp. Mạng thứ hai học nhịp chuyển động từ video hoạt hình.

Chỉ bộ huấn luyện cần thêm scikit-learn. Chạy tại thư mục dự án sau khi đã cài các phụ thuộc và mô hình.

```powershell
python -m pip install scikit-learn==1.9.1
python train_lips.py
```

Lần đầu, chương trình lưu đặc trưng và nhãn trong `tmp/voice_training.npz`. Khi thay đổi câu, đặc trưng hay nhãn, thêm `--data tmp/voice_v2.npz` để tạo tập mới. Có thể huấn luyện thử với `--output tmp/articulation_test.npz`. Lệnh mặc định thay tệp trọng số nếu sai số thấp hơn dự đoán hằng số trên tập kiểm tra. Khởi động lại Linh Studio để đọc trọng số mới.

### Chuyển động giữa các khung hình

`assets/dialogue.npz` là mạng hồi quy hai lớp ẩn 32 và 16 nút. Mỗi lần dự đoán dùng chín mốc ở 30 khung hình/giây. Dữ liệu được chuẩn hóa theo khoảng cách giữa hai khóe mắt ngoài, rồi loại những cảnh mặt quá nhỏ, bị mất dấu hoặc chuyển cảnh đột ngột. Khi dựng, các âm cần khép môi vẫn được ưu tiên. Mắt và đầu đổi hướng theo thời điểm nhấn của câu. Chuyển động khi hít thở không dùng âm thanh từ video mẫu.

Tham chiếu chuyển động là [phim hoạt hình do Bản Tin Cherry đăng](https://www.youtube.com/watch?v=lTqYTfxsZSI). Các đoạn được chọn nằm trong khoảng đầu phim, phút 27 và gần mốc 4 giờ 01 phút. Bản này dùng 730 khung hình từ 8 đoạn để học và 210 khung hình từ 3 đoạn khác để chọn trọng số. Mục tiêu huấn luyện là khôi phục độ mở và độ rộng môi sau khi thêm nhiễu vào chuỗi số đo. Sai số này chỉ đo khả năng khôi phục hai tỉ lệ. Ứng dụng không chứa phim nguồn hoặc giọng lồng tiếng. Hai bên trong [video so sánh](static/khau-hinh.mp4) dùng cùng một bản thu tiếng Việt.

Để tự huấn luyện phần chuyển động với các đoạn phim cục bộ, dùng hai nhóm cảnh khác nhau, mỗi đoạn có một khuôn mặt rõ gần giữa hình. Chỉ bước đo từ video cần MediaPipe và tệp [Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). Chạy thử với đường dẫn riêng trước khi thay trọng số đang dùng.

```powershell
python -m pip install scikit-learn mediapipe opencv-python-headless
python train_dialogue.py --landmarker landmarks.task --train noi.mp4 hoi.mp4 --valid dap.mp4 --output tmp/dialogue.npz
```

Có thể dùng tệp NumPy dạng ma trận gồm sáu cột theo thứ tự số khung, khoảng cách hai khóe mắt ngoài, tọa độ mũi ngang và dọc, độ mở môi và chiều rộng miệng. Hai tỉ lệ cuối được đo theo khoảng cách mắt. Nếu dùng toàn bộ tệp NPY, bỏ tùy chọn `--landmarker`. Máy chỉ cần NumPy để chạy hai mạng khẩu hình đã huấn luyện.

## Cài trên máy Windows khác

Dùng Python 3.13 x64, trình điều khiển OpenGL 3.3, phông Segoe UI và FFmpeg có libx264, libx264rgb, FFprobe và bộ lọc ass (libass) trên PATH. Sao chép mã, thư mục `assets`, `static` và `templates`. Có thể sao chép cả `models` để tránh tải lại khoảng 251 MB mô hình. Thư mục `.deps` chỉ dùng cho máy hiện tại.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_models.py
.\.venv\Scripts\python.exe ai.py
```

Bộ biểu cảm có sẵn trong `assets/expressions.npz`. Khi thay ảnh nhân vật hoặc góc quay, cập nhật mốc khuôn mặt trong `motion.py` rồi dùng `python expressions.py` để dựng lại bộ biểu cảm. Lệnh này cần các mô hình LivePortrait và chỉ phục vụ chuẩn bị tài nguyên.

Để dựng từ dòng lệnh, dùng `python ai.py --render static/cardigan.png --name "Áo khoác len" --no-try-on`. Lệnh này xử lý ảnh như một lượt tải mới. Có thể thêm `--group furniture --presentation floor` cho đồ nội thất. Dùng `--help` để xem các lựa chọn. Chạy `python -m unittest -v test_studio test_reliability` để kiểm tra chức năng. Bộ kiểm thử kiểm tra việc dựng MP4 khi kết nối mạng đã bị chặn trong tiến trình Python.

## Nguồn

- Hình nhân vật, tư thế và hai sản phẩm mẫu được tạo bằng ImageGen tích hợp. [Mô tả và đường dẫn từng ảnh](assets/PROMPTS.md).
- [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32), [U²-Net](https://github.com/xuebinqin/U-2-Net) và [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small).
- [Piper](https://github.com/OHF-Voice/piper1-gpl), giọng [vi_VN-vais1000-medium](https://huggingface.co/rhasspy/piper-voices/tree/main/vi/vi_VN/vais1000/medium), dữ liệu [VAIS-1000](https://ieee-dataport.org/documents/vais-1000-vietnamese-speech-synthesis-corpus) theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Thông tin nguồn lưu tại `models/VOICE_CARD.txt`. Giọng tổng hợp có chỉnh nhịp, phối nhạc và được ghi nguồn trong siêu dữ liệu MP4.
