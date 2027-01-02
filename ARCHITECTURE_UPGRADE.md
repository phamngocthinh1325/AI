# Kiến trúc Linh Studio sau khi thêm Chat-to-Video

Mốc đối chiếu là `a820587` trên nhánh `main`. Trình dựng thủ công ở `/` và Chat ở `/chat` dùng chung dịch vụ Flask, mô hình trên đĩa, hàng đợi, kiểm tra chất lượng và thư viện. Mỗi lệnh tạo hoặc sửa hợp lệ sinh một phiên bản có mã riêng.

## Sơ đồ dữ liệu

```mermaid
flowchart TD
  U["/chat · Tin nhắn, ảnh, TXT, SRT, bản thu"] --> P["chat_projects · dự án, lịch sử, khóa gửi"]
  P <--> D["output/.chat · JSON và tài nguyên cục bộ"]
  P --> I["intent_model + chat_director · ý định, phủ định, chỉ dẫn"]
  I --> Q["Hỏi đáp, trạng thái, lịch sử hoặc thiếu ảnh"]
  Q --> P
  I --> B["studio_brief · kế hoạch yêu cầu"]
  B --> J["ai.enqueue_job · hàng đợi chung"]
  M["/ · Trình dựng thủ công"] --> J
  J <--> C["checkpoints.Journal · output/.resume"]
  J --> R["products · nhận diện và lời đọc"]
  R --> A["speech hoặc timed · giọng, từ, mốc môi"]
  A --> S["movie + directed · chọn cảnh theo thời gian thật"]
  S --> W["wardrobe, filming, everyday · trang phục và tiếp xúc"]
  W --> T["choreography, motion, coupling · khớp và biểu cảm"]
  T --> V["OpenGL, phụ đề, trộn âm và FFmpeg"]
  V --> K["quality.verify + kiểm tra VideoBrief"]
  K --> H["ai.publish · MP4, SRT, JPG, JSON"]
  H --> P
```

Khi người dùng chưa đưa SRT, thời lượng ban đầu chỉ là mục tiêu. Bộ dựng tạo tiếng trước để lấy đồng hồ thật. Sau đó `preview` trả về phân cảnh đã căn thời gian. Chỉ khi kiểm tra đầu ra đạt, `finish` mới ghi thời lượng và phân cảnh cuối vào JSON. Câu chỉ dẫn như “Linh chỉnh cổ áo” có thể điều khiển hình mà không bị đọc thành lời.

## Thành phần và trách nhiệm

| Phần | Mã đang chạy | Trách nhiệm và giới hạn |
|---|---|---|
| Giao diện | `templates/index.html`, `static/app.js`, `static/app.css` | Giữ luồng thủ công, ảnh, tùy chọn, thư viện và khôi phục. Có liên kết sang Chat. |
| Hội thoại | `templates/chat.html`, `static/chat.js`, `static/chat.css`, `chat_projects.py` | Chọn dự án, gửi nhiều ảnh, chờ xử lý, chuyển phiên bản, xem cảnh, phát và tải kết quả. Hình tham chiếu chỉ dùng để đối chiếu. |
| Hiểu lệnh | `intent_model.py`, `chat_director.py` | Mô hình tuyến tính phân loại 5 ý định. Quy tắc tiếng Việt và tiếng Anh tách lời đọc, yêu cầu chỉnh sửa, câu hỏi, phủ định và phạm vi cảnh. Nhãn dự đoán đơn lẻ không cấp quyền dựng. |
| Hợp đồng | `studio_brief.py`, `chat_providers.py` | Kiểm tra cấu trúc JSON, mã dự án và sản phẩm, thứ tự cảnh, phạm vi thời gian, giọng và chế độ xuất. Nhà cung cấp video mặc định gọi chính `movie.render`. |
| Điều phối | `ai.py`, `resources.py`, `runtime_support.py` | Kiểm tra yêu cầu, giới hạn RAM và hàng đợi, cập nhật tiến độ, theo dõi FFmpeg, công bố sau kiểm tra. |
| Sản phẩm | `products.py`, `presentation.py`, `scenes.py` | Xác minh và chuẩn hóa ảnh, phân loại, chọn cách trưng bày theo nhóm/kích thước, tạo lời từ dữ kiện, chuẩn bị lớp hình và camera OpenGL. |
| Mặc thử | `wardrobe.py`, `garment_fit.py`, `eyewear_fit.py`, `wear_catalog.py` | Chọn khuôn theo nhóm, dùng lại cùng bề mặt cho các góc của Linh. Độ chính xác phụ thuộc đường viền, tư thế và góc ảnh. Yêu cầu mặc bắt buộc phải qua kiểm tra. |
| Góc quay | `direction.py`, `filming.py`, `directed.py` | Chọn nhịp cắt, kiểm tra tư thế cầm, góc cận, vị trí tay, hướng nhìn, âm thanh tiếp xúc. Mỗi cảnh ghi hành động chấp nhận được và mốc thực. |
| Hành động | `action_plan.py`, `gesture_timing.py`, `interaction.py`, `pickup.py`, `phone_actions.py` | Phân tích dấu hiệu trong lời, pha đến gần, nắm, nâng, xoay và đặt. Giới hạn thao tác điện thoại theo mặt máy nhìn thấy. |
| Nhân vật | `presenter.py`, `everyday.py`, `choreography.py`, `motion.py`, `coupling.py`, `continuity.py` | Linh và Minh có góc và tư thế riêng. Ghép nhịp lời, ánh mắt, đầu, thân và cổ tay. Bộ lọc quỹ đạo chỉ hoạt động trên các kênh có dữ liệu. |
| Âm thanh | `speech.py`, `timed.py`, `cinema.py`, `subtitles.py` | Piper tiếng Việt hoặc căn bản thu theo SRT của Linh. Khẩu hình từ âm thanh và căn âm vị. Nhạc nền giảm khi có tiếng. Minh xuất SRT riêng nhưng không đốt chữ lên hình. |
| Xuất bản | `movie.py`, `segments.py`, `checkpoints.py`, `quality.py` | Lưu từng đoạn, chuẩn bị âm thanh và ASS, mã hóa H.264/AAC, kiểm tra số khung, hình, tiếng, đồng bộ và phụ đề trước khi xuất. |

## Trạng thái dự án và tính nhất quán

- `POST /api/chat/projects` tạo dự án. `GET /api/chat/projects` liệt kê dự án theo lần cập nhật. `GET /api/chat/projects/<id>` trả về hội thoại, tài nguyên, các mã phiên bản và lượt dựng mới nhất.
- `POST /api/chat/projects/<id>/messages` nhận các trường `message`, `name`, `quality`, `images`, `references`, `script`, `srt`, `voice`. Gửi `X-Linh-Studio: 1` và khóa `Idempotency-Key` cố định khi thử lại cùng lượt. Đổi nội dung nhưng giữ khóa sẽ gặp HTTP 409.
- Dự án lưu tại `output/.chat/<id>/project.json` cùng tệp ảnh và âm thanh đặt tên theo SHA-256. Không dùng tên tải lên làm đường dẫn đích. Người có quyền đọc thư mục này có thể đọc hội thoại và đầu vào. Dữ liệu không tự hết hạn.
- Tối đa 5 ảnh của cùng sản phẩm và 3 ảnh đối chiếu. Các ảnh sản phẩm theo đúng thứ tự tạo nên một mã nhận diện dùng chung cho các cảnh. Mã băm khóa đầu vào, không xác minh bằng thị giác rằng các ảnh đều cùng món hàng.
- Tải bộ ảnh khác sẽ bỏ chỉ dẫn cũ để tránh lẫn sản phẩm. Chỉnh giọng hoặc sửa lời khi giữ ảnh sẽ dùng lại trạng thái gần nhất. Sửa cảnh thay phần thoại đã chọn rồi dựng phiên bản đầy đủ vì thời gian đọc và ranh giới cảnh có thể đổi. Bản cũ vẫn có thể xem.
- `QUESTION`, `STATUS` và `HISTORY` không đưa việc vào hàng đợi. `GENERATE` hoặc `EDIT` thiếu ảnh tạo yêu cầu chờ. Gửi tiếp ảnh trong cùng dự án sẽ dùng lại chỉ dẫn. Phong cách hoặc động tác vượt khả năng có thể bị chặn hay ghi cảnh báo. Luôn xem lại cảnh báo của phiên bản.
- Bản mặc thử kiểm tra hình người đã mặc qua các cảnh. Điện thoại đổi tay phải có sự kiện chuyển tay. Yêu cầu cấm thao tác được đối chiếu với kế hoạch. Các kiểm tra logic không đo được hết lỗi va chạm 3D hay sai một nét logo sau nén.

## Tài nguyên, lỗi và khôi phục

Máy kiểm tra có khoảng 16 GB RAM và NVIDIA RTX 3050 Laptop 4 GB. Kết quả ONNX Runtime ghi `CPUExecutionProvider`. Nhật ký video vuốt màn hình ghi OpenGL dùng Intel Iris Xe. Việc nhận ra card NVIDIA không chứng minh suy luận hay dựng khung chạy trên CUDA.

- Một luồng dựng hoạt động tại một thời điểm. `LINH_MAX_JOBS` giới hạn tổng số việc đang chạy và chờ từ 1 đến 3. Chat và trình thủ công dùng chung khóa giải mã ảnh, theo dõi bộ nhớ và chỉ mục chống trùng. Nếu chật hàng đợi, thử lại cùng khóa khi có chỗ.
- Khi RAM còn dưới 1.100 MB và đã có việc hoạt động, dịch vụ từ chối nhận thêm. Khi phần bộ nhớ còn dùng được dưới 512 MB, hệ thống thu gom rồi kiểm tra lại. Các ngưỡng này không bảo đảm mọi lời gọi GPU hoặc mã gốc luôn thành công.
- `Journal` ghi các bước sản phẩm, kịch bản, tiếng, nhân vật, chuyển động, môi, khung hình và mã hóa. Mỗi đoạn đầy đủ có 60 khung. Kiểm tra tệp và mã băm trước khi dùng lại. Đoạn cuối chưa xác minh có thể phải dựng lại.
- Khởi động lại cùng phiên bản mã, trọng số và cấu hình. Mở dự án, chọn **Tiếp tục** khi có mốc hợp lệ. API dùng `POST /api/recovery/<job_id>` với `action=resume`. Đổi mô hình giữa hai lượt có thể khiến mốc không tương thích. Không xóa `output/.resume` khi còn việc cần phục hồi.
- Mốc bản nháp là 720 × 1280, bản tiêu chuẩn và chất lượng cao là 1080 × 1920. Kiểm tra đầu ra ở 30 fps, AAC 48 kHz và chênh thời gian hai luồng tối đa 50 ms. Độ khớp từng âm tiết vẫn cần kiểm tra bằng mắt và tai.

## Kết quả kiểm tra theo giai đoạn

| Mốc | Bằng chứng |
|---|---|
| Trước khi sửa | 290 bài Python và 22 bài Node đạt. Edge đã tải ảnh, phát MP4 Full HD, đối chiếu tệp tải và mở lại trang. |
| Hội thoại và lưu dự án | `test_chat.py` kiểm tra câu hỏi, sửa cảnh, trạng thái, lịch sử, gửi lại, ảnh thiếu hoặc sai, SRT, nhiều dự án, phản hồi LLM sai và ràng buộc đầu ra. |
| Kế hoạch và tiếp xúc | `test_directed.py` kiểm tra điện thoại, hướng cầm, phủ định, cổ áo, nhận diện sản phẩm, chỉ tay của Minh và âm thanh tiếp xúc. |
| Giao diện | `test_chat_ui.cjs` chạy Edge rộng 320–1280 px với phản hồi giả lập. Một lượt độc lập qua Edge gửi thật ảnh và kịch bản, phát được video, tải lại và hỏi tiến độ mà không tạo thêm phiên bản. |
| Sau tích hợp | Bản cuối gồm kiểm tra ràng buộc của trọng số phụ đạt 314 bài Python và 22 bài Node. [Xem báo cáo huấn luyện](CHAT_TRAINING.md). Kiểm thử tự động không thay thế đánh giá chất lượng hình người. |

[Video thật từ Chat](output/65f6077901a44be7a7ba6cb9b1c1ee43.mp4) dùng ảnh mặt trước điện thoại. Ba cảnh giữ tư thế cầm, cảnh giữa vuốt và có âm thanh chạm. Video nháp có 285 khung, 720 × 1280, thời lượng lời 9,47 giây, chênh hai luồng 27 ms. [Video áo thun](output/2c844d192c8448d1a1556bbbe8b15265.mp4) qua bốn góc, kiểm tra ngôi sao năm cánh đạt 454/454 khung. Đây là tệp trên máy thử, ngoài Git.

## Giới hạn và hướng nâng cấp

1. Bộ hiểu lệnh dùng mô hình nhỏ và quy tắc. [Báo cáo](pilot/intent_report.json) ghi 38/40 câu đúng trên tập thử tự biên soạn sau khi học 120 câu. Hai câu nhầm giữa hỏi đáp và trạng thái. Không dùng điểm này để suy ra khả năng hiểu mọi hội thoại. Ưu tiên bổ sung câu hỏi gián tiếp, phủ định nhiều mệnh đề và chỉnh sửa có tham chiếu.
2. Mặc định hoàn toàn ngoại tuyến. Nếu chủ động cấu hình máy chủ ngôn ngữ tương thích tại địa chỉ loopback, máy chủ nhận văn bản tin nhắn hiện tại. Chỉ chấp nhận gợi ý góc không tiếp xúc thuộc danh sách cho phép. Chưa đo chất lượng bằng LLM chạy thật. Không có nhà cung cấp tạo video điện ảnh cài sẵn.
3. Chỉ dẫn cầm hoặc chỉ điện thoại đòi hỏi hình dáng phù hợp, đúng mặt máy và đủ thời lượng. Hiện giới hạn một thao tác điện thoại chính trong mỗi clip. Trình dựng 2.5D dựa trên khuôn đã hiệu chỉnh, chưa có nhìn từ sau, đi bộ tự do, tương tác nhiều người hay điều khiển từng ngón độc lập.
4. TTS hỗ trợ kiểu đọc trong phạm vi Piper. TXT tối đa 600 ký tự. SRT tối đa 120 giây và 200 đoạn. Bản thu cần SRT khớp. Không có bộ chọn nhạc theo thể loại. Hiệu ứng chỉ có ở một số tiếp xúc xác định được mốc.
5. Các chương trình huấn luyện và đối chiếu trong `pilot/` tách khỏi phục vụ. Giữ trọng số mặc định cho tới khi ứng viên qua kiểm tra quỹ đạo, video đối chứng, nhận diện và đánh giá người xem. Chỉ số giảm nhiễu trên dữ liệu mô phỏng không chứng minh tay cầm trông tự nhiên hơn.
6. Bốn video tham chiếu [u_AhsSVMKOA](https://youtu.be/u_AhsSVMKOA), [Wlv3dnJi7wA](https://youtu.be/Wlv3dnJi7wA), [6CZzpgRGS0I](https://youtu.be/6CZzpgRGS0I) và [qzAWEtG8_Js](https://youtu.be/qzAWEtG8_Js) đều chưa đọc được nội dung trong phiên này. Cần MP4 có quyền truy cập để phân tích khung hình, động tác và âm thanh. Không dùng bốn video làm dữ liệu huấn luyện hay bằng chứng so sánh.
