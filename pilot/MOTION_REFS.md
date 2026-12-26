# Đo chuyển động tham chiếu cục bộ

Mỗi tệp `*.motion.json` mô tả **một đoạn liên tục**, có mốc 2D được gắn thủ công hoặc xuất từ bộ theo dõi ngoại tuyến có quyền dùng. Hãy lấy mốc trên hình gốc trước khi chèn phụ đề. Công cụ dùng NumPy, không tự phát hiện mốc từ MP4 và không huấn luyện model.

## Nhập dữ liệu

Chạy từ thư mục dự án. Chọn đường dẫn đầu ra chưa tồn tại. Thư mục tham chiếu phải nằm trên máy và chỉ gồm dữ liệu được phép xử lý.

```powershell
python -B -m pilot.motion_refs .\refs .\output\reference-bank.json
python -B -m unittest -v pilot.test_motion_refs
```

Lệnh đầu đọc các tệp khớp tên ngay dưới thư mục đã chọn. Mỗi đoạn cần `rights: true` khi có quyền dùng và `adult: true` khi đã xác nhận chủ thể là người trưởng thành. Người nhập chịu trách nhiệm xác minh quyền và chủ thể. Dùng mã ẩn danh cho `subject` và `session`, tối đa 48 ký tự chữ Latin không dấu, số, dấu gạch dưới và gạch ngang. Giữ mã nhất quán để chia nhóm trước khi tạo tập huấn luyện. Không đưa tên thật vào mã.

Mẫu cấu trúc rút gọn dưới đây chưa đủ dữ liệu để qua kiểm tra. Thay chuỗi băm bằng SHA-256 của video nguồn dưới dạng 64 ký tự hex viết thường. Có thể lấy mã bằng `(Get-FileHash -LiteralPath .\refs\take.mp4).Hash.ToLowerInvariant()`. Khi có trường tùy chọn `video`, bộ nhập yêu cầu tệp video nằm cùng thư mục và xác minh SHA-256. Khi chỉ có JSON, mã nguồn do người nhập khai báo và không được xác minh với tệp video. Trùng mã video và khoảng thời gian chỉ được đếm một lần.

```json
{
  "action": "glance", "framing": "medium",
  "subject": "p03", "session": "s02", "adult": true, "rights": true,
  "video": "take.mp4", "video_sha256": "<sha256>",
  "start": 1.0, "end": 3.0,
  "frames": [
    {"t": 1.0, "people": 1, "track": 1, "points": {
      "bg1": [10, 10, 0.95], "bg2": [168, 14, 0.98], "bg3": [15, 220, 0.98],
      "left_eye": [75, 48, 0.97], "right_eye": [105, 48, 0.98],
      "iris": [90, 48, 0.94], "nose": [90, 60, 0.98]
    }}
  ]
}
```

## Thời gian và lọc dữ liệu

- Dùng giây theo PTS tuyệt đối cho `start`, `end`, `t`, `touch` và `release`. Mỗi khung trong [start, end) cần một dòng mốc, kể cả khung bị mất dấu. Không đổi sang chỉ số khung. Cần 6–5.000 khung, dài 0,25–60 giây, tệp tối đa 8 MiB. Bỏ đoạn khi PTS không tăng, khoảng cách vượt 0,2 giây hoặc quá 2,5 lần trung vị.
- Ghi `cut`, `filtered`, `blurred` là true ở khung gặp cắt cảnh, bộ lọc làm méo hoặc mờ nặng. Ghi số người và mã theo dõi trong từng khung. Đoạn bị loại khi có một trong các dấu hiệu trên, nhiều người hoặc thay đổi mã. Nếu bỏ trống, người nhập phải tự rà soát các lỗi này. Công cụ không tự nhận dạng khuôn mặt.
- Mỗi điểm dùng [x, y, độ tin cậy] theo pixel cùng tỷ lệ, gốc trái trên, y tăng xuống dưới. Độ tin cậy 0–1. Điểm dưới 0,65 được xem là mất. Chấp nhận khi có ít nhất 80% mẫu, đủ hai đầu và mỗi khoảng thiếu chỉ một khung, hai mốc kề cách nhau tối đa 135 ms. Nội suy tuyến tính chỉ để đo, đánh dấu `filled_*` kèm chỉ số khung tính từ 0.
- `bg1` đến `bg5` là các điểm nền cố định, phân bố rộng. Bù tịnh tiến bằng trung vị khi có ít nhất ba điểm thống nhất trong 2 px, cách nhau tối thiểu 20 px theo một chiều. Ghi `unknown_camera` và bỏ đo chuyển động tuyệt đối khi không đủ. Phép bù này không mô hình hóa zoom, quay hay thị sai.
- `framing` nhận `medium`, `full`, `close-up`, `detail`, `low`, `low side`. Chọn cùng góc với ứng viên cần so sánh.

## Các nhóm động tác

| action | Các điểm và thời điểm cần có | Ý nghĩa |
| --- | --- | --- |
| camera, glance | left_eye, right_eye, nose. Với glance thêm iris | Mắt trái và phải theo thứ tự từ trái sang phải trên ảnh, tâm hốc mắt ổn định. iris là trung điểm hai đồng tử. Dùng khoảng cách mắt và hướng trục nối hai mắt để ước lượng chuyển hướng và hạ cằm. |
| question | Các điểm của camera, thêm lip, mouth_left, mouth_right | Tâm môi so với hai khóe để đo biên độ nụ cười, thời gian hình thành và thả. Thêm iris để xét hướng nhìn. |
| step | left_shoulder, right_shoulder, left_hip, right_hip, left_wrist, right_wrist, left_ankle, right_ankle | Nhất quán theo bên cơ thể. Dùng chiều dài thân để đo độ trễ chuyển động và tương quan ngang tay đối chân. Bước thẳng vào máy có thể thiếu tín hiệu ngang. |
| fabric, detail | fold, các điểm nền, left_shoulder và right_shoulder hoặc palm_left và palm_right | Chọn một nếp vải, hai vai hoặc hai cạnh lòng bàn tay để chuẩn hóa. Đo thay đổi vị trí trong ảnh. |
| fabric có chạm | Như trên, thêm finger, seam và các mốc touch, release theo giây ở cấp đoạn | finger là điểm tiếp xúc đầu ngón, seam là điểm vật liệu tương ứng. Đo giảm tốc trước chạm và trượt trong khi giữ. Thêm cloth_anchor gần nếp vải nhưng ngoài vùng nhăn để đo độ trễ nếp vải trở lại. |

Dùng kết hợp các điểm nếu cần đo độ trễ mắt → đầu → tay trong cùng đoạn. Thời điểm khởi động là khi hai mẫu liên tiếp vượt 25% biên độ bách phân vị 95, với biên độ nhỏ hơn 0,01 đơn vị chuẩn hóa thì bỏ qua. Tốc độ và gia tốc tính bằng sai phân theo giây. Các ngưỡng là quy tắc kỹ thuật. Đường nhìn, tiếp xúc, trượt hoặc phản ứng vải trong ảnh không chứng minh được hướng nhìn 3D, lực chạm hay quan hệ nhân quả.

## Đối chiếu và giới hạn

Đầu ra gồm `samples`, `groups`, `rejected`. Mỗi nhóm có số đoạn, số người, trung vị, phân vị 10 và 90, khoảng tứ phân vị và tỷ lệ quan sát được. Tệp kết quả không chứa khung hình, điểm thô, bản thu, băm video hay đường dẫn. Giữ JSON đầu vào trong thư mục riêng và không đẩy lên Git.

Nếu có dữ liệu ứng viên, đặt `<key>.motion.json` riêng trong thư mục mốc ứng viên, cùng lược đồ và băm của AVI gốc. Hàm `measure_file(path, video_sha256=...)` dùng mã băm để kiểm tra đúng AVI. Không đưa các ứng viên AI vào nhóm người thật. `match()` chọn cùng hành động và góc máy, thời lượng lệch tối đa 25%, có thể tách nhóm chạm và không chạm. `compare()` chỉ tính các đặc trưng cùng nhóm được đo ở ít nhất ba đoạn từ hai chủ thể và có khoảng phân vị khác không. Ngoài khoảng 10–90, điểm giảm theo khoảng cách chuẩn hóa bằng độ rộng khoảng phân vị. Thiếu bằng chứng trả về `score=None`. Điểm chỉ hỗ trợ người chọn cảnh, không chứng nhận chuyển động giống người thật. Các kiểm thử dùng mốc tổng hợp.
