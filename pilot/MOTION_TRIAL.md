# Linh Studio · Đối chiếu chuyển động áo đỏ

Bản thử cục bộ ngày 26/12/2026 trên Windows, từ `089ba2256e8a8cd533f079625cc01a6f4b45227d`. Mọi đầu ra nằm trong `output\pilot\shirt\compare-v2`. Không thay `draft` cũ, không xuất thư viện, không đẩy Git. Hai kết quả cần xem riêng.

1. Mở `comparison.mp4` để so A (legacy) với B (auto) trên đúng bốn đoạn đã duyệt. `scene-2-slow.mp4` chiếu riêng 4 giây ở tốc độ thường, sau đó 8 giây ở 0,5×, không tiếng. `auto\review.mp4` là bản dọc có tiếng. Hai thư mục `legacy` và `auto` đều có `review.mp4`, `review.srt`, `selection.json`, `checks.json`.
2. Mở `index.html` để xem các cặp Wan cũ và mới theo từng câu. Vị trí A/B ở đây được xáo riêng từng cặp. Xem tắt tiếng trước rồi bật tiếng. `candidates.json` chứa phép đo và tổ hợp gợi ý. Chưa ghép các lượt mới thành bản được duyệt. Không đánh dấu `reviewed` từ điểm hoặc phiếu.

## Bằng chứng và giới hạn

Bản `draft\review.mp4` khớp SHA-256 người dùng đã đo. Có AVI, JSON cấu hình và PNG gốc để đối chiếu trực tiếp. Không dùng phép suy ngược 65 khung từ MP4. Không tìm thấy tệp minh họa riêng `So_sanh_buoc_di_AB.mp4`. Bảng thử và danh sách chọn ban đầu ở ngoài Git, được đọc và kiểm tra tại chỗ. Các đầu vào của lần dựng này có SHA-256 như sau.

| Tệp | SHA-256 |
|---|---|
| draft/review.mp4 | `2eff576f63d8404ac07580321dd2a5ef25f2db400b716a97cfe1b7fb71e682c1` |
| trial.json | `77cb1655c99e406ffa633a192bc4b38cdc1324b1fcd7337543a9aeb7fa111469` |
| draft/selection.json | `61fb6fca1eda96ec7713765f08198351cefeec96a14161553c41b4cd2d4bb92e` |
| source.png | `dededfe7b9a4dfd548b9a91678121837c3403e99204b2c52058bf9f32fee1f46` |
| voice.wav | `ed5fa7e5ff60babe4d81beaf6b080312cf8404eb11d8052824244016bd9f116b` |
| voice.srt và bản sao đi kèm | `53e726a5d5d89a5ec706a240cd313cb8d4ad9005bf675e3b1f6c37c6e9497d6b` |
| legacy/review.mp4 | `20fe2906c33e89bf9a152f53698b0044e437fced1ccf791949c31e5869d29956` |
| auto/review.mp4 | `b1a72be393dcc92665024ba5ee8f6c80fc902b5e527b098003993c31c3944edf` |

### Vòng 1 · Chỉ đổi nhịp trên cùng nguồn

`pilot.draft.graph` cũ chỉ nội suy khi cắt bớt đuôi. Nguồn Wan 16 fps thiếu khung, cảnh đi dùng đủ 65 hình nên qua `fps=30:round=near` và cần giữ lại 55 hình để ra 120. Cả 55 vị trí gần trùng khớp lịch lặp. `quality.visual_check` thu nhỏ toàn khung, không phân biệt được nhịp lặp xen kẽ với đoạn tĩnh. Các mốc 103, 223 và 346 là kết quả lượng tử hóa tổng mẫu PCM, không được gắn vào mã dựng chung.

Đếm trên bản dọc giải mã bằng FFmpeg thành RGB24 180 × 320. Lấy x trong [18,162), y trong [32,236), Y bằng `(54R+183G+19B+128)//256` kiểu int32. Đếm cặp có trung bình trị tuyệt đối chênh Y dưới 0,40, bỏ qua cặp vượt điểm cắt. Không tính trên bản ghép hai bên.

| Cảnh | Khung đầu → cuối, bỏ cuối | AVI dùng / có | Gốc | Legacy dựng lại | Auto | Kết luận |
|---|---|---|---|---|---|---|
| Nhìn máy | 0 → 103 | 40/57 | 1/102 | 1/102 | 0/102 | Vẫn cắt đuôi nheo mắt |
| Đi | 103 → 223 | 65/65 | 55/119 | 55/119 | 0/119 | Đạt mục tiêu ≤27/119 về nhịp |
| Cận áo | 223 → 346 | 65/65 | 76/122 | 76/122 | 83/122 | Vải còn ít dịch chuyển |
| Câu hỏi | 346 → 454 | 57/57 | 63/107 | 64/107 | 68/107 | Nét mặt ở bản cũ còn giữ lâu |

- Tất cả cảnh Auto ở bản này dùng MCI. Dùng phép đo phân vị 90 chênh xám trên đoạn đã chọn, ngưỡng thử 0,65. Khi khung đã đủ, thiếu bộ lọc hoặc đoạn nguyên rất tĩnh, Auto có thể dùng fps. `--retime mci` báo lỗi nếu thiếu bộ lọc. Cấu hình và lý do mỗi cảnh được ghi trong `checks.json`. Có kiểm thử riêng cạnh bị che, chuyển động nhanh, đuôi đã loại, cảnh tĩnh và đủ khung. Tài liệu đã đối chiếu gồm [fps](https://ffmpeg.org/ffmpeg-filters.html#fps-1) và [minterpolate](https://ffmpeg.org/ffmpeg-filters.html#minterpolate) cùng trợ giúp bản cài trên máy.
- Xem các khung lấy mẫu tại cả hai tốc độ quanh 6,60–6,70 s. Bản cũ và bản mới đều còn mờ tay, mặt rồi nét trở lại. Trên AVI trước ghép, độ nét toàn cảnh giảm khoảng 6,579–6,702 s, nhảy từ 15,237 lên 21,745 ở khung nguồn 53. Đổi nhịp không phục hồi chi tiết thiếu từ nguồn. Chưa thấy viền kép mới rõ ở các mẫu đã xem. Chưa kiểm chứng toàn bộ chuyển động bằng người xem. Không có sửa vùng bằng cách pha lại khung gốc.
- Ở khung 103 và 223, ASS cũ còn dòng trước do mốc thoại 3,44 và 7,44 giây đến sau PTS khung mới. Bản Auto dùng mốc khung gần nhất theo PCM, làm tròn xuống phần trăm giây khi ghi ASS. Đã kiểm tra hình hiển thị ở hai điểm cắt. SRT giữ nguyên từng byte.
- H.264 dọc 720 × 1280, yuv420p BT.709, 30 fps, 454 khung trong 15,1333 giây. AAC 48 kHz trong 15,1200 giây. WAV 725.760 mẫu. Các bản đều bắt đầu từ PTS 0. Lệch thời lượng khoảng 13,33 ms, sai số cắt tối đa 13,33 ms. Tương quan chéo từng câu AAC so với PCM đạt cực đại ở 0 ms, hệ số từ 0,9973 đến 0,99998. Đỉnh âm thanh giải mã −1,5 dBFS. Đo đồng hồ và tín hiệu, chưa xác nhận khẩu hình. `starcheck --draft` nhận đủ năm cánh ở 454/454 khung Auto. Đây là phép đo hình in, không kiểm định khuôn mặt hay danh tính.
- Ghép và kiểm tra Legacy mất 17,621 giây, Auto 30,504 giây. Sau khi bỏ thao tác đặt lại PTS cuối bộ lọc để kiểm tra timestamp thật, lần chạy xác minh riêng mất 20,380 và 31,244 giây. Hai MP4 chạy lại khác hash. Số cặp gần trùng lần xác minh lần lượt [1,55,76,63] và [0,0,81,70]. Nhịp cảnh đi, các biên và thời lượng không đổi. Khi yêu cầu `direct`, kết quả vẫn là `voice-over` kèm cảnh báo. Chưa có backend nói trực tiếp đã xác minh cho gương mặt Wan. Không dùng bộ môi theo hình học Linh trên gương mặt này.

### Vòng 2 · Sinh chuyển động mới trên GPU

Máy thực tế dùng i5-12500H, 12 nhân/16 luồng, RAM 16.004 MiB, RTX 3050 Laptop 4.096 MiB. Windows, Python 3.13.3, Node v24.18.0, FFmpeg 8.1.1. Dùng lại bốn PNG đã duyệt và bản VieNeu Đoan Trang. Không sinh lại ảnh hoặc âm thanh. Wan2.2 TI2V 5B Q4_K_M qua sd-cli CUDA, UMT5 Q4_K_M và VAE Wan2.2. 384 × 672, 16 fps, Euler 20 bước, CFG 5, flow shift 3. Chạy tuần tự, 9 phút tối đa mỗi lần, `--max-vram 3.2` và `--max-ram 1.6` là tham số phần mềm. Quan sát GPU khoảng 2.341 MiB lúc lấy mẫu và có lúc 89 °C. Không đo đỉnh riêng từng tiến trình. Tổng phí API 0 USD, chưa tính điện. Không cài thêm model hoặc gửi dữ liệu ra ngoài.

Kế hoạch `takes\scene-*-*.json` lưu SHA ảnh, seed, prompt, lời loại trừ, thời điểm, khóa cache và SHA video. Tham số model chi tiết nằm trong `candidates.json` và `cache\<key>.json`. Dùng Piper cục bộ để ước lượng biên từ rồi DTW lên tín hiệu VieNeu. Độ tin cậy trung bình. Đỉnh dự kiến trên mốc tiếng của bốn cảnh là 2,05 / 5,63 / 9,63 / 13,43 s. Lần 2 cảnh toàn thân ước lượng 5,85 s. Dùng mục tiêu lần 1 chung khi so hai lượt để tránh thay thước đo. Wan chỉ nhận ảnh đầu và văn bản. Mốc là mục tiêu để xem lại, không khóa xương, mắt hay ngón tay.

Đã sinh sáu AVI mới, tổng cộng 1.694,86 giây trong các lệnh sinh, chưa tính chờ, đo và ghép. Kiểm tra lại cả sáu biên nhận bằng `_cached` với lệnh, mã ảnh, SHA video và PTS. Không phát sinh chi phí API. 14 ứng viên gồm bốn bản trước, bốn bản đã loại và sáu lượt mới. Bảng `pilot-cpu-1` có SHA-256 `169eee21535f1dcfe4e59e444f55c075f1a32c77e346300571576d14df65d8d3`. Các điểm dưới đây là điểm quy tắc, độ tin cậy diễn xuất thấp. Số khung đủ năm cánh lấy trên AVI mới trước chèn chữ.

| Cảnh | Seed cũ và điểm | Seed mới | Thời gian sinh (s) | Điểm mới | Năm cánh | Quan sát và quyết định |
|---|---|---|---:|---:|---|---|
| 1 | 6392 · 85,81 | 32633 | 253,56 | 93,36 | 57/57 | Cuối cảnh nghiêng đầu. Đỉnh hoạt động vùng ảnh 1,871 s gần mục tiêu hơn 1,376 s của bản cũ. Chưa thấy rõ liếc sao rồi nhìn lại. |
| 2 | 4836 · 80,53 | 32631 | 294,00 | 63,39 | 65/65 | Nhìn xuống, gần như không bước. Đổi vị trí tương đối hai gấu quần còn 1,18 px so với 38,84 px khi quy về ảnh cao 320 px. |
| 2 | 4836 · 80,53 | 32642 | 296,96 | 77,13 | 56/65 | Yêu cầu chuyển trọng tâm nhưng nhân vật khuỵu, nhòe mặt ở cuối. Tâm sao đi dọc 126,06 px. Cờ dịch dọc ở 6,640–6,825 s, còn cờ hình in đến 7,44 s. Tạm bỏ khỏi gợi ý, giữ để xem. |
| 3 | 3937 · 66,02 | 32632 | 292,69 | 64,66 | 65/65 | Ảnh đầu không có tay bên đường may. Đã yêu cầu dịch thân. Cảnh rất tĩnh, Auto chọn fps. |
| 3 | 3937 · 66,02 | 32643 | 307,74 | 65,66 | 65/65 | Nếp và vùng sáng đổi rõ hơn ở cạp, tâm sao dao động dọc 3,87 px so với 1,37 px bản cũ. Không thấy động tác xoay rõ hoặc chạm tay. |
| 4 | 6715 · 64,67 | 32634 | 249,91 | 89,87 | 57/57 | Có thay đổi nụ cười và hướng đầu. Đỉnh hoạt động 13,162 s. Chưa thấy rõ nhịp chờ câu trả lời. |

Tổ hợp điểm cao nhất là **32633 / 4836 / 3937 / 32634**. Vẫn `needs_review`. Bốn lượt cũ bị loại không có điểm. Mỗi lượt mới chưa được duyệt. Việc xem ảnh trích cách 8 khung không thay thế xem liên tục và đánh giá độc lập. Độ sáng vải sau căn theo sao ở cảnh 3 có phân vị 90 lần lượt 7,262 / 11,358 / 20,735 (cũ / mới 1 / mới 2). Ánh sáng và thay đổi góc cũng ảnh hưởng chỉ số. Chưa thể chứng minh độ mềm hay lực lên vải. Thay đổi cạp quần, bóng và phom giữa các ảnh đầu vẫn cần người xem kiểm tra. Không có bằng chứng cho thấy tay tương tác thật hơn. Cần giữ bản cũ đến khi người xem xác nhận cảnh thay thế.

## Học từ dữ liệu và quyết định xuất

Không có tệp mốc chuyển động người thật đủ quyền trong bộ thử, không có phiếu người xem hoặc nhóm phiên được khai báo. Đã chạy lệnh `train_ranker` trên dữ liệu thật. Kết quả `insufficient_labels`, 0/0/0 cặp cho train/validation/test, một bảng thiếu `group.json`. Điểm xếp hạng và lựa chọn tự động vẫn dùng quy tắc. Không dùng những lượt bị loại cũ làm phiếu giả. Không cập nhật Wan, FLUX, VieNeu hay trọng số môi. Các mô hình có sẵn chỉ chạy suy luận. Dữ liệu kiểm thử tổng hợp chỉ xác nhận chương trình tính được loss, phát hiện rò rỉ dữ liệu và giữ cách cũ khi không thắng.

- Chọn đoạn tự nhiên hơn trên `index.html`, hoặc chọn ngang nhau, cả hai chưa đạt hay bỏ qua. Nhấn **Lưu phiếu trên máy** và để tệp `*.ballot.json` cạnh `candidates.json` của đúng lần chấm. Mỗi người mở trang riêng, giữ một tệp cho mỗi lượt đánh giá. Mã phiếu ngẫu nhiên theo lần mở trang, không xác thực danh tính. Không tải lên máy chủ. Đổi bảng sẽ làm phiếu cũ không còn khớp.
- Để gom nhiều phiên, dùng mỗi thư mục con trực tiếp trong `DATASET` cho một bảng. Chỉ cần `candidates.json` nguyên bản, phiếu và `group.json`. Chia trước theo mã người trình bày và phiên quay. Ví dụ cấu trúc `{"subject":"p01","session":"s01","split":"train","rights":true}`. Chỉ xác nhận quyền khi thực sự có quyền. Cùng nhân vật phải dùng một mã ổn định. Không chia một nhân vật thành nhiều mã để lấp các tập còn thiếu. Không cần sao chép video hoặc giọng vào bộ huấn luyện.
- Chính sách thử nghiệm `MINIMUM` yêu cầu ít nhất 30/8/8 cặp phân biệt có quyết định, theo thứ tự train/validation/test. Đây là ngưỡng kỹ thuật khởi đầu, chưa được hiệu chuẩn thống kê. Ngay cả khi chấm hết bộ áo này vẫn thiếu cặp và các nhóm độc lập. Nhiều người chấm cùng một cặp chỉ giúp phân định đa số. Phiếu hòa, cả hai chưa đạt và đa số bất phân thắng bại không sinh nhãn thắng. Không cho dùng lại người/phiên, cùng AVI hoặc ảnh đầu ở nhiều tập. Không dùng tham chiếu của nhóm để dành làm kiểm thử để tính điểm dữ liệu học.
- Khi đủ dữ liệu, `fit` học hồi quy logistic trên hiệu đặc trưng hai clip, thử ba hệ số L2 bằng validation. Chỉ ghi ứng viên trọng số vào báo cáo **mới** nếu độ chính xác cao hơn quy tắc trên cả validation lẫn test. Trọng số không tự kích hoạt. Khi không tốt hơn thì giữ `keep_rules`. Thang điểm dựa vào độ ổn định nét, màu, thời điểm hoạt động vùng ảnh, dừng động tác, hình in (chỉ khi phù hợp) và khoảng tham chiếu nếu đủ mốc. Khả năng quan sát thiếu được ghi riêng. Không dùng điểm làm chứng nhận tự nhiên hoặc phê duyệt.
- `MOTION_REFS.md` mô tả tệp `*.motion.json` có quyền, mã ẩn danh, mốc 2D và PTS. Chưa có Face/Pose/Hand Landmarker trong môi trường Python đã dùng. Chưa tự tách mốc từ MP4, chưa xác nhận tay, danh tính, hướng nhìn 3D, độ sâu hay lực chạm. Không suy tốc độ từ ảnh xem trước, không tải phim, âm nhạc, khuôn mặt hoặc model. Nếu muốn chạm vải, cần ảnh cận mới có ngón cạnh đường may, kiểm tra và duyệt đúng hash rồi mới dùng cờ `hand_near_seam` trong bảng cảnh mới.

## Mã nguồn thay đổi

| Tệp trong pilot | Trách nhiệm |
|---|---|
| `offline.py` | `build` kiểm tra mô tả loại trừ và giới hạn bộ nhớ. `run` dùng khóa GPU chung, kiểm tra ảnh thật, thời gian và tái sử dụng cache. `verify_clip` đọc PTS và fps từ nguồn. |
| `draft.py` | `reviewed_inputs` kiểm tra bảng, hình, giọng, phần cắt và cảnh đã loại. `graph` áp dụng phương pháp theo cảnh trước scale/crop. `display_time` và `captions` căn ASS. `assemble` kiểm tra đầu ra, báo chế độ âm thanh thực, giữ tệp cũ. |
| `retime.py` | `inspect`, `activity`, `choose`, `plan`, `filter_chain`, `check_filters`, `metrics`. Trim trước đệm, đổi nhịp độc lập, kiểm tra PTS trước nối cảnh, kiểm tra lịch sau giải mã. |
| `directing.py` | `frames_for` chọn 4n+1 gần nhất trong 5–121, sai số tối đa 0,18 s. `_timing` và `_guide` đo PCM, cao độ, khoảng nghỉ, DTW. `_direction` và `plan` chọn hành động theo loại, góc, lời và trạng thái đầu/cuối. |
| `reshoot.py` | `attempt` giới hạn hai lượt mỗi cảnh đã duyệt, khóa và lưu biên nhận. `_cached` đối chiếu seed, lệnh, ảnh và mã video. Tiếp tục ở mức từng lượt đã hoàn tất. Lượt dở có thể phải chạy lại từ đầu. |
| `candidates.py` | `evaluate` xác minh cache và chấm toàn bộ lượt. `print_check` căn sao theo tâm, diện tích, màu và tỷ lệ với áo khi thấy mép. `_garment` đo gấu quần và độ đổi sáng vải đỏ. `_unexpected_drop` tạm chặn khi sao lệch dọc trên 8% khung ít nhất ba hình liên tiếp trong cảnh đứng. `image_metrics` đánh dấu thời gian lỗi. `rank_combinations` xét cả sai khác độ trôi màu giữa các cảnh liền nhau. |
| `motion_refs.py`, `MOTION_REFS.md` | `measure`, `load_references`, `match`, `compare` đo đặc trưng theo giây, bù nền nếu đủ điểm, chuẩn hóa theo cơ thể, lọc và tổng hợp phân vị. |
| `compare.py`, `review.py`, `ballot.py` | `compare` tạo video hai bên. `video_preview` hiển thị cảnh báo. CLI `--pairs` gọi `export_pairs`, `make_pair` tạo A/B riêng và trang chấm cục bộ. |
| `train_ranker.py` | `index`, `dataset`, `train`, `fit` kiểm tra quyền, tách tập, đối chiếu mã phiếu và huấn luyện có điều kiện. |
| `test_retime.py`, `test_candidates.py`, `test_directing.py`, `test_motion_refs.py`, `test_learning.py` | Kiểm thử lịch hình, luồng duyệt, ước lượng chuyển động, lỗi tệp, giới hạn lượt, phiếu và phân chia dữ liệu. |

Giữ `python ai.py` và các chế độ standard/enhanced/flow/demo độc lập. Không bật cinematic, không sửa API, upload, thư viện hoặc mô hình 2.5D. Kịch bản mới vẫn là thử nghiệm dòng lệnh bốn cảnh. Với sản phẩm khác, bỏ `--star`. Chưa thử Wan trên giày trong lượt này.

## Chạy lại trên PowerShell

Dùng Python của dự án và FFmpeg/ffprobe trong PATH. Giữ nguyên thư mục model và cache. Không cần API key. Các lệnh này dùng lại bộ ảnh đã duyệt. Chọn một thư mục mới cho mỗi bộ so sánh và đường dẫn báo cáo chưa tồn tại.

```powershell
Set-Location -LiteralPath 'D:\ATN\AI'
$shirt = 'output\pilot\shirt'
$out = "$shirt\compare-" + (Get-Date -Format yyyyMMdd-HHmmss)
python -B -m pilot.directing $shirt
python -B -m pilot.draft $shirt "$shirt\draft\selection.json" "$out\legacy" --retime legacy
python -B -m pilot.draft $shirt "$shirt\draft\selection.json" "$out\auto" --retime auto
python -B -m pilot.compare $shirt $out --scene 2
python -B -m pilot.starcheck $shirt "$out\auto" --draft
python -B -m pilot.candidates $shirt "$out\candidates.json" --star --retime auto
python -B -m pilot.review $shirt --pairs $out
Start-Process "$out\index.html"
python -B -m pilot.train_ranker $out "$out\training.json"
```

Các lệnh đã dùng để sinh lượt GPU, chạy tuần tự. Khi có đủ biên nhận hợp lệ, yêu cầu giống nhau dùng lại AVI. Không đổi seed để ép chạy vượt giới hạn. Thời gian chờ giữa các lượt đầu là 30 giây và giữa hai lượt bổ sung là 40 giây.

```powershell
foreach ($job in @(@(2,32631),@(3,32632),@(1,32633),@(4,32634))) {
    python -B -m pilot.reshoot $shirt --scene $job[0] --seed $job[1] --minutes 9
    if ($LASTEXITCODE) {throw 'Kiểm tra trạng thái lượt Wan'}
    if ($job[0] -ne 4) {Start-Sleep -Seconds 30}
}
foreach ($i in @(2,3)) {
    $key = (Get-Content -Raw -Encoding UTF8 "$shirt\compare-v2\takes\scene-$i-1.json" | ConvertFrom-Json).key
    $temp = nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -or [int]$temp -ge 80) {throw 'Tạm ngừng để GPU hạ nhiệt'}
    python -B -m pilot.reshoot $shirt --scene $i --seed (32640 + $i) --minutes 9 --retry-of $key
    if ($LASTEXITCODE) {throw 'Kiểm tra lượt bổ sung'}
    if ($i -eq 2) {Start-Sleep -Seconds 40}
}
```

Sau khi tắt máy, mở PowerShell lại ở thư mục dự án và kiểm tra trạng thái biên nhận trong `compare-v2\takes`. Chạy lại đúng lệnh của cảnh bị gián đoạn. Nếu một file đã có hash sai, dừng và xác minh lại, không tự duyệt hoặc xóa cache. Khi con người đã xem và duyệt bản thay thế, lập selection mới ngoài thư mục bản cũ. Giữ hash trial và audio, ghi đúng key, SHA-256 AVI, approved_frame, phần cắt, và chỉ xác nhận reviewed sau khi đã kiểm tra. Truyền đường dẫn mới làm đối số thứ hai của `pilot.draft`.

## Kiểm thử

```powershell
git status --short
git rev-parse HEAD
python -m unittest -v pilot.test_pilot pilot.test_draft
python -m unittest -v test_direction test_measure_motion
python -m pilot.offline --help
python -m pilot.draft --help
ffmpeg -hide_banner -h filter=minterpolate
ffmpeg -hide_banner -h filter=fps
python -B -m unittest discover
node --test --test-isolation=none test_upload.cjs
git diff --check
```

- Trước sửa, 108 kiểm thử Python và 20 kiểm thử Node đạt. Sau sửa, 141 kiểm thử Python đạt trong 64,825 giây, 20/20 Node đạt, không bỏ qua. Hai nhóm chạy riêng lần lượt đạt 12/12 và 13/13. Đã phân tích cú pháp 21 mô-đun Python trong pilot. `git diff --check` không báo lỗi, Git có cảnh báo LF/CRLF trên Windows.
- Các kiểm thử bao gồm upload, hủy/tiếp tục, đường dẫn và mã sai, file hỏng có chủ ý, cache, điều kiện thiếu GPU/model, gián đoạn và giới hạn lượt, khung thật qua FFmpeg, mốc bị mất, nền đổi nhưng mặt đứng, che hình in, toàn nhóm bị loại, tách người và phiên, phiếu trùng hoặc sai bảng. Kiểm thử tài nguyên có tiến trình giới hạn 25 MiB. Không làm đầy RAM hay VRAM máy. Thiếu bộ nhớ GPU trong kiểm thử dùng giả lập. Sáu lượt dựng Wan thực sự chạy GPU, chỉ để tạo hình.
- FFmpeg giải mã cả hai bản dọc, bản so sánh, bản chậm và sáu video A/B không lỗi. Mỗi cặp có hình H.264, tiếng AAC 48 kHz, lệch thời lượng hai luồng tối đa 20 ms. Bản chậm tắt âm thanh theo thiết kế. Edge chạy ẩn ngoại tuyến đã mở và phát cả sáu cặp, kiểm tra 1× và 0,5×, chặn phiếu trống, bố cục không tràn ở 375 / 768 / 1440 px. Không ghi phiếu người xem trong quá trình kiểm thử. Sau khi hoàn tất, NVIDIA báo GPU rảnh, 0 MiB dùng tại lần đo cuối.
- Chưa có đánh giá người thật, chưa học từ chuyển động người thật, chưa đo sai số khớp môi và chưa kiểm thử mất điện vật lý. Đây là thử nghiệm cục bộ với một sản phẩm. Không kết luận chất lượng diễn xuất chỉ từ số cặp gần trùng hoặc điểm xếp hạng.
