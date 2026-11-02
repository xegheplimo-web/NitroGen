# GPT Consult - IDM design on baseline d9b0b5b (2026-11-02, GIAI DOAN 2)

Input: Phase-1 baseline report (486 tests, CRG 1880n, security clean, coupling warnings) + 9 decision questions.\n
Tôi chốt hướng T-119: xây IDM chuyên suy luận thao tác tay cầm từ video FC Online, sử dụng lại encoder của NitroGen, kết hợp Temporal GRU/TCN. Không xây model 50M hoặc 1B cho IDM ở giai đoạn này.

Dựa trên baseline d9b0b5b với 486 unit test PASS, CRG 1.880 nodes và inference p50 1,61 ms, tôi đề xuất 14 quyết định kỹ thuật sau.

14 quyết định cho T-119 — Video-to-Controller IDM

1. Kiến trúc: Frozen Encoder + Temporal Head. Ưu tiên tái sử dụng ResNet-18 từ policy_s3.pt, tạo embedding hình ảnh kết hợp radar, rồi đưa chuỗi 8–16 timestep vào Temporal GRU hai lớp hoặc TCN. Không dùng CNN xử lý trực tiếp stack 33–60 frame RGB ngay từ đầu. Nếu embedding 538 chiều chưa được TorchScript expose, phải kiểm tra cách trích xuất mà không sửa checkpoint champion.

2. Kích thước IDM: khoảng 1–5 triệu tham số trainable cho temporal head và action heads. Encoder pretrained được đóng băng trong phiên bản đầu. Chỉ fine-tune encoder nếu kiểm thử chứng minh tính năng cần thiết bị mất trong embedding. Tổng số tham số tính cả encoder vẫn lớn hơn phần trainable.

3. Temporal window: 16 frame ở khoảng 10–15 Hz trước. Offline IDM có thể sử dụng ngữ cảnh trước và sau hành động để suy luận tốt hơn. Tuy nhiên, dữ liệu nút bấm gốc cần giữ timestamp ở 30–60 Hz khi nguồn hỗ trợ, tránh mất các lần nhấn ngắn. Không đưa future frames vào policy điều khiển thời gian thực.

4. Tách ba loại đầu ra: button multi-label, analog regression (LS_X, LS_Y, RS_X, RS_Y) và event classification (press/release, switch, pass, shot). Dùng masked loss riêng cho từng đầu ra. Không được biến trường không quan sát được thành giá trị 0 hoặc trạng thái không nhấn.

5. Không chấp nhận bộ gate 0,80 accuracy / 0,50 macro-F1 / 0,85 accepted precision làm tiêu chuẩn đưa pseudo-label vào training chính. Các ngưỡng này chỉ phù hợp làm mốc nghiên cứu ban đầu. Accuracy đặc biệt dễ bị thổi phồng bởi các nút hiếm khi được nhấn.

6. Gate khuyến nghị: macro-F1 ≥ 0,65 trên tập kiểm thử độc lập; precision của nhãn được chấp nhận ≥ 0,90, riêng các thao tác dễ gây sai lệch như đổi cầu thủ hướng tới ≥ 0,95. Với analog, mục tiêu MAE ≤ 0,10–0,12 trên nhãn chuẩn hóa. Đây là ngưỡng đề xuất, phải báo riêng từng action và độ bao phủ nhãn được chấp nhận. Chỉ sử dụng kb2 làm đánh giá nếu nhãn và controller mapping thực sự tương thích; không dùng holdout khóa để điều chỉnh threshold.

7. Bổ sung Selected-Player Indicator Extractor. Định dạng tốt nhất là bbox_xywh chuẩn hóa [0,1], center_xy, polygon tùy chọn, track_id, timestamp_ms, marker_type, confidence, visible và coordinate_space. Radar player marker phải có tọa độ riêng trong hệ radar, không trộn với tọa độ sân. Giữ lịch sử marker để nhận diện thay đổi cầu thủ đang điều khiển.

8. Phân biệt chuyển động tự động và thao tác người chơi: ưu tiên supervised classifier sử dụng selected-player marker, bóng, radar, vận tốc và chuyển trạng thái. Không lấy background subtraction làm phương pháp chính vì camera bóng đá liên tục pan/zoom. Cũng không khẳng định có thể xác định tuyệt đối ý định điều khiển chỉ từ hình ảnh; các trường hợp mơ hồ phải được abstain.

9. Đồng bộ thời gian: dùng PTS × time_base từ nguồn video làm trục thời gian chuẩn, sau đó hiệu chỉnh offset và drift giữa controller overlay, gameplay và dữ liệu đầu vào nếu đo được. Không dùng frame_index / nominal_fps làm timestamp duy nhất. Mỗi observation và action phải có validity mask độc lập, không chỉ mask khi có bounding box.

10. Pseudo-label weighting: giữ idm_inferred = 0.0 cho đến khi Gate IDM PASS. Sau đó thử 0,05 → 0,10 → tối đa 0,30 theo ablation trên validation thật. Không tự nâng lên 0,50. Trọng số phải kết hợp source reliability, confidence đã hiệu chuẩn và validity mask, tránh nhân trọng số hai lần làm méo loss. Chỉ chấp nhận tăng khi model thực sự cải thiện trên ground truth và holdout độc lập.

11. Rare-action handling: cho phép class-weight tối đa khoảng 3 lần làm điểm khởi đầu, nhưng không ép mọi hành động hiếm vào tập huấn luyện. Ưu tiên hard-example mining cho đổi cầu thủ, tranh bóng, set-piece và short button press. Kiểm tra precision/recall riêng; không dùng oversampling khiến cùng một video xuất hiện ở cả train và test.

12. Bảo vệ dataset khỏi model tự học sai: mọi pseudo-label phải lưu source_video_id, teacher_model_hash, confidence, label_mask, dataset_version và thời điểm tạo. Không đưa pseudo-label trở lại làm ground truth cho vòng IDM tiếp theo. Train/validation/test phải chia theo session hoặc video gốc, ngăn duplicate clip leakage. Đây là cơ chế bắt buộc để tránh vòng lặp tự củng cố lỗi.

13. Ngân sách RTX 3090 24GB: không chạy IDM training đồng thời với đợt GRU training chính ở phiên bản đầu. Khi IDM chạy riêng, đặt mục tiêu VRAM ≤ 18–20 GB, RAM hệ thống khoảng 24–32 GB và tối đa 4–8 CPU data workers tùy benchmark. Nếu GRU đang train, chỉ cho phép xử lý metadata hoặc trích xuất CPU nhẹ; không tranh GPU. Đây là giới hạn vận hành đề xuất, không phải số đo tiêu thụ thực tế.

14. Kiến trúc tích hợp và kiểm thử: IDM là offline teacher, không đưa trực tiếp vào play_bc_pad hoặc làm giảm loop 9,62 FPS hiện tại. T-119 phải có unit test, temporal alignment test, mask/loss test, dataset leakage test và integration test đọc dataset của NitroGen. Bổ sung smoke test cho entrypoint play_bc_pad vì đây là hub degree 240 chưa có unit test. Không cần xử lý 45 dead symbols legacy hoặc refactor các file 900 dòng trong cùng task, trừ khi có dependency trực tiếp.

Lộ trình triển khai tôi chốt

T-119A — Dataset Contract & Temporal Alignment

Xác minh dữ liệu thật, selected-player marker, PTS, mapping, validity mask và tập đánh giá độc lập.

T-119B — Frozen Encoder + Temporal IDM

Huấn luyện model nhỏ trước, dự đoán nút và analog với nhãn thật.

T-119C — Evaluation & Confidence Calibration

Kiểm tra từng hành động, độ chính xác, abstention và domain shift giữa các nguồn video.

T-119D — Pseudo-label Pilot

Chạy thử trên video cao thủ không có controller overlay, xuất nhãn vào khu vực cách ly.

T-119E — Policy Training Ablation

So sánh NitroGen train bằng ground truth với NitroGen train thêm pseudo-label. Chỉ nhận cải tiến nếu hiệu quả chơi và chỉ số kiểm thử tốt hơn.

Điểm quyết định

Tôi không khuyên cho IDM tự suy ra mọi nút bấm rồi đưa ngay vào train. Với video gameplay, một hành động quan sát được có thể do nhiều chuỗi phím khác nhau tạo ra. Đặc biệt, Right Stick, giữ Sprint, đổi cầu thủ và các tổ hợp phím rất dễ bị gán sai.

Đối với NitroGen, hướng có triển vọng tốt nhất là:

Dữ liệu tay cầm thật → học IDM → dự đoán có độ tin cậy → lọc pseudo-label → huấn luyện candidate → đánh giá độc lập.

Chốt GO cho T-119A và T-119B, nhưng NO-GO cho việc đưa pseudo-label vào huấn luyện policy chính cho đến khi T-119C vượt gate. Giữ nguyên champion và runtime hiện tại trong suốt quá trình nghiên cứu.
