# GPT Consult — Plan to COMPLETE model (2026-11-02)

Input: Sếp "trao đổi với ChatGPT, tự quyết, làm liên tục đến khi ra model hoàn chỉnh"

PHÁN QUYẾT: Chọn (a) — huấn luyện GRU-BC NGAY, đồng thời thu thập HUMAN pilot. Không chờ thêm dữ liệu mới bắt đầu. Tuy nhiên, model chưa được coi là hoàn chỉnh nếu thiếu bằng chứng về chuyển cầu thủ, xử lý tình huống cố định và thi đấu thực tế.

Chỉ thị Hermes — NitroGen GATE-B → Model hoàn chỉnh

1. Thứ tự thực hiện: T-116 profiler + recorder → kiểm tra dữ liệu → T-110 GRU-BC → so sánh offline → bổ sung HUMAN pilot → T-113 chọn cầu thủ → set-piece → đánh giá closed-loop → promotion. Devin thực thi, Hermes giám sát liên tục.

2. Train ngay: Dùng session1 để train, kb2 để validation theo phân vùng hiện có. Nếu gộp session1+kb2, bắt buộc tạo validation mới độc lập theo đoạn thời gian, có khoảng cách chống overlap. Session2 tuyệt đối giữ locked.

3. Rủi ro phương án (a): Model có thể học điều khiển cơ bản tốt hơn nhưng vẫn không biết chuyển cầu thủ vì dữ liệu hiện có không ghi nhận LB. Không có nhãn hành động thì GRU không tự học được kỹ năng đó một cách đáng tin cậy.

4. Kiến trúc mặc định: GRU 2 lớp × 128 hidden units, window 32 frame; thử window 16 như ablation. Batch 32, AMP, gradient clipping 1.0, early stopping patience 5, tối đa 50 epochs. Không mở rộng sang Transformer lớn lúc này.

5. Seeds: Chạy 3 seeds cố định (42, 123, 2026). Đủ để sàng lọc ban đầu, chưa đủ khẳng định ưu thế nhỏ có ý nghĩa thống kê. Nếu chênh lệch dưới 2 điểm phần trăm ở metric chính, ưu tiên kiểm định trên dữ liệu độc lập bổ sung.

6. No-op chiếm 60%: Giữ nguyên toàn bộ dữ liệu gốc, validation và holdout. Khi train, đặt loss weight no-op = 0.35, hành động thường = 1.0. Có thể lấy mẫu tăng cường các window chứa hành động hiếm, tối đa 2×, không phá thứ tự thời gian.

7. Skill balancing: Ưu tiên các tình huống chuyển cầu thủ, phòng ngự, chuyền, sút, tạt và set-piece. Chỉ dùng skill_tag làm input khi tag đó thật sự có thể xác định tại inference; không đưa nhãn tương lai vào model.

8. Loss: Với các button độc lập, dùng BCEWithLogits; nhóm hành động loại trừ nhau mới dùng CE. Analog stick sử dụng SmoothL1, tổng L = 1.0 L_button + 0.5 L_stick. Chỉ thêm trigger loss khi dữ liệu và output head thực sự hỗ trợ. Kiểm toán head hiện có trước khi sửa.

9. So sánh công bằng: Per-frame BC và GRU dùng cùng train/validation, preprocessing, action mapping và evaluation script. Đo button accuracy, macro-F1, event precision/recall, exact action match, stick MAE và teacher-forced sequence metrics. Chọn candidate trước khi mở holdout.

10. Ngưỡng chất lượng offline đề xuất: Button accuracy ≥94%, macro-F1 trên các action có đủ mẫu ≥0.75, stick MAE ≤0.15 trên thang [-1,1] khi có điều khiển, và không suy giảm quá 2 điểm phần trăm trên bất kỳ kỹ năng quan trọng nào đủ mẫu so với champion.

11. Switching gate: Thu thập tối thiểu 50 sự kiện chuyển cầu thủ có nhãn HUMAN độc lập để đánh giá. Yêu cầu event recall ≥85%, precision ≥90%, latency p95 ≤350 ms trong những tình huống cần chuyển. Khi dữ liệu bằng 0, trạng thái phải là NOT EVALUABLE, không được PASS.

12. Set-piece: Chưa cần huấn luyện model riêng. Dùng FSM/rule layer có kiểm tra trạng thái để xử lý ném biên, phạt góc, đá phạt và penalty. GRU được học set-piece khi có demonstration đủ tốt. Mục tiêu ≥90% xử lý thành công trên tối thiểu 20 tình huống độc lập mỗi loại.

13. Điều kiện gọi là “model hoàn chỉnh v1”: Đạt ngưỡng offline, đủ mẫu cho từng kỹ năng bắt buộc, switching và set-piece PASS; hoàn thành ≥9/10 trận thử nghiệm closed-loop hợp lệ, không kẹt trạng thái hoặc điều khiển sai kéo dài. FPS loop mục tiêu ≥12 ổn định. Đây là release criteria đề xuất, không phải kết quả đã đạt.

14. Holdout và promotion: Chỉ đánh giá locked session2 một lần sau khi chốt candidate và protocol, đồng thời đối chiếu champion. Nếu thiếu sự kiện cần đánh giá, thu thập test set mới thay vì mở holdout nhiều lần. Không thay policy_s3.pt khi chưa qua gate và chưa có phê duyệt promotion.

15. Quyền tự chủ: Hermes được tự quyết kiến trúc, lịch train, ablation, benchmark và giao Devin liên tục. Chỉ yêu cầu Sếp khi cần trực tiếp chơi pilot, cấp quyền sử dụng video hoặc phê duyệt thay champion/triển khai. Không dùng broadcast chưa rõ quyền; không can thiệp game memory hay vượt anti-cheat. Mỗi vòng phải ghi evidence, kết luận và tự chuyển nhiệm vụ tiếp theo, không dừng chỉ để báo cáo.

Lệnh chốt: T-116 → TRAIN GRU NGAY → PILOT SONG SONG → EVALUATE → FIX GAPS → RELEASE GATE.

Mục tiêu không phải đạt accuracy ảo do no-op, mà là AI biết chọn đúng hành động, đúng cầu thủ, đúng thời điểm và hoàn thành trận đấu ổn định.
