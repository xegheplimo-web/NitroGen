# GPT Consult — Training Architecture / GRU-BC pipeline (2026-11-01)

Input: Sếp "tham khảo GPT xem có cách nào huấn luyện tốt hơn hoặc nhanh hơn hoặc thêm công nghệ gì vào không?"

NitroGen — Training Architecture Decision / T-109–T-114

Phán quyết: GO cho Temporal GRU-BC + Human Correction + Predictive Interception. Giữ nguyên policy_s3.pt, không RL, không dùng bot self-play làm ground truth và không đụng holdout/eval để tuning.

1. Huấn luyện nhanh hơn trên RTX 3090

1. YES — precompute và cache features. Cache radar features và encoder embeddings từ HUMAN sessions đủ quyền train; lưu session_id, timestamp, feature_schema_hash, encoder_hash, normalizer_version và source_sha256. Bot rounds ~35.000 frames chỉ được cache riêng để phân tích lỗi/uncertainty, không đưa vào BC training.

2. Freeze visual encoder → train GRU head riêng. Precompute embedding không làm mất khả năng học temporal dependencies; GRU vẫn học trên sequence embedding liên tiếp. Đề xuất GRU(hidden=128, layers=2), window 16–32 frames, masked loss và truncated BPTT; không nối sequence qua ranh giới session.

3. Training budget: thử 20–40 epochs, hard cap 50, early_stopping_patience=5, batch 32–64 sequences, AMP FP16, gradient clipping 1.0 và 3 seeds cố định. Với khoảng 8GB VRAM trống, ưu tiên head-only training; không cấp toàn bộ VRAM hay làm gián đoạn champion inference. Epoch là ngân sách thử nghiệm, không phải số đảm bảo hội tụ.

4. Không bỏ radar features tùy tiện. Chạy ablation trên train-validation hợp lệ để xác định feature dư thừa; normalize chỉ bằng training statistics. Nếu thay đổi encoder hoặc preprocessing thì invalidate cache, không tái sử dụng embedding cũ.

2. Ba HUMAN sessions đã đủ chưa?

5. Đủ để kiểm chứng pipeline GRU-BC, chưa đủ cơ sở để khẳng định candidate cạnh tranh. Nếu một trong ba session là locked holdout, không được dùng session đó để train hoặc early stopping. Nên thu thêm khoảng 5–8 HUMAN sessions đa dạng, ưu tiên tình huống chuyển cầu thủ, phòng ngự và kiểm soát bóng thay vì chỉ tăng số frame tương tự.

6. YES — active learning, nhưng human-in-the-loop thật. Dùng bot rounds chọn các đoạn uncertainty cao, switch thất bại hoặc interception sai → hiển thị HUD → người chơi thực hiện/correct và ghi action thực. Radar + action history có thể tự gợi ý nhãn, nhưng nhãn suy luận không được đổi thành HUMAN ground truth. Đây là cách thu data tập trung vào lỗi distribution shift, đúng tinh thần DAgger. 
Proceedings of Machine Learning Research

3. Công nghệ nào đáng triển khai trong hai tuần?

Impact/Effort là đánh giá kiến trúc, chưa phải kết quả benchmark NitroGen.

Công nghệ

	

Impact

	

Effort

	

Quyết định




Temporal GRU-BC

	

Cao

	

Thấp–TB

	

P0




DAgger-style Human Correction

	

Rất cao

	

Trung bình

	

P0




Predictive Interception

	

Rất cao

	

Trung bình

	

P0




Curriculum theo skill/session

	

Cao

	

Thấp

	

P1




Switch-head distillation

	

Trung bình

	

Thấp–TB

	

P1




Potential-based auxiliary targets

	

Chưa rõ

	

Trung bình

	

P2

7. Top 1 — T-109 → T-110: xây HUMAN dataset QA, temporal feature cache, GRU candidate và action-duration labels; theo dõi action F1, switch recall, hold MAE, calibration và performance theo từng session.

8. Top 2 — T-114: làm mini-DAgger với HUD hiển thị trạng thái/radar, confidence và thao tác bot dự kiến; cho người thật takeover để sinh demonstration. Chỉ can thiệp Open Soccer cục bộ, tách nguồn human_correction khỏi bot_observation.

9. Top 3 — T-113: triển khai predictive interception bằng velocity 2D, projected ball trajectory, candidate player reach-time và confidence gate. Bắt đầu với thuật toán hình học deterministic; chỉ học mô hình supervised khi có nhãn HUMAN đủ tốt.

10. Curriculum: train theo nhóm move → switch → defend → intercept → pass và tăng độ phức tạp tình huống, không chỉ tăng session length. Dùng balanced sampling cho sự kiện switch hiếm, nhưng giữ nguyên phân phối tự nhiên trong evaluation.

4. Có cần công nghệ mới phức tạp?

11. CQL và Dreamer-style RL: REJECT. CQL là offline reinforcement learning, còn Dreamer dùng world model kết hợp cải thiện policy qua RL; cả hai không phù hợp ràng buộc đã khóa. Một forward predictor nhỏ học supervised có thể hữu ích cho interception, nhưng không cần xây Dreamer. 
NIPS Papers
+1

12. APPROVE thử binary switch head, nếu “Cold-Switch” nghĩa là switch_now vs keep_player. Có thể dùng chung temporal representation, nhãn HUMAN switch đã xác thực, class-balanced loss và confidence calibration; không distill từ dự đoán sai của champion rồi gọi đó là ground truth.

13. Multi-task heads: CONDITIONAL. action, switch_intent, skill_type có thể chia sẻ GRU backbone; outcome chỉ là diagnostic/auxiliary target khi được gắn nhãn đáng tin cậy. Không dùng potential-based reward shaping vì đó là khái niệm RL; nếu cần, dùng supervised auxiliary distance/time-to-interception target. 
Andrew Ng

5. Gate promotion s4 — Thiết kế kiểm chứng

14. Offline candidate gate: frozen train manifest, episode-level split, 3 seeds, early stopping trên validation thuộc nguồn được phép; chọn một candidate duy nhất trước final eval. Không chỉnh hyperparameters theo locked holdout, không lặp nhiều lần trên eval rồi chọn bản tốt nhất.

15. Match-level promotion gate đề xuất: sau smoke test tối đa 6 cặp, đánh giá 30 matched pairs (60 matches) với champion/candidate cùng opponent, điều kiện trận và side cân bằng; khóa kế hoạch trước khi chạy. Primary metric là paired score_differential: yêu cầu lower bound 95% paired-bootstrap CI > 0, không suy giảm đáng kể switch_success_proxy, G1/G2 hợp lệ và không có critical actuator failures. Nếu mẫu không đủ sức phân biệt → INCONCLUSIVE, không tự mở rộng; chỉ Sếp approve s4.

Chốt thứ tự thực hiện
GO

T-109: HUMAN QA + deterministic feature cache

GO

T-110: GRU-BC candidate, tối đa 50 epochs/seed

GO

T-114: Targeted Human Correction collection

GO

T-113: Predictive Interception deterministic baseline

HOLD

Promotion s4: Chờ independent evaluation và owner approval

Quyết định quan trọng nhất: Đừng tiêu tốn RTX 3090 để train hàng trăm epoch trên ba session có độ đa dạng thấp. Giá trị lớn nhất nằm ở thu HUMAN corrections đúng các tình huống bot yếu, sau đó học temporal policy nhỏ và kiểm chứng bằng trận đấu độc lập.
