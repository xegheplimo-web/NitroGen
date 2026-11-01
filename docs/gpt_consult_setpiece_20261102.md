# GPT Consult — Set-Piece & Attacking Skills (2026-11-02)

Input: Sếp "ném biên/sút phạt góc, đá phạt chưa đá toàn để hết thời gian tự sút; triển khai huấn luyện thêm phối hợp tấn công và sút; tham khảo GPT"

NitroGen — Set-Piece & Attacking Skills Review

Phán quyết: CONDITIONAL GO — triển khai deterministic rule layer trước, sau đó mới huấn luyện Temporal GRU-BC. Giữ policy_s3.pt và các training gate hiện tại.

Phạm vi bắt buộc: Chỉ điều khiển Open Soccer cục bộ. FC Online tiếp tục ở chế độ quan sát, không gửi input hoặc can thiệp anti-cheat.

1. Chiến thuật set-piece

1. Kiến trúc: Tạo SetPieceController độc lập, ưu tiên xử lý khi nhận diện chắc chắn set-piece; FSM DETECT → PLAN → EXECUTE → VERIFY → COOLDOWN → IN_MATCH. Không sửa trọng số champion.

2. THROW_IN — Ném biên: Tìm đồng đội ở hướng vào trung tâm sân, ưu tiên khoảng cách chuyền ngắn và ít đối thủ áp sát; dùng SOUTH=A nếu đã xác minh là pass trong ngữ cảnh này. Không mặc định B hoặc giữ Y để ném xa.

3. CORNER — Phạt góc: Mặc định short corner đến đồng đội an toàn. Chỉ cross vào box nếu có mục tiêu nhận bóng, khoảng trống và mapping cross đã được kiểm chứng; bỏ trigger cố định sau 2–4 giây vì thời gian không chứng minh cơ hội chuyền tốt.

4. FREE_KICK — Đá phạt: Trong khoảng 22m, chỉ chọn sút trực tiếp nếu xác định được vị trí khung thành, góc sút và hướng bóng đáng tin cậy; nếu không thì short pass. Khoảng cách 22m là heuristic thử nghiệm, không phải threshold đã tối ưu.

2. Phase detection

5. Radar hiện tại chưa đủ để phân biệt chắc chắn THROW_IN / CORNER / FREE_KICK: cần bổ sung ball_on_touchline, ball_near_corner, ball_stationary, pitch_geometry_confidence, player_formation và phase_duration_ms.

6. Kết hợp radar + UI cues: nhận diện overlay đá phạt/ném biên/phạt góc, camera framing và trạng thái bóng; yêu cầu ít nhất hai tín hiệu độc lập, ổn định qua nhiều frame. Camera sweep chỉ là bằng chứng phụ, không dùng riêng để quyết định.

7. Phase safety: có phase_confidence, phase_source, phase_timeout, action_already_fired; khi confidence thấp hoặc radar mất thì không gửi thao tác. Bắt buộc debounce để tránh lặp pass/shoot nhiều lần.

3. Phối hợp tấn công và sút

8. AttackingPlanner: phân vùng sân BUILD_UP → MIDFIELD → FINAL_THIRD → BOX; đánh giá các đường chuyền theo khoảng trống, hướng tấn công, khoảng cách đối thủ và khả năng giữ bóng. Không chuyền xuyên đối thủ chỉ vì khoảng cách đến khung thành ngắn.

9. Wing attack: khi có khoảng trống bên cánh, chọn PASS → RUN → CROSS hoặc phối hợp 1–2 nếu mapping và trạng thái cầu thủ hỗ trợ. Sau mỗi action phải xác nhận possession trước khi thực hiện action tiếp theo.

10. ShootingController: EAST=B là shoot theo mapping hiện có; không hard-code hold 0.8–1.2s. Trước tiên hiệu chuẩn quan hệ hold_ms → shot_power/accuracy trên Open Soccer với các mức thử có kiểm soát, rồi mới chọn lực sút theo góc và khoảng cách.

4. Human demonstrations và active learning

11. Ngân sách dữ liệu ban đầu đề xuất: 30–50 HUMAN events mỗi loại THROW_IN / CORNER / FREE_KICK, đồng thời ghi cả tình huống thành công và thất bại. Đây là mục tiêu thu thập để bắt đầu kiểm chứng, không bảo đảm model đạt chất lượng tốt; mỗi kiểu sút/phối hợp khác nhau cần đủ ví dụ riêng.

12. Mini-DAgger: ưu tiên thu human correction ở corner khó, free kick nhiều góc và throw-in bị pressing. Ghi pre_state, human_action, duration, outcome, phase_label, confidence, session_id; bot-generated actions chỉ được dùng làm dữ liệu chẩn đoán, không làm ground truth.

5. Curriculum cho T-110

13. Train set-piece theo episode độc lập: cắt chuỗi từ trước phase vài giây đến khi trở lại IN_MATCH; train GRU trên human-approved sequences, reset hidden state theo episode, stratified sampling theo loại phase và không trộn frame từ cùng trận qua train/validation.

14. Tránh conflict policy: dùng hierarchical gating — SetPieceController chỉ sở hữu input trong phase đã xác minh, GRU-BC điều khiển gameplay bình thường, và COOLDOWN + verified phase exit trước khi chuyển quyền trở lại. Các auxiliary heads như phase_type hoặc skill_intent phải có label đáng tin cậy.

6. Failure handling và acceptance

15. Không có blind backup action. Nếu phase detector không chắc chắn, chuyển UNKNOWN_SET_PIECE, lưu screenshot/log và gửi OWNER_NOTIFICATION; có thể dùng fallback pass đã được phê duyệt chỉ khi phase và tác dụng phím được xác minh. Timeout không được tự động bấm B/START
