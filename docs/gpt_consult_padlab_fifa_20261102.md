# GPT Consult — padlab & config Videos/fifa → bot dev plan (2026-11-02)

Input: Sếp "phân tích chi tiết cấu hình C:/Users/atton/Videos/fifa và trao đổi với GPT đưa ra phương án tiếp tục phát triển bot"

PHÁN QUYẾT: NitroGen + PADLAB — GATE-C

Chọn overlay_extract trong NitroGen làm canonical. PADLAB là nguồn thuật toán và công cụ nghiên cứu, không duy trì hai pipeline production song song. Ưu tiên hợp nhất, kiểm chứng nhãn thực, rồi huấn luyện GRU-BC. Không yêu cầu Sếp chơi ngay và không sử dụng video chưa rõ quyền để train.

Đây là quyết định kiến trúc dựa trên baseline VERIFIED đã cung cấp, chưa phải kết quả kiểm toán trực tiếp mã nguồn.

1. Canonical pipeline: NitroGen/overlay_extract giữ vai trò duy nhất cho ingest → calibrate → extract → validate → export. PADLAB được giữ nguyên làm bản tham chiếu, không xóa ngay. Chỉ chuyển các thuật toán có giá trị và có kiểm thử sang NitroGen.

2. Tiêu chí lựa chọn: Chấm theo trọng số: độ chính xác nhãn/export 35%, khả năng kiểm thử 25%, maintainability 20%, Windows-native 10%, hiệu năng 10%. Tiêu chí bắt buộc: adapter xuất đúng schema NitroGen, giữ validity_mask, timestamp và provenance; không deadlock trên Windows; kết quả deterministic. 445 tests PASS là baseline toàn repo, chưa chứng minh riêng extractor chính xác.

3. Quyết định loại bỏ trùng lặp: Lập function inventory cho toàn bộ 19 module PADLAB và 5 module T-117. Mỗi chức năng có đúng một owner production. Migrate phần tốt hơn theo từng PR, chạy differential tests trên cùng fixture. Chỉ archive PADLAB sau khi đạt feature parity, không còn import/runtime phụ thuộc và toàn bộ regression PASS.

4. Trọng số nguồn huấn luyện: HUMAN recorder trực tiếp = 1.0. HUMAN tự quay overlay đã căn chỉnh = 0.7–0.9. Video handcam Group B được cấp phép và đã kiểm định = khởi điểm 0.3, tăng tối đa 0.5 sau ablation. Group A* chỉ calibration; Group C rejected. Group B chưa có quyền thì weight = 0, không được đưa vào training, kể cả self-supervised training.

5. Calibration trục và nút: overlay_profile.yaml phải khai báo controller type, button mapping, tọa độ overlay, chuẩn hóa LS/RS [-1,1], dấu X/Y, deadzone và timestamp offset. Kiểm chứng bằng fixture có nhãn thật: lên/xuống/trái/phải, bốn góc, neutral, LT/RT, LB/RB, D-pad, nút mặt. Không suy luận quy ước dấu trục từ một frame. FIFA18 và FC26 phải có profile riêng, không tự động dùng chung.

6. Validity mask bắt buộc ở cấp action, không dùng một mask chung cho frame. Với mỗi output j, lưu observed_mask[t,j], label[t,j], confidence[t,j], source_id và timestamp. Nút không quan sát được là UNKNOWN, không phải RELEASED (0). LB/RB, D-pad và trigger phải có mask riêng. Nút gameplay không có nhãn không được ép về 0.

7. Loss đề xuất:

𝐿
button
=
∑
𝑡
,
𝑗
𝑚
𝑡
𝑗
𝑐
𝑡
𝑗
𝑤
𝑗
 
B
C
E
W
i
t
h
L
o
g
i
t
s
(
𝑧
𝑡
𝑗
,
𝑦
𝑡
𝑗
)
∑
𝑡
,
𝑗
𝑚
𝑡
𝑗
𝑐
𝑡
𝑗
𝑤
𝑗
+
𝜖
L
button
	​

=
∑
t,j
	​

m
tj
	​

c
tj
	​

w
j
	​

+ϵ
∑
t,j
	​

m
tj
	​

c
tj
	​

w
j
	​

BCEWithLogits(z
tj
	​

,y
tj
	​

)
	​


Trong đó m là observed mask, c là độ tin cậy, w là trọng số class/action. Áp dụng thêm source weight ở mức sample. Stick dùng masked SmoothL1; trigger analog dùng loss riêng khi có nhãn liên tục. Tổng khởi điểm: L = L_button + 0.5 L_stick + 0.25 L_trigger. Chuẩn hóa từng head theo tổng mask hợp lệ; head không có quan sát đóng góp 0 loss.

8. Class imbalance: Không loại bỏ toàn bộ idle. Ban đầu đặt no-op weight = 0.35, action weight = 1.0; hành động hiếm được tăng trọng số tối đa 3× sau thống kê từ train split. Với button độc lập dùng BCE, không ép softmax trên toàn bộ nút. Chỉ tính no-op khi biết đầy đủ trạng thái các nút liên quan; không được gọi một frame là idle chỉ vì không phát hiện nút.

9. Handcam YouTube so với HUMAN recorder: Handcam chuyên nghiệp hữu ích để nghiên cứu chiến thuật và đánh giá thuật toán nhận diện, nhưng bị giới hạn bởi góc quay, che khuất, độ trễ và quyền dữ liệu. HUMAN recorder ghi trực tiếp input và frame timestamp đồng bộ, chất lượng nhãn vượt trội. OBS overlay 720p60 đủ làm nguồn bổ sung nếu chữ/nút rõ, nhưng không thể mặc định chính xác bằng recorder trực tiếp. Khi tự thu thập, ưu tiên recorder trực tiếp + video OBS đồng bộ, không chỉ OCR overlay.

10. Thứ tự công việc: (i) Hoàn thành T-118 masked-loss + schema contract; (ii) hợp nhất adapter PADLAB → NitroGen; (iii) calibration và differential tests; (iv) chạy GPU GRU baseline trên dữ liệu HUMAN hiện có; (v) thu thập thêm HUMAN pilot khi thuận tiện; (vi) train campaign với dữ liệu mới hợp lệ; (vii) đánh giá và promotion. Không cần đợi Sếp chơi để chạy baseline. Chỉ cho phép train sau khi schema/mask/split gate PASS.

11. GRU campaign: GRU-128×2, window 32, batch 32, AMP, clip 1.0, patience 5, tối đa 50 epochs, 3 seeds. So sánh với per-frame BC trên cùng tập dữ liệu có nhãn và cùng mask. Thử các tỷ lệ bổ sung overlay 0%, 10%, 25% theo số sample sau khi Group B được cấp phép; không để video overlay áp đảo HUMAN.

12. Hard blockers trước train: Mapping chưa xác thực; timestamp lệch quá 1 frame ở 60 fps (16,7 ms) đối với nguồn cần đồng bộ chính xác; mask UNKNOWN bị chuyển thành 0; train/validation leakage; export sai thứ tự action; stick/trigger sai scale hoặc chiều; không có provenance; label parser không phát hiện nút mà vẫn ghi negative. Video FPS biến thiên phải dùng PTS thực, không giả định mọi frame cách nhau 1/60s. Nếu không đo được đồng bộ, loại segment khỏi supervised train.

13. Định nghĩa hoàn thành: DATA_GATE PASS → TRAIN_GATE PASS → OFFLINE_EVAL PASS → CLOSED_LOOP PASS → PROMOTION_APPROVED. Switching và set-piece phải có test riêng, không được dùng button accuracy 0.93–0.94 làm bằng chứng model đá giỏi. Giữ policy_s3.pt và locked holdout bất biến. Nếu test thiếu nhãn, báo NOT_EVALUABLE, không báo PASS.

Lệnh giao Hermes
Viết

Hermes: Quyết định GATE-C đã chốt.

Lấy NitroGen/overlay_extract làm canonical. Kiểm toán PADLAB, hợp nhất thuật toán hữu ích bằng differential tests; không duy trì hai pipeline production. T-118 masked multi-head loss và schema validation là P0.

Sau DATA_GATE PASS, giao Devin chạy GRU baseline ngay bằng HUMAN data hiện có. Không chờ tôi chơi pilot. Video Group B chưa có quyền sử dụng để huấn luyện thì tuyệt đối không train; A* chỉ calibration, C loại bỏ.

Đánh giá công bằng GRU với per-frame BC, 3 seeds, giữ nguyên champion và locked holdout. Sau đó bổ sung dữ liệu hợp lệ theo các gap đã đo, tập trung switching, set-piece và closed-loop gameplay.

Hermes chủ động phân công, kiểm thử, phản biện và tiếp tục vòng lặp tới khi đạt release criteria. Mỗi vòng ghi rõ evidence, regression, blockers, next action. Không dừng sau báo cáo; chỉ hỏi tôi khi cần quyền sử dụng dữ liệu, thao tác trực tiếp của tôi hoặc phê duyệt promotion.

Không dùng accuracy trên dữ liệu idle để tuyên bố model hoàn chỉnh.

Một lưu ý quan trọng: Việc chuyển nút bấm từ video sang nhãn suy luận không biến chúng thành nhãn HUMAN ground truth. NitroGen phải phân biệt observed, inferred và unknown trong toàn bộ quá trình huấn luyện, nếu không model tổng hợp rất dễ học sai mà kết quả kiểm thử vẫn trông đẹp.
