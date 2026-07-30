# CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1. Kết luận

Đề tài xây dựng một pipeline phát hiện bạo lực trong video trên RWF-2000, với đóng góp chính là
**định lượng có kiểm soát** mức đóng góp của thông tin chuyển động so với baseline appearance-only
mean-pooling — thông qua một thiết kế two-stream nhẹ (dùng chung một backbone CNN đóng băng cho cả
ảnh gốc và ảnh biểu diễn chuyển động, thay vì hai backbone riêng như two-stream gốc), một ablation
study có hệ thống trên bốn trục (số frame, chiến lược tổng hợp, backbone, augmentation), và một bộ
phân tích chi phí tính toán (FPS, model size, bộ nhớ) — góc nhìn thường bị bỏ qua trong các công
trình chỉ tối ưu độ chính xác. `[CHỜ CHẠY THẬT — sau khi có Bảng 4.1–4.6, tóm tắt 3–4 câu về kết
quả cụ thể: baseline đạt X%, two-stream đạt Y%, so với 87,25% của Flow Gated Network; chiến lược
tổng hợp có học (BiLSTM) cải thiện Z điểm % so với mean-pooling, xác nhận giả thuyết lý thuyết ở
Chương 1 rằng mean-pooling bỏ lỡ thông tin thời gian.]`

Về mặt kỹ thuật, quá trình thực hiện đề tài đã sửa một số vấn đề phương pháp luận quan trọng phát
hiện trong quá trình review nội bộ trước khi có kết quả thực nghiệm: (1) sự không nhất quán giữa
cách huấn luyện (vector cấp-video, mean-pool) và cách suy luận (từng frame riêng lẻ) trong mã
nguồn ban đầu; (2) thiếu tập validation độc lập với tập test, có nguy cơ rò rỉ thông tin test vào
quá trình chọn mô hình; (3) thiếu đo lường train-vs-test để chẩn đoán overfitting. Việc phát hiện
và sửa các vấn đề này — trước khi diễn giải bất kỳ con số nào — bản thân là một phần của phương
pháp luận nghiên cứu nghiêm túc.

## 5.2. Hạn chế

Đề tài có các hạn chế sau, được nêu một cách trung thực (không phải "không có hạn chế đáng kể"):

1. **Chỉ phân loại cấp clip, chưa định vị thời gian/không gian:** hệ thống trả lời "video này có
   bạo lực hay không", không trả lời "bạo lực xảy ra ở giây thứ mấy, vùng nào trong khung hình".
   Đây là bài toán temporal/spatial action localization, khác về bản chất, đòi hỏi dataset có
   annotation chi tiết hơn (ví dụ XD-Violence, UCF-Crime).
2. **Optical flow cổ điển (Farnebäck) hạn chế:** rẻ và chạy được trên CPU, nhưng kém chính xác hơn
   optical flow học được (RAFT, PWC-Net) hoặc 3D-CNN học trực tiếp đặc trưng không gian-thời gian
   — đây là lý do khoảng cách với SOTA (CUE-Net, X3D fine-tuned đầy đủ) là có thể dự đoán được.
3. **Late fusion đơn giản (concatenation):** chưa thử các cơ chế fusion phức tạp hơn (attention
   giữa hai luồng, gating như trong Flow Gated Network gốc [1]).
4. **Khả năng tổng quát hóa xuyên bối cảnh chưa được kiểm chứng đầy đủ:** cross-dataset (mục
   4.3.6) chỉ kiểm tra một dataset khác (RLVS); chưa có dữ liệu camera giám sát Việt Nam để đánh
   giá độ lệch bối cảnh/văn hóa.
5. **Chưa xử lý luồng video liên tục (streaming):** pipeline xử lý clip đã cắt sẵn 5 giây, chưa có
   cơ chế sliding-window cho luồng camera thời gian thực.
6. **CAM là xấp xỉ, không phải Grad-CAM đầy đủ:** với Random Forest hoặc SVM kernel RBF, trọng số
   dùng cho CAM (`feature_importances_` hoặc xấp xỉ tuyến tính) không chính xác bằng trường hợp
   SVM kernel tuyến tính — cần nêu rõ giới hạn này khi diễn giải kết quả định tính (Chương 4, mục
   4.6).

## 5.3. Hướng phát triển

1. **Temporal action localization:** mở rộng sang XD-Violence/UCF-Crime để định vị chính xác thời
   điểm và (nếu có annotation) vùng không gian xảy ra hành vi bạo lực, thay vì chỉ phân loại clip.
2. **Fusion học được:** thay concatenation bằng cơ chế gating/attention có học giữa hai luồng
   appearance-motion, hoặc cross-attention kiểu Transformer.
3. **Optical flow học được:** thay Farnebäck bằng RAFT hoặc PWC-Net (đánh đổi: cần GPU, chi phí
   suy luận cao hơn — nên đo lại Bảng 4.7 nếu áp dụng).
4. **Zero-shot/few-shot bằng VLM:** khai thác CLIP hoặc các Vision-Language Model tương tự để giảm
   phụ thuộc dữ liệu gán nhãn, đặc biệt hữu ích khi mở rộng sang bối cảnh/loại hành vi mới.
5. **Dữ liệu camera giám sát Việt Nam:** thu thập (tuân thủ Nghị định 13/2023/NĐ-CP) một tập dữ
   liệu nhỏ để tinh chỉnh (fine-tune) và đánh giá độ lệch bối cảnh, thay vì chỉ dựa vào RWF-2000
   và RLVS (đều thu thập ngoài Việt Nam).
6. **Xử lý streaming thời gian thực:** thiết kế cơ chế sliding-window + cơ chế bộ nhớ đệm (buffer)
   cho luồng camera liên tục, cùng với chiến lược giảm tải tính toán (ví dụ chỉ chạy CNN đầy đủ
   khi một bộ phát hiện chuyển động nhẹ hơn kích hoạt).
