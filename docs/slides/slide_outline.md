# Slide Outline — Phát hiện Bạo lực trong Video

22 slide chính (≈18–20 phút, ~50–55s/slide) + 8 slide backup cho phần hỏi-đáp. Nguyên tắc: ≤6 dòng
chữ/slide, font ≥24pt, mỗi slide có ít nhất 1 yếu tố hình ảnh, không copy nguyên văn báo cáo.

---

### Slide 1 — Bìa
**Nội dung:** Tên đề tài (VN + EN), môn học, GVHD, nhóm, thành viên, ngày bảo vệ.
**Hình:** Logo trường/khoa.
**Câu nói:** "Kính chào Hội đồng, em xin trình bày đề tài Phát hiện bạo lực trong video sử dụng
trích xuất đặc trưng CNN kết hợp dòng chuyển động và học máy."

### Slide 2 — Vấn đề & Động lực
**Nội dung:** 3 gạch đầu dòng — số lượng camera giám sát tăng nhanh; giới hạn giám sát thủ công;
nhu cầu cảnh báo sớm hành vi bạo lực.
**Hình:** 1 ảnh camera giám sát + icon cảnh báo.
**Câu nói:** "Với hàng nghìn camera giám sát tại trường học, bệnh viện, khu dân cư, con người
không thể theo dõi liên tục — đây là động lực cho bài toán tự động phát hiện bạo lực."

### Slide 3 — Bài toán & Thách thức
**Nội dung:** Định nghĩa binary classification (Violence/Non-Violence); 3 thách thức chính: phụ
thuộc thời gian, đa dạng hành vi, điều kiện quay thay đổi.
**Hình:** 4 icon nhỏ tương ứng 4 thách thức.
**Câu nói:** "Điểm khó cốt lõi: một khung hình đơn lẻ không đủ để phân biệt tấn công với cử chỉ
bình thường — phải quan sát chuyển động theo thời gian."

### Slide 4 — Các nghiên cứu liên quan
**Nội dung:** Bảng rút gọn 6 dòng (từ Bảng 2.1): công trình / dataset / accuracy trên RWF-2000.
Kết ở dòng "khoảng trống nghiên cứu".
**Hình:** Bảng.
**Câu nói:** "Baseline gốc của RWF-2000 đạt 87,25% bằng 3D-CNN kết hợp optical flow. Các công
trình SOTA đạt cao hơn nhưng ít công trình định lượng rõ ràng riêng đóng góp của thông tin chuyển
động trên cùng một pipeline — đây là khoảng trống nhóm em nhắm tới."

### Slide 5 — Câu hỏi nghiên cứu & Mục tiêu
**Nội dung:** Câu hỏi nghiên cứu (in đậm, giữa slide); 3 mục tiêu chính (rút từ 6 mục tiêu đầy đủ).
**Hình:** Không cần, chữ là trọng tâm.
**Câu nói:** "Câu hỏi nghiên cứu của nhóm: thông tin chuyển động đóng góp bao nhiêu vào độ chính
xác, và cái giá tính toán là bao nhiêu?"

### Slide 6 — Đóng góp của đề tài
**Nội dung:** 3 đóng góp: pipeline two-stream nhẹ tái lập được; ablation định lượng; phân tích chi
phí Accuracy–FPS.
**Hình:** 3 icon.
**Câu nói:** "Đóng góp không nằm ở việc phát minh kiến trúc mới, mà ở việc đo lường có kiểm soát,
tái lập được."

### Slide 7 — Dataset: RWF-2000
**Nội dung:** Thống kê (2000 clip, 1000/1000, 5s/clip, split 1600/400); nguồn.
**Hình:** Ảnh gallery vài khung hình mẫu Fight/NonFight (không quá bạo lực).
**Câu nói:** "RWF-2000 là video giám sát thật, không dàn dựng — hai lớp chia sẻ bối cảnh khiến bài
toán khó hơn nhiều dataset dàn dựng khác."

### Slide 8 — Pipeline tổng thể (slide quan trọng nhất)
**Nội dung:** Sơ đồ full-width từ Chương 3 (Mermaid → xuất ảnh), rút gọn nhãn cho vừa slide.
**Hình:** Sơ đồ pipeline tự vẽ.
**Câu nói:** "Đây là toàn bộ pipeline: video → lấy mẫu frame → hai luồng song song, ngoại hình và
chuyển động → kết hợp → phân loại."
**Lưu ý:** dừng lại 5–8 giây ở slide này, đây là điểm hội đồng nhìn kỹ nhất.

### Slide 9 — Tiền xử lý
**Nội dung:** Uniform sampling 16 frame; resize giữ tỉ lệ; augmentation nhất quán theo clip.
**Hình:** Ảnh minh họa 16 frame lấy mẫu từ 1 video (dùng frame giả lập, không nhạy cảm).
**Câu nói:** "Một chi tiết kỹ thuật quan trọng: augmentation phải áp dụng đồng nhất cho cả clip,
không độc lập từng frame, nếu không sẽ phá vỡ tín hiệu chuyển động."

### Slide 10 — Dòng Appearance
**Nội dung:** MobileNetV2 đóng băng, Global Average Pooling, mean-pool 16 vector → 1 vector.
**Hình:** Sơ đồ nhỏ CNN → GAP → mean.
**Câu nói:** "Đây cũng chính là baseline gốc của đề tài — và là nơi có giới hạn lý thuyết quan
trọng nhất mà nhóm em sẽ chỉ ra ngay sau đây."

### Slide 11 — Giới hạn của Mean-pooling (slide lý thuyết quan trọng)
**Nội dung:** 1 câu: "Mean-pooling bất biến với thứ tự frame." Minh họa: video xuôi và video ngược
cho cùng 1 vector.
**Hình:** 2 chuỗi frame (xuôi/ngược) → cùng 1 mũi tên → cùng 1 vector.
**Câu nói:** "Nếu ta đảo ngược thời gian của một video, vector đặc trưng trung bình không đổi — mô
hình baseline về nguyên tắc không thể phân biệt hai video này."

### Slide 12 — Dòng Motion (đóng góp chính, slide "wow")
**Nội dung:** Frame-difference và Optical flow; cùng backbone CNN; mã hóa flow thành ảnh RGB giả.
**Hình:** Ảnh optical flow màu cạnh frame gốc.
**Câu nói:** "Nhóm em bổ sung dòng thứ hai xử lý chuyển động, dùng chung backbone với dòng ngoại
hình để không phải huấn luyện CNN riêng — giữ chi phí tính toán thấp."

### Slide 13 — Kết hợp & Bộ phân loại
**Nội dung:** Late fusion (concat 2560-d); 3 bộ phân loại thử nghiệm: SVM, Random Forest, BiLSTM.
**Hình:** Sơ đồ nhỏ concat → 3 nhánh classifier.
**Câu nói:** "Ba bộ phân loại được so sánh trên cùng vector đặc trưng để cô lập ảnh hưởng của
riêng bước tổng hợp thời gian."

### Slide 14 — Thiết lập thực nghiệm
**Nội dung:** Bảng cấu hình: split, seed, siêu tham số (đã grid search), môi trường.
**Hình:** Bảng nhỏ.
**Câu nói:** "Toàn bộ siêu tham số được chọn bằng grid search trên tập validation nội bộ — không
chạm vào tập test cho đến bước báo cáo cuối cùng."

### Slide 15 — Kết quả chính
**Nội dung:** Bảng rút gọn từ Bảng 4.1 (5–6 dòng), tô đậm dòng tốt nhất, có dòng so sánh 87,25%.
**Hình:** Bảng + có thể thêm bar chart Accuracy.
**Câu nói:** `[ĐIỀN SAU KHI CÓ SỐ THẬT]` — ví dụ mẫu: "Mô hình two-stream đạt X%, cải thiện Y điểm
% so với baseline appearance-only, so với 87,25% của Flow Gated Network gốc."

### Slide 16 — Ablation: Số frame & Chiến lược tổng hợp
**Nội dung:** 2 biểu đồ cột nhỏ cạnh nhau (Bảng 4.2, 4.3).
**Hình:** 2 bar chart.
**Câu nói:** "Ablation cho thấy [xu hướng cụ thể theo số thật] — đây là bằng chứng định lượng cho
việc mean-pooling bỏ lỡ thông tin."

### Slide 17 — Phân tích lỗi
**Nội dung:** Confusion matrix + 2–3 fail case tiêu biểu (frame + lý do sai).
**Hình:** Confusion matrix + ảnh fail case.
**Câu nói:** "Nhóm em không chỉ báo cáo con số mà còn phân tích cụ thể mô hình sai ở đâu — ví dụ
video thể thao bị nhận nhầm thành bạo lực do chuyển động mạnh tương tự."

### Slide 18 — CAM: mô hình nhìn vào đâu?
**Nội dung:** 2 ảnh CAM cạnh nhau (1 đúng, 1 sai) với heatmap.
**Hình:** CAM overlay.
**Câu nói:** "Ở ca dự đoán sai, heatmap có xu hướng lan ra bối cảnh thay vì tập trung vào người
tương tác — dấu hiệu mô hình học 'lối tắt' theo bối cảnh."

### Slide 19 — Chi phí & Khả năng triển khai
**Nội dung:** Scatter Accuracy vs FPS, kích thước điểm = model size.
**Hình:** Biểu đồ scatter.
**Câu nói:** "Trên CPU, baseline chạy được X video/giây trong khi mô hình fine-tune X3D chỉ đạt Y
— đây là dữ liệu đầu vào cho quyết định triển khai thực tế."

### Slide 20 — Demo
**Nội dung:** Ảnh chụp màn hình Streamlit app; QR/link video demo 90 giây.
**Hình:** Screenshot + QR code.
**Câu nói:** "Nhóm em xin chiếu video demo đã quay sẵn để tránh rủi ro kỹ thuật khi demo trực
tiếp." *(phát video 90 giây)*

### Slide 21 — Đạo đức & Giới hạn triển khai
**Nội dung:** Bias dataset; nguyên tắc human-in-the-loop; Nghị định 13/2023/NĐ-CP.
**Hình:** Icon cân bằng/khiên bảo vệ dữ liệu.
**Câu nói:** "Hệ thống nên đóng vai trò gợi ý, không tự động hành động — quyết định cuối cùng vẫn
cần con người, đặc biệt vì false positive có thể ảnh hưởng đến người bị giám sát nhầm."

### Slide 22 — Kết luận & Hướng phát triển
**Nội dung:** Tóm tắt kết quả chính (1 câu); 3 hướng phát triển ưu tiên.
**Hình:** Không cần.
**Câu nói:** "Xin cảm ơn Hội đồng đã lắng nghe. Nhóm em sẵn sàng trả lời câu hỏi."

---

## Slide Backup (8 slide, không trình chiếu mặc định — dùng khi được hỏi)

### B1 — Công thức SVM đầy đủ
Hàm mục tiêu soft-margin + kernel RBF (từ Chương 2, mục 2.3.1).

### B2 — Kiến trúc MobileNetV2 chi tiết
Depthwise separable convolution, so sánh chi phí tính toán với convolution chuẩn.

### B3 — Bảng grid search đầy đủ
Toàn bộ tổ hợp tham số đã thử (không chỉ tổ hợp tốt nhất) — trả lời Q "chọn tham số thế nào".

### B4 — Bảng kết quả đầy đủ (không rút gọn)
Toàn bộ Bảng 4.1 gốc, mọi cột.

### B5 — Kết quả McNemar test
Bảng thống kê ý nghĩa khác biệt giữa các mô hình.

### B6 — Bảng cross-dataset đầy đủ
Chi tiết Bảng 4.6, RWF-2000 → RLVS.

### B7 — Threshold analysis
Đường cong Precision/Recall theo ngưỡng, lý do ưu tiên Recall trong bài toán an ninh.

### B8 — Bảng phân công công việc nhóm
6 thành viên × phần phụ trách.

---

## Ghi chú thiết kế

- Rà lại thời lượng bằng đồng hồ bấm giờ thật trước khi bảo vệ — mục tiêu 18 phút cho 22 slide
  chính, chừa 2 phút dự phòng.
- Slide 8 (pipeline) và Slide 15 (kết quả chính) là hai slide hội đồng nhìn kỹ nhất — không vội.
- Không đọc nguyên văn slide; slide là điểm neo, không phải kịch bản đầy đủ.
