# 100 Câu Hỏi Hội Đồng Dự Kiến — Kèm Câu Trả Lời Mẫu

Tổ chức theo 10 nhóm, 10 câu/nhóm. Các câu trả lời có `[ĐIỀN SỐ THẬT]` cần cập nhật sau khi chạy
`docs/EXPERIMENTS_RUNBOOK.md` — trả lời bằng số bịa trong buổi bảo vệ nghiêm trọng hơn nhiều so
với việc nói "chúng em chưa kịp đo, đây là hạn chế đã nêu ở Chương 5".

---

## A. Đóng góp & Phạm vi

**1. Đóng góp khoa học của đề tài là gì?**
Định lượng có kiểm soát mức đóng góp của thông tin chuyển động so với baseline appearance-only
mean-pooling, trên cùng một pipeline/backbone — không phải phát minh kiến trúc mới, mà là một
ablation study nghiêm ngặt kèm phân tích chi phí triển khai (Chương 1, mục 1.3).

**2. Vì sao không cạnh tranh trực tiếp SOTA (CUE-Net, X3D đầy đủ)?**
Các phương pháp đó cần GPU mạnh và huấn luyện end-to-end tốn kém; đề tài dùng chúng làm điểm neo
so sánh (Bảng 4.1, dòng X3D-S), không phải mục tiêu vượt qua.

**3. Nếu chỉ ghép CNN có sẵn với SVM thì khác gì bài blog kỹ thuật?**
Khác biệt nằm ở thiết kế thực nghiệm: ablation 4 trục có kiểm soát (Bảng 4.2–4.5), kiểm định thống
kê (McNemar), và phân tích chi phí — không dừng ở một con số accuracy đơn lẻ.

**4. Đề tài có tính mới không?**
Bài toán không mới; điểm mới nằm ở góc phân tích: tách biệt rõ đóng góp biên của motion stream so
với appearance stream trên cùng backbone, điều các công trình SOTA thường không báo cáo tách bạch.

**5. Đề tài có thể mở rộng thành bài báo khoa học không?**
Có, nếu bổ sung: cross-dataset đầy đủ hơn (không chỉ RLVS), so sánh nhiều loại optical flow, và
p-value cho mọi so sánh. Định hướng phù hợp: hội thảo trong nước (FAIR, NICS, KSE).

**6. Vì sao chọn bài toán binary classification thay vì multi-class hay detection?**
RWF-2000 chỉ có nhãn nhị phân cấp clip; multi-class hoặc detection cần dataset có annotation chi
tiết hơn (UCF-Crime nhiều lớp, XD-Violence có mốc thời gian) — nêu rõ trong Hướng phát triển.

**7. Phạm vi đề tài có phù hợp khối lượng một môn học không?**
Có: phần lõi (baseline + two-stream + ablation) khả thi trong 4 tuần trên CPU; phần mở rộng (X3D
fine-tune, cross-dataset) tận dụng GPU miễn phí (Colab) để không vượt quá nguồn lực cho phép.

**8. Nếu có thêm 6 tháng, đề tài sẽ đi theo hướng nào?**
Temporal action localization trên XD-Violence/UCF-Crime, fusion học được (attention) thay
concatenation, và thu thập dữ liệu camera giám sát Việt Nam để đánh giá độ lệch bối cảnh.

**9. Ai là người dùng cuối của hệ thống này?**
Không phải người dùng cuối trực tiếp (đề tài không phải sản phẩm thương mại); giá trị ứng dụng là
minh chứng kỹ thuật (proof-of-concept) cho đội ngũ kỹ thuật muốn đánh giá đánh đổi
Accuracy–chi phí trước khi đầu tư vào một kiến trúc phức tạp hơn.

**10. Đâu là rủi ro lớn nhất nếu triển khai hệ thống này trong thực tế?**
False Negative (bỏ sót bạo lực thật) và bias dataset khiến hệ thống hoạt động kém ở bối cảnh khác
RWF-2000 (video giám sát phương Tây) — cả hai đều nêu ở Chương 4 mục 4.8 và Chương 5 mục 5.2.

---

## B. Dataset & Split

**11. Vì sao chọn RWF-2000?**
Video giám sát thật (không dàn dựng), hai lớp chia sẻ bối cảnh tương đồng → độ khó cao hơn hẳn các
dataset dàn dựng (Hockey Fight đã bão hòa ~99%), và có split chuẩn công bố để so sánh trực tiếp.

**12. Split train/test được thực hiện thế nào? Có leakage không?**
Dùng đúng split gốc của Cheng et al. [1]: 1600 train / 400 test (=val gốc). Tách thêm 20% train
làm validation nội bộ (`scripts/make_val_split.py`, stratified theo video, không theo frame) —
test set chỉ chạm một lần ở bước báo cáo cuối.

**13. Dataset có mất cân bằng không?**
RWF-2000 cân bằng hoàn hảo 1000/1000. Đây lại là hạn chế về tính đại diện: triển khai thực tế tỉ
lệ sự kiện bạo lực có thể là 1:1000 — nêu rõ ở Chương 2, mục 2.1 và Chương 4, mục 4.5.

**14. Có bias trong dataset không?**
Có: nguồn YouTube thiên lệch cảnh "đáng đăng", đa số camera góc cao độ phân giải thấp, phân bố
địa lý/văn hóa không kiểm soát — kiểm chứng một phần bằng cross-dataset RLVS (Bảng 4.6).

**15. Vì sao lấy 16 frame mặc định?**
Theo thông lệ ban đầu; sau đó có ablation 8/16/32/64 (Bảng 4.2) để kiểm chứng lựa chọn thay vì
chọn tùy tiện — `[ĐIỀN SỐ THẬT]` con số tối ưu tìm được.

**16. Uniform sampling có bỏ sót khoảnh khắc bạo lực ngắn không?**
Có nguy cơ với video dài; RWF-2000 chỉ 5 giây/clip nên rủi ro thấp hơn. Với video dài thực tế, cần
dense sampling hoặc sampling theo cường độ chuyển động — nêu ở Hướng phát triển.

**17. Đã xác minh mirror dataset đang dùng có đúng split gốc không?**
Có quy trình xác minh bắt buộc (`docs/EXPERIMENTS_RUNBOOK.md`, mục 1): đối chiếu số lượng file với
repo chính thống trước khi so sánh với 87,25%. `[ĐIỀN KẾT QUẢ XÁC MINH THẬT]`.

**18. Nhãn dữ liệu có được kiểm tra chất lượng không?**
Nhãn kế thừa từ cấu trúc thư mục gốc của RWF-2000 (đã qua kiểm định của tác giả dataset); đề tài
không tự gán nhãn lại, chỉ kiểm tra số lượng file khớp cấu trúc mong đợi.

**19. Vì sao không dùng data augmentation bằng cách sinh dữ liệu tổng hợp (GAN)?**
Nằm ngoài phạm vi 4 tuần và rủi ro tạo artifact không thực tế cho hành vi bạo lực; augmentation cổ
điển (flip/crop/jitter, nhất quán theo clip — `ClipAugmentor`) đủ để giảm overfitting ở quy mô
1600 video.

**20. RWF-2000 có yêu cầu giấy phép sử dụng không?**
Có, dataset yêu cầu đăng ký cho mục đích nghiên cứu — nêu rõ trong Chương 4, mục 4.8 (Đạo đức).

---

## C. Tiền xử lý & Augmentation

**21. Vì sao resize giữ tỉ lệ khung hình quan trọng?**
`cv2.resize` trực tiếp về hình vuông làm méo hình học khác nhau tùy độ phân giải gốc mỗi video,
tạo bias giả. `resize_and_center_crop()` (`frame_extractor.py`) giải quyết bằng resize-shortest-
side + center-crop.

**22. Vì sao augmentation phải nhất quán trên cả clip, không độc lập từng frame?**
Vì dòng motion (frame-diff/optical flow) tính toán giữa các frame liên tiếp; nếu mỗi frame bị
flip/crop độc lập, chuyển động "giả" bị tạo ra, phá vỡ tín hiệu motion — `ClipAugmentor` chọn
tham số một lần cho cả clip.

**23. Tại sao dùng `CAP_PROP_POS_FRAMES` thay vì đọc tuần tự?**
Giảm ~9 lần khối lượng giải mã thừa khi chỉ cần 16/150 frame của video — tối ưu hiệu năng trích
xuất trên 2000 video (`frame_extractor.py`, mục 3.3 Chương 3).

**24. Video bị lỗi/không mở được thì xử lý thế nào?**
`FrameExtractor` bắt exception, log cảnh báo, trả về danh sách rỗng thay vì crash toàn bộ pipeline
(`extract_features.py` đếm và log số video bị bỏ qua).

**25. Chuẩn hóa input cho CNN thực hiện ở đâu?**
Trong `CNNFeatureExtractor`, dùng `preprocess_input` riêng cho từng backbone (MobileNetV2/ResNet50
có công thức chuẩn hóa khác nhau, lấy từ `tensorflow.keras.applications`).

**26. Temporal jitter là gì và dùng để làm gì?**
`jitter_sample_indices()` (`augmentation.py`) nhiễu nhẹ vị trí lấy mẫu frame quanh vị trí uniform,
chỉ áp dụng cho train, giúp mô hình không luôn thấy đúng 16 frame cố định qua các epoch/thực
nghiệm.

**27. Vì sao không dùng toàn bộ frame của video thay vì lấy mẫu?**
Chi phí tính toán tăng tuyến tính với số frame; ablation (Bảng 4.2) định lượng đánh đổi
Accuracy–chi phí để chọn số frame hợp lý thay vì dùng tối đa.

**28. Grayscale augmentation (p=0.1) có ý nghĩa gì?**
Mô phỏng điều kiện camera hồng ngoại ban đêm — một biến thể điều kiện quay thực tế mà RWF-2000 có
thể không bao phủ đầy đủ.

**29. Có kiểm tra chất lượng ảnh sau tiền xử lý không?**
Có test đơn vị (`tests/test_frame_extractor.py`, `tests/test_augmentation.py`) kiểm tra shape và
tính nhất quán của augmentation; chưa có bước lọc chất lượng ảnh mờ/nhiễu tự động — hạn chế nêu ở
Chương 5.

**30. Vì sao không chuẩn hóa FPS giữa các video?**
RWF-2000 đã chuẩn hóa 30fps, 5 giây/clip ở cấp dataset; nếu mở rộng sang dataset khác FPS khác
nhau, cần thêm bước chuẩn hóa temporal sampling theo thời gian thực (giây) thay vì theo chỉ số
frame — nêu ở Hướng phát triển.

---

## D. Phương pháp / Kiến trúc

**31. Vì sao chọn MobileNetV2 làm backbone mặc định?**
Depthwise separable convolution giảm đáng kể số phép tính so với convolution chuẩn, phù hợp chạy
trên CPU không GPU chuyên dụng (Chương 2, mục 2.4.1) — có ablation so với ResNet50 (Bảng 4.4).

**32. Two-stream trong đề tài khác gì two-stream gốc (Simonyan & Zisserman 2014)?**
Bản gốc huấn luyện hai CNN riêng biệt (RGB và optical-flow-stacked) từ đầu; đề tài dùng **chung
một backbone đóng băng** cho cả hai luồng, chỉ khác đầu vào (ảnh gốc vs ảnh motion mã hóa RGB) —
rẻ hơn nhiều, đánh đổi lấy độ chính xác thấp hơn tiềm năng của two-stream đầy đủ.

**33. Vì sao dùng Farnebäck thay vì optical flow học được (RAFT)?**
Farnebäck chạy trên CPU trong vài ms/cặp frame, không cần GPU; RAFT chính xác hơn nhưng cần GPU và
mô hình riêng — đánh đổi có chủ đích để giữ pipeline nhẹ (nêu rõ là hạn chế ở Chương 5).

**34. Mean-pooling mất thông tin gì cụ thể?** *(câu hỏi chí mạng — trả lời chậm, rõ ràng)*
Phép trung bình bất biến với hoán vị thứ tự frame: video chiếu xuôi và chiếu ngược cho cùng một
vector đặc trưng. Đây là thiết kế có chủ đích để đo baseline; Bảng 4.3 (mean vs mean+std vs
BiLSTM) định lượng chính xác mức mất mát này bằng số liệu, không chỉ lập luận lý thuyết.

**35. Vì sao không mean-pool ở dòng motion cũng gây mất thông tin tương tự?**
Đúng, mean-pool dòng motion cũng làm mất thứ tự chuyển động chi tiết — nhưng bản thân *giá trị*
mean của motion (cường độ chuyển động trung bình) đã là tín hiệu hữu ích mà appearance-only hoàn
toàn không có, nên vẫn cải thiện so với baseline dù chưa tối ưu tuyệt đối.

**36. Vì sao chọn late fusion (concatenation) thay vì early fusion?**
Late fusion cho phép tái sử dụng chính xác cùng một CNN backbone đóng băng cho cả hai luồng mà
không cần thiết kế lại kiến trúc mạng; early fusion (ghép RGB+flow ở input) đòi hỏi huấn luyện lại
CNN từ đầu — vượt phạm vi transfer-learning-only của đề tài.

**37. BiLSTM temporal head học gì cụ thể?**
Nhận chuỗi `(16, 1280)` chưa mean-pool, học cách tổng hợp thời gian có trọng số thay vì trung bình
cố định — vì CNN vẫn đóng băng, chỉ phần BiLSTM nhỏ này có tham số học được, huấn luyện nhanh trên
CPU.

**38. Vì sao không fine-tune CNN backbone luôn?**
Với 1600 video huấn luyện, fine-tune toàn bộ CNN (hàng triệu tham số) có nguy cơ overfitting cao;
transfer learning (đóng băng, chỉ học classifier phía sau) phù hợp hơn với quy mô dữ liệu này —
X3D fine-tune (mục 3.5.4) là ngoại lệ có kiểm soát, dùng kiến trúc nhỏ hơn và regularization mạnh
hơn.

**39. CAM (Class Activation Map) hoạt động thế nào trong pipeline này?**
Dựa trên công thức CAM gốc (Zhou et al. 2016): trọng số của bộ phân loại tuyến tính nhân với feature
map cuối cùng trước GAP. Chính xác với SVM kernel tuyến tính; xấp xỉ (dùng
`feature_importances_`) với Random Forest/SVM RBF — nêu rõ giới hạn trong
`scripts/class_activation_map.py` và Chương 5.

**40. Vì sao không dùng Grad-CAM chuẩn?**
Grad-CAM cần backprop qua chính lớp softmax của mạng; ở đây CNN chỉ là feature extractor đóng
băng, bộ phân loại (SVM/RF) nằm ngoài đồ thị tính toán của TensorFlow, không thể lan truyền
gradient qua — CAM (dựa trên GAP + linear readout) là lựa chọn đúng về mặt kỹ thuật cho kiến trúc
này.

---

## E. Huấn luyện & Hyperparameter

**41. Siêu tham số SVM/RF được chọn thế nào?**
`grid_search_svm`/`grid_search_random_forest` (`train.py`), 5-fold CV trên tập validation nội bộ
(không phải test) — lưới tham số ở Chương 4, mục 4.3.3. `[ĐIỀN THAM SỐ TỐI ƯU THẬT]`.

**42. Vì sao dùng `StandardScaler` trước SVM?**
SVM (đặc biệt kernel RBF) nhạy với thang đo từng chiều đặc trưng; nếu không chuẩn hóa, các chiều
có phương sai lớn sẽ chi phối khoảng cách/margin một cách không công bằng.

**43. Random Forest có cần chuẩn hóa dữ liệu không?**
Không — cây quyết định dựa trên ngưỡng theo từng chiều, bất biến với biến đổi đơn điệu (bao gồm
scaling), nên `build_random_forest_pipeline` không có `StandardScaler`.

**44. Seed được cố định ở đâu, có đảm bảo tái lập hoàn toàn không?**
`random_state=42` xuyên suốt models/train.py. Tái lập gần như hoàn toàn (cùng version thư viện,
cùng phần cứng); một số phép tính song song (n_jobs=-1) có thể gây sai khác rất nhỏ do thứ tự cộng
dồn floating-point — chấp nhận được cho mục đích báo cáo.

**45. Có kiểm tra overfitting không?**
Có — `evaluate_models_from_features` giờ đánh giá trên cả train và test (sửa từ mã nguồn gốc chỉ
đánh giá test), khoảng cách Accuracy hai split là chỉ báo trực tiếp (Bảng 4.5, cột Gap).

**46. Nếu overfitting xảy ra, giải pháp là gì?**
Tăng cường augmentation (đã có), giảm `C` của SVM / giới hạn `max_depth` của RF, hoặc PCA giảm
chiều trước khi phân loại (2560 chiều với 1600 mẫu là tỉ lệ chiều/mẫu khá cao).

**47. Có dùng k-fold cross-validation cho kết quả cuối không, hay chỉ 1 lần train?**
Grid search dùng 5-fold CV trên validation; kết quả cuối trên test dùng mô hình huấn luyện 1 lần
với tham số tối ưu — có bổ sung chạy 5 seed khác nhau + McNemar test để đánh giá độ ổn định
(`mcnemar_test` trong `metrics.py`).

**48. Thời gian huấn luyện SVM/RF là bao lâu?**
`[ĐIỀN SỐ THẬT]` — dự kiến vài giây đến vài phút cho 1600 mẫu × 2560 chiều trên CPU, nhanh hơn
nhiều so với bước trích xuất đặc trưng CNN (đo trong `benchmark_latency.py`).

**49. BiLSTM có bị overfitting không với dữ liệu nhỏ?**
Có nguy cơ; `train_temporal_head` dùng `EarlyStopping` theo dõi `val_auc` để dừng sớm, giảm rủi ro
này — `[ĐIỀN SỐ THẬT sau khi chạy]`.

**50. Fine-tune X3D mất bao lâu, trên phần cứng nào?**
Dự kiến 1–2 giờ trên Colab T4 free cho 10 epoch, 1600 video — xem `docs/EXPERIMENTS_RUNBOOK.md`
mục 6.

---

## F. Thực nghiệm & Kết quả

**51. Accuracy cuối cùng là bao nhiêu?**
`[ĐIỀN SỐ THẬT]` — Bảng 4.1, so với 87,25% của Flow Gated Network trên cùng split.

**52. Recall của lớp Violence là bao nhiêu? Vì sao quan trọng hơn Precision?**
`[ĐIỀN SỐ THẬT]`. Trong bài toán an ninh, bỏ sót một vụ bạo lực thật (False Negative) nguy hiểm
hơn một báo động giả (False Positive) — threshold analysis (`metrics.threshold_analysis`) cho
phép hạ ngưỡng quyết định để ưu tiên Recall, đánh đổi Precision.

**53. Two-stream cải thiện bao nhiêu điểm % so với baseline?**
`[ĐIỀN SỐ THẬT]` từ Bảng 4.1, kèm p-value từ McNemar test để khẳng định khác biệt có ý nghĩa thống
kê, không phải nhiễu ngẫu nhiên.

**54. Kết quả có ổn định qua nhiều lần chạy không?**
`[ĐIỀN SỐ THẬT]` — chạy 5 seed, báo cáo mean ± std (Chương 4, mục 4.3, đề cập trong runbook).

**55. Vì sao không báo cáo mAP/IoU?**
Đây là chỉ số cho bài toán detection/localization (cần bounding box hoặc mốc thời gian); RWF-2000
chỉ có nhãn cấp clip nên mAP/IoU không định nghĩa được cho bài toán classification đang giải
quyết.

**56. ROC-AUC và Average Precision khác nhau thế nào trong ngữ cảnh này?**
ROC-AUC đo khả năng phân biệt tổng thể, ít nhạy với mất cân bằng lớp; Average Precision (từ PR
curve) nhạy hơn với lớp positive hiếm — quan trọng hơn khi mô phỏng kịch bản triển khai thực tế
(bạo lực hiếm hơn RWF-2000 cân bằng 1:1 rất nhiều).

**57. Optical flow hay frame-difference cho kết quả tốt hơn?**
`[ĐIỀN SỐ THẬT]` — Bảng 4.1 so sánh trực tiếp hai biến thể; kỳ vọng lý thuyết là optical flow tốt
hơn nhưng tốn chi phí tính toán hơn (đối chiếu Bảng 4.7).

**58. Backbone nào tốt hơn, MobileNetV2 hay ResNet50?**
`[ĐIỀN SỐ THẬT]` — Bảng 4.4; ResNet50 dự kiến chính xác hơn nhưng chậm hơn và mô hình lớn hơn, cần
đối chiếu với mục tiêu triển khai (mục 4.7).

**59. Chiến lược tổng hợp nào tốt nhất: mean, max, mean+std, hay BiLSTM?**
`[ĐIỀN SỐ THẬT]` — Bảng 4.3; giả thuyết BiLSTM > mean+std > mean > max, cần xác nhận bằng số thật.

**60. X3D fine-tune có vượt qua pipeline appearance+motion không?**
`[ĐIỀN SỐ THẬT]` — Bảng 4.1; nếu có, chênh lệch định lượng chi phí fine-tune end-to-end so với
pipeline nhẹ đóng băng CNN (mục 4.7).

**61. Kết quả có so sánh được trực tiếp với 87,25% không?**
Chỉ nếu split đã được xác minh khớp bản gốc (câu 17); nếu mirror dataset khác split, phải nêu rõ
giới hạn này khi so sánh, không khẳng định "tốt hơn/kém hơn" một cách tuyệt đối.

**62. Có kiểm định ý nghĩa thống kê giữa các mô hình không?**
Có — `mcnemar_test()` so sánh cặp mô hình trên cùng tập test; `p < 0.05` mới coi là khác biệt có ý
nghĩa, tránh kết luận vội từ chênh lệch vài phần trăm accuracy có thể do nhiễu.

---

## G. Phân tích lỗi & Định tính

**63. Mô hình sai chủ yếu ở trường hợp nào?**
`[ĐIỀN SỐ THẬT]` từ `scripts/error_analysis.py` — dự kiến: False Positive ở video thể thao/đùa
giỡn (chuyển động mạnh); False Negative ở bạo lực ngắn hoặc bị che khuất.

**64. Cho ví dụ cụ thể một ca sai và giải thích tại sao.**
Chuẩn bị sẵn 2–3 ca từ `results/figures/fail_cases/` với 4 frame + chú thích — không trả lời
chung chung, phải có ảnh cụ thể.

**65. CAM cho thấy điều gì về cách mô hình ra quyết định?**
`[ĐIỀN SAU KHI CHẠY]` — nếu heatmap tập trung vào người tương tác ở ca đúng nhưng lan ra bối cảnh ở
ca sai, đây là bằng chứng mô hình học "lối tắt" theo bối cảnh thay vì hành vi thật.

**66. Có bao nhiêu % lỗi thuộc mỗi nhóm nguyên nhân?**
`[ĐIỀN BẢNG THẬT]` từ `error_analysis.py` — phân loại FN/FP theo occlusion/short-action/crowd/
lighting (FN) và sports/play/hug/running (FP).

**67. Mô hình có nhạy cảm với điều kiện ánh sáng không?**
Chưa có phân tích lát cắt (slice analysis) theo độ sáng trong phiên bản hiện tại — nêu là hạn chế/
hướng mở rộng phân tích lỗi.

**68. Số lượng người trong khung hình có ảnh hưởng đến độ chính xác không?**
Chưa phân tích riêng biệt trong đề tài này; đây là hướng mở rộng (slice analysis theo số đối
tượng) nếu có thêm thời gian.

**69. Làm sao biết CAM đáng tin cậy, không phải minh họa "đẹp" ngẫu nhiên?**
CAM dựa trên công thức toán học chính xác với SVM kernel tuyến tính (không phải heuristic tự do);
với RF/SVM RBF là xấp xỉ, nêu rõ giới hạn này thay vì trình bày như kết quả chính xác tuyệt đối.

**70. Có sự khác biệt về loại lỗi giữa SVM và Random Forest không?**
`[ĐIỀN SỐ THẬT]` — so sánh 2 confusion matrix, có thể dùng McNemar test để kiểm tra khác biệt có ý
nghĩa thống kê hay chỉ là nhiễu.

---

## H. So sánh & SOTA

**71. So với Flow Gated Network gốc, vì sao chênh lệch (nếu có)?**
Flow Gated Network dùng 3D-CNN end-to-end học trực tiếp đặc trưng không gian-thời gian; pipeline
của đề tài dùng CNN 2D đóng băng + fusion đơn giản — hy sinh một phần độ chính xác để đổi lấy chi
phí tính toán thấp hơn nhiều, một đánh đổi có chủ đích (Chương 4, mục 4.5).

**72. So với Islam et al. (SepConv-LSTM, ~89,75%)?**
`[ĐIỀN SO SÁNH THẬT]` — công trình đó dùng Separable Conv-LSTM huấn luyện end-to-end, phức tạp hơn
BiLSTM temporal head (chỉ học trên đặc trưng đã đóng băng) của đề tài.

**73. So với CUE-Net (CVPRW 2024, SOTA gần nhất)?**
CUE-Net dùng UniformerV2 + attention hiệu quả, kiến trúc phức tạp hơn nhiều, cần GPU mạnh; không
kỳ vọng pipeline nhẹ của đề tài vượt qua, chỉ dùng làm điểm tham chiếu SOTA trong Bảng 2.1.

**74. Có so sánh với baseline "ngây thơ" (random guess, majority class) không?**
Cả hai đều 50% Accuracy trên tập cân bằng — nêu rõ trong Bảng 4.1 (hoặc phần đầu Discussion) để
xác nhận mọi mô hình đều vượt qua baseline tầm thường này.

**75. Tại sao không thử HOG+SVM (đặc trưng thủ công) làm baseline so sánh thêm?**
Nằm ngoài phạm vi 4 tuần; các công trình trước đó (Nievas et al. [2]) đã cho thấy đặc trưng thủ
công STIP/HOG kém hơn CNN pretrained — không lặp lại thực nghiệm đó là quyết định có cân nhắc, ưu
tiên thời gian cho ablation two-stream.

**76. Có so sánh chi phí tính toán với các công trình SOTA khác không?**
Phần lớn công trình SOTA không công bố đầy đủ số liệu FPS/model size trên CPU để so sánh trực
tiếp; đề tài chỉ có thể so sánh trong nội bộ các cấu hình tự chạy (Bảng 4.7).

**77. Điểm mạnh của pipeline này so với SOTA là gì (nếu không phải accuracy)?**
Chi phí tính toán thấp hơn nhiều (chạy được trên CPU, không cần GPU), và tính minh bạch/khả năng
diễn giải cao hơn (CAM chính xác toán học với SVM tuyến tính, so với attention map khó diễn giải
hơn của Transformer).

**78. Nếu phải chọn 1 mô hình để triển khai thực tế hôm nay, chọn mô hình nào?**
`[ĐIỀN SAU KHI CÓ BẢNG 4.7]` — câu trả lời phải dựa trên đường Pareto Accuracy–FPS, không chỉ chọn
Accuracy cao nhất mà không xét chi phí.

**79. Kết quả có thể tái lập bởi người khác không?**
Có — `requirements.txt` đã pin version, seed cố định, split file công bố
(`data/splits/*_manifest.csv`), toàn bộ script trong `docs/EXPERIMENTS_RUNBOOK.md`.

**80. Nếu chạy lại trên máy khác, kết quả có giống hệt không?**
Gần như giống hệt (cùng seed, cùng version thư viện); có thể lệch rất nhỏ (< 1%) do khác biệt phần
cứng ảnh hưởng đến phép tính song song hoặc phiên bản CUDA (nếu dùng GPU cho X3D).

---

## I. Triển khai & Kỹ thuật hệ thống

**81. Hệ thống có chạy real-time được không?**
`[ĐIỀN SỐ THẬT]` từ `benchmark_latency.py` — mục tiêu là xử lý nhanh hơn thời lượng clip (5 giây)
để theo kịp luồng camera, tính bằng `FPS = 1/thời_gian_xử_lý_mỗi_clip`.

**82. Model size bao nhiêu? Chạy được trên thiết bị edge không?**
`[ĐIỀN SỐ THẬT]`. MobileNetV2 ~14MB; SVM có thể lớn hơn nếu nhiều support vector — đã đo trong
`benchmark_latency.py`, cột `model_size_mb`.

**83. Một server xử lý được bao nhiêu camera đồng thời?**
`[ĐIỀN SAU KHI CÓ FPS THẬT]` — ước tính = FPS đo được × (thời gian giữa 2 lần kiểm tra chấp nhận
được, ví dụ kiểm tra 1 clip 5 giây mỗi camera).

**84. Có API/demo chạy được không?**
Có — `src/api/app.py` (FastAPI, endpoint `POST /predict`) và `app/streamlit_app.py` (demo UI), cả
hai đã kiểm thử bằng unit test (`tests/test_api.py`) với backend giả lập.

**85. Vì sao dùng FastAPI thay vì Flask?**
FastAPI hỗ trợ async, tự sinh docs OpenAPI, và tích hợp tốt với kiểm thử bằng `TestClient` — phù
hợp cho một API demo nhỏ, dễ mở rộng.

**86. Docker có build được không, đã kiểm thử chưa?**
`Dockerfile` + `docker-entrypoint.sh` đã viết, hỗ trợ 2 chế độ (`api`/`demo`); build thực tế cần
môi trường có Docker daemon — chưa build trong môi trường phát triển này (không có Docker), cần
xác nhận trước khi demo.

**87. Nếu camera gửi luồng liên tục (không phải clip 5 giây cắt sẵn) thì xử lý thế nào?**
Chưa hỗ trợ trong phiên bản hiện tại — cần cơ chế sliding-window cắt clip từ luồng liên tục, nêu ở
Hướng phát triển (Chương 5, mục 5.3).

**88. Hệ thống xử lý bao nhiêu video đồng thời (concurrency)?**
Phiên bản demo xử lý tuần tự (1 video/lần); mở rộng concurrency cần queue (Celery/RQ) hoặc batch
inference — nằm ngoài phạm vi demo kỹ thuật hiện tại.

**89. Có cơ chế giám sát (monitoring) hệ thống khi triển khai không?**
Chưa có (logging cơ bản qua Python `logging` module); giám sát production (Prometheus/Grafana,
alerting khi model drift) là công việc kỹ sư MLOps riêng, ngoài phạm vi đồ án.

**90. Chi phí hạ tầng ước tính để triển khai cho một chuỗi camera là bao nhiêu?**
`[ĐIỀN SAU KHI CÓ BẢNG 4.7]` — dựa trên số luồng/server và giá thuê máy chủ CPU tương đương cấu
hình đã benchmark; đây là ước tính kỹ thuật, không phải phân tích tài chính đầy đủ.

---

## J. Đạo đức, pháp lý, hạn chế, hướng phát triển

**91. Hệ thống có vi phạm quyền riêng tư không?**
Có rủi ro nếu triển khai không đúng cách (giám sát khuôn mặt); Chương 4 mục 4.8 nêu rõ cần tuân
thủ Nghị định 13/2023/NĐ-CP và nguyên tắc human-in-the-loop.

**92. False Positive gây hậu quả gì trong thực tế?**
"Cảnh báo mệt mỏi" (alert fatigue) làm giảm hiệu quả giám sát về lâu dài, và có thể ảnh hưởng đến
người bị nghi oan nếu hệ thống tự động hành động thay vì chỉ cảnh báo cho con người xác nhận.

**93. Ai chịu trách nhiệm nếu hệ thống báo sai dẫn đến hậu quả?**
Đề tài đề xuất nguyên tắc human-in-the-loop chính vì lý do này — hệ thống chỉ hỗ trợ ra quyết
định, không tự động hành động, trách nhiệm cuối cùng vẫn thuộc về người vận hành.

**94. Hạn chế lớn nhất của đề tài là gì?** *(trả lời thật, không né tránh)*
Ba hạn chế chính (Chương 5, mục 5.2): (1) chỉ phân loại cấp clip, chưa định vị thời gian/không
gian; (2) optical flow cổ điển kém hơn optical flow học được; (3) chưa kiểm chứng đầy đủ khả năng
tổng quát hóa sang bối cảnh Việt Nam.

**95. Nếu phải chọn 1 điều để làm lại từ đầu, đó là gì?**
Thiết kế lại chuỗi công việc để có kết quả thực nghiệm sớm hơn (baseline chạy full dataset ngay từ
tuần 1) thay vì hoàn thiện toàn bộ code trước — giảm rủi ro không kịp có số liệu thật.

**96. Đề tài có thể áp dụng cho loại hành vi bất thường khác không (không chỉ bạo lực)?**
Về nguyên tắc có — pipeline appearance+motion không đặc thù riêng cho bạo lực; cần dataset gán
nhãn tương ứng (ví dụ ngã, cháy, đám đông bất thường) để huấn luyện lại.

**97. Hướng phát triển nào khả thi nhất trong 6 tháng tới?**
Fusion học được (attention giữa 2 luồng) và fine-tune trên dataset camera Việt Nam — cả hai không
đòi hỏi thay đổi kiến trúc lớn, tận dụng trực tiếp pipeline đã có.

**98. Kết quả nghiên cứu này có thể chuyển giao cho đơn vị nào sử dụng không?**
Ở dạng hiện tại, đây là proof-of-concept kỹ thuật, chưa đủ độ hoàn thiện (chưa có kiểm thử bảo
mật, chưa có giao diện vận hành, chưa qua đánh giá pháp lý) để chuyển giao trực tiếp cho một đơn
vị vận hành thực tế.

**99. Điều gì khiến nhóm tự tin nhất về kết quả đề tài?**
Tính minh bạch và khả năng tái lập: mọi số liệu đều có script sinh ra được, mọi quyết định thiết
kế (train/test split, seed, siêu tham số) đều ghi lại và kiểm chứng bằng test tự động (35 unit
test), thay vì chỉ báo cáo con số cuối cùng.

**100. Nhóm học được điều gì quan trọng nhất qua đề tài này?**
Sự khác biệt giữa "code chạy được" và "kết quả khoa học đáng tin": phát hiện và sửa lỗi
train/inference mismatch, thiếu tập validation độc lập, và thiếu kiểm tra overfitting trước khi
diễn giải bất kỳ con số nào — đây là bài học phương pháp luận, không chỉ kỹ thuật.
