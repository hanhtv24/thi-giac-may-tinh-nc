# CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI

## 1.1. Đặt vấn đề

Sự phát triển nhanh chóng của hệ thống camera giám sát tại trường học, bệnh viện, trung tâm
thương mại, nhà ga và khu dân cư đã tạo ra khối lượng dữ liệu video khổng lồ mà con người không
thể giám sát liên tục và hiệu quả. Trong số các sự kiện bất thường cần được phát hiện sớm, **hành
vi bạo lực** (đánh nhau, xô xát, tấn công) có mức độ nguy hiểm cao và đòi hỏi cảnh báo kịp thời để
giảm thiểu thiệt hại về người và tài sản.

Bài toán đặt ra là: cho một đoạn video ngắn (clip), xác định video đó có chứa hành vi bạo lực hay
không — một bài toán **phân loại video nhị phân** (binary video classification): Violence /
Non-Violence.

Về mặt kỹ thuật, bài toán khó hơn phân loại ảnh tĩnh ở một điểm cốt lõi: **thông tin phân biệt
nằm ở chuyển động theo thời gian, không chỉ ở ngoại hình từng khung hình riêng lẻ**. Một khung
hình chụp một người giơ tay không đủ để biết đó là một cú đấm hay một cử chỉ chào; phải quan sát
chuỗi khung hình trước và sau đó. Đây là lý do các phương pháp chỉ dùng đặc trưng ngoại hình
(appearance-only), ví dụ mean-pooling embedding của một CNN đóng băng trên các frame được lấy
mẫu, có giới hạn về nguyên tắc: phép trung bình bất biến với thứ tự các frame, nên không thể phân
biệt một chuỗi hành động thật với chính chuỗi đó bị đảo ngược thời gian.

Benchmark **RWF-2000** (Cheng, Cai & Li, ICPR 2020) [1] được thiết kế đặc biệt để làm lộ rõ giới
hạn này: 2.000 clip quay từ camera giám sát thật (không dàn dựng), hai lớp Violence/Non-Violence
chia sẻ bối cảnh và điều kiện quay tương đồng, khiến các phương pháp chỉ dựa vào manh mối ngoại
hình (màu sắc, texture, bối cảnh) hoạt động kém hơn hẳn so với các phương pháp khai thác được
thông tin không gian-thời gian. Baseline gốc của bộ dữ liệu (Flow Gated Network, kết hợp 3D-CNN và
optical flow) đạt **87,25% Accuracy** trên tập test — đây là mốc tham chiếu chính của đề tài.

## 1.2. Mục tiêu nghiên cứu

Đề tài không đặt mục tiêu xây dựng một sản phẩm giám sát an ninh hoàn chỉnh (real-time CCTV, hệ
thống cảnh báo), mà tập trung vào một câu hỏi nghiên cứu có thể trả lời bằng thực nghiệm có kiểm
soát trong phạm vi một môn học:

> **Thông tin chuyển động (motion) đóng góp bao nhiêu vào độ chính xác phát hiện bạo lực so với
> chỉ dùng thông tin ngoại hình (appearance), và cái giá phải trả về mặt chi phí tính toán là
> bao nhiêu?**

Từ câu hỏi trên, đề tài đặt 6 mục tiêu cụ thể, đo lường được:

- **MT1.** Xây dựng và đánh giá baseline appearance-only (MobileNetV2 đóng băng + mean-pooling +
  SVM/Random Forest) trên RWF-2000 theo đúng split gốc 1600/400, báo cáo đầy đủ Accuracy,
  Precision, Recall, F1, ROC-AUC, Average Precision cho lớp Violence.
- **MT2.** Định lượng đóng góp của **đặc trưng chuyển động** bằng cách bổ sung dòng motion
  (frame-difference và Farnebäck optical flow) và so sánh late-fusion hai dòng với baseline.
- **MT3.** So sánh với ít nhất một kiến trúc video hiện đại (fine-tune X3D-S hoặc R(2+1)D-18) và
  với kết quả công bố của Flow Gated Network (87,25%) cùng các công trình SOTA khác trên
  RWF-2000.
- **MT4.** Thực hiện ablation study có hệ thống trên: số frame lấy mẫu (8/16/32/64), backbone CNN
  (MobileNetV2 vs ResNet50), và chiến lược tổng hợp đặc trưng theo thời gian (mean / max /
  mean+std / BiLSTM có học).
- **MT5.** Đo chi phí triển khai thực tế: thời gian suy luận/video, FPS, kích thước mô hình, bộ
  nhớ đỉnh (peak memory) trên CPU — lập biểu đồ đánh đổi Accuracy–FPS.
- **MT6.** Đánh giá khả năng tổng quát hóa xuyên bộ dữ liệu (cross-dataset): huấn luyện trên
  RWF-2000, kiểm thử zero-shot trên RLVS.

## 1.3. Đóng góp của đề tài

1. **Đóng góp kỹ thuật:** một pipeline mã nguồn mở, có thể tái lập (reproducible), gồm cả baseline
   appearance-only và biến thể two-stream (appearance + motion), với bộ test tự động cho từng
   thành phần (xem `tests/`).
2. **Đóng góp thực nghiệm:** định lượng — bằng ablation có kiểm soát, không chỉ bằng lập luận định
   tính — mức độ mean-pooling đơn thuần bỏ lỡ thông tin thời gian trong bài toán phát hiện bạo
   lực, và mức cải thiện khi bổ sung dòng chuyển động.
3. **Đóng góp phân tích triển khai:** đánh đổi Accuracy–chi phí tính toán giữa các cấu hình khác
   nhau, một góc nhìn phù hợp với chương trình đào tạo Hệ thống Thông tin (không chỉ tối ưu độ
   chính xác mà còn xét khả năng vận hành thực tế).

## 1.4. Phạm vi nghiên cứu

Đề tài **có** thực hiện:
- Phân loại video ở cấp độ clip (video-level binary classification).
- Trích xuất đặc trưng ngoại hình bằng CNN pretrained (transfer learning, không train CNN từ đầu).
- Trích xuất đặc trưng chuyển động bằng frame-difference và optical flow cổ điển (Farnebäck).
- Phân loại bằng SVM, Random Forest, và một temporal head nhẹ (BiLSTM) trên chuỗi đặc trưng.
- Fine-tuning có kiểm soát một kiến trúc video hiện đại (X3D-S/R(2+1)D-18) làm mô hình đối chứng.
- Đánh giá định lượng đầy đủ (accuracy đến chi phí tính toán) và định tính (CAM, phân tích lỗi).

Đề tài **không** thực hiện (nêu rõ trong Hướng phát triển, Chương 5):
- Hệ thống giám sát camera thời gian thực (real-time CCTV pipeline).
- Định vị không gian-thời gian của hành vi bạo lực trong khung hình (temporal/spatial
  localization) — đây là bài toán detection, khác với bài toán classification đang giải quyết.
- Huấn luyện CNN/3D-CNN từ đầu (from scratch).
- Triển khai sản phẩm thương mại đầy đủ (chỉ dừng ở demo kỹ thuật — xem `app/`, `src/api/`).

## 1.5. Cấu trúc báo cáo

Báo cáo gồm 5 chương: Chương 2 trình bày cơ sở lý thuyết và khảo sát các nghiên cứu liên quan;
Chương 3 mô tả chi tiết phương pháp đề xuất (kiến trúc, pipeline, công thức toán, pseudocode);
Chương 4 trình bày thiết kế thực nghiệm, kết quả (điền sau khi chạy trên dataset thật — xem ghi
chú ở [00_muc_luc.md](00_muc_luc.md)), và phân tích; Chương 5 tổng kết, nêu hạn chế và hướng phát
triển.
