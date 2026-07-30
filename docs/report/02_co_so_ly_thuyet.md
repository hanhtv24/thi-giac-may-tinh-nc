# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN

## 2.1. Bài toán phân loại video và các thách thức

**Phân loại video** (video classification) khác phân loại ảnh ở chỗ phải xử lý đồng thời thông
tin không gian (spatial — hình dạng, màu sắc, kết cấu trong một khung hình) và thông tin thời
gian (temporal — sự thay đổi giữa các khung hình liên tiếp). Đối với bài toán phát hiện bạo lực,
các thách thức chính gồm:

- **Đa dạng hành vi và nhập nhằng với hành động bình thường:** thể thao, đùa giỡn có chuyển động
  mạnh tương tự bạo lực.
- **Phụ thuộc thời gian:** một khung hình đơn lẻ không đủ để phân biệt tấn công với cử chỉ thông
  thường; cần quan sát chuỗi khung hình.
- **Biến thiên điều kiện quay:** ánh sáng, góc quay, độ phân giải, rung camera, nén ảnh mạnh (đặc
  trưng của video giám sát thật, khác với video chất lượng cao dàn dựng).
- **Che khuất và nhiều đối tượng:** trong đám đông, khó xác định ai là người thực hiện hành vi.
- **Mất cân bằng dữ liệu trong triển khai thực tế:** dù RWF-2000 cân bằng 1:1, tỉ lệ sự kiện bạo
  lực trong dữ liệu giám sát thật có thể là 1:1000 hoặc thấp hơn — một hạn chế về tính đại diện
  của benchmark cần nêu rõ khi đánh giá khả năng tổng quát hóa (xem Chương 4, mục 4.5).
- **Yêu cầu cân bằng độ chính xác và tốc độ xử lý** khi triển khai trên phần cứng giới hạn.

## 2.2. Các nghiên cứu liên quan (Related Work)

Bảng 2.1 tóm tắt các công trình tiêu biểu theo dòng thời gian, từ đặc trưng thủ công đến các kiến
trúc video hiện đại, làm cơ sở định vị đóng góp của đề tài (mục 2.5).

**Bảng 2.1. So sánh các công trình liên quan**

| # | Công trình | Dataset | Phương pháp | Accuracy (RWF-2000, nếu có) | Ưu điểm | Hạn chế |
|---|---|---|---|---|---|---|
| 1 | Nievas et al., CAIP 2011 [2] | Hockey Fight | STIP + Bag-of-Words + SVM | — (Hockey: ~90%) | Đơn giản, nhẹ | Không khai thác CNN, dataset nhỏ, dễ bão hòa |
| 2 | Hassner et al., CVPRW 2012 [3] | Violent Flows | Violent Flow Descriptor (optical flow thống kê) | — | Thời gian thực trên đám đông | Đặc trưng thủ công, kém tổng quát |
| 3 | Simonyan & Zisserman, NeurIPS 2014 [4] | UCF101/HMDB51 | Two-Stream ConvNet (RGB + Optical Flow) | — (nền tảng lý thuyết) | Đặt nền móng kiến trúc two-stream | Không thiết kế riêng cho bạo lực |
| 4 | Tran et al., ICCV 2015 [5] | Sports-1M | C3D (3D convolution) | — | Học đặc trưng không gian-thời gian trực tiếp | Chi phí tính toán cao |
| 5 | Soliman et al., 2019 [6] | RLVS (tự tạo) | CNN-LSTM | ~88% (RLVS) | Dataset RLVS cân bằng, dễ dùng | Chưa kiểm chứng trên RWF-2000 |
| 6 | Cheng, Cai & Li, ICPR 2020 [1] | **RWF-2000 (đề xuất)** | Flow Gated Network (3D-CNN + optical flow gating) | **87,25%** | Baseline chính thức của dataset đang dùng | Chi phí tính toán 3D-CNN cao |
| 7 | Sultani et al., CVPR 2018 [7] | UCF-Crime | MIL Ranking (weakly-supervised) | — | Không cần nhãn cấp frame | Bài toán khác (anomaly detection đa lớp) |
| 8 | Wu et al., ECCV 2020 [8] | XD-Violence | Đa phương thức (audio + visual) | — | Tận dụng âm thanh | Cần dữ liệu có audio |
| 9 | Islam et al., IJCNN 2021 [9] | RWF-2000 | Two-Stream Separable Conv-LSTM | ~89,75% | SOTA thời điểm công bố, nhẹ hơn 3D-CNN | Vẫn cần huấn luyện end-to-end |
| 10 | Feichtenhofer, CVPR 2020 [10] | Kinetics-400 | X3D (kiến trúc video hiệu quả) | — (nền tảng, dùng làm mô hình đối chứng ở Chương 4) | Cân bằng tốt Accuracy/FLOPs | Cần fine-tune cho domain giám sát |
| 11 | Senadeera et al., CVPRW 2024 [11] | RWF-2000 | CUE-Net (UniformerV2 + attention hiệu quả) | SOTA gần nhất | Kiến trúc attention hiện đại | Phức tạp, cần GPU mạnh |
| 12 | (Subgroup analysis), 2025 [12] | RWF-2000 | Phân tích theo nhóm nhỏ trong khung hình | 87,2% | Gần SOTA, có khả năng định vị | Phức tạp hơn baseline appearance-only |

**Khoảng trống nghiên cứu** mà các công trình trên chưa trả lời trực tiếp, và là chỗ đề tài này
đóng góp: phần lớn công trình SOTA (hàng 6, 9, 11, 12) đạt độ chính xác cao bằng kiến trúc phức
tạp (3D-CNN, attention), nhưng **không định lượng rõ mức đóng góp biên (marginal contribution)**
của riêng thành phần chuyển động khi so với một baseline appearance-only *cùng backbone, cùng
pipeline*, và **không đi kèm phân tích chi phí tính toán trên CPU** — điều quan trọng cho các kịch
bản triển khai không có GPU chuyên dụng (ví dụ camera edge, máy chủ vừa và nhỏ). Đây chính là hai
trục mà đề tài tập trung: (a) ablation có kiểm soát appearance-only → +motion → +temporal head
trên cùng một pipeline, và (b) đo lường Accuracy–FPS–model size một cách hệ thống.

## 2.3. Thuật toán Machine Learning cổ điển

### 2.3.1. Support Vector Machine (SVM)

SVM (Vapnik & Cortes, 1995 [13]) tìm siêu phẳng phân tách tối ưu giữa hai lớp bằng cách tối đa hóa
biên (margin) — khoảng cách từ siêu phẳng đến các điểm dữ liệu gần nhất (support vector). Với dữ
liệu không phân tách tuyến tính, bài toán tối ưu (soft-margin, dạng nguyên thủy) là:

```
min_{w,b,ξ}  (1/2)‖w‖² + C·Σᵢ ξᵢ
subject to   yᵢ(w·xᵢ + b) ≥ 1 − ξᵢ,   ξᵢ ≥ 0,  ∀i
```

trong đó `C` điều chỉnh đánh đổi giữa độ rộng biên và số điểm bị phân loại sai. Với kernel phi
tuyến (RBF), quyết định phân loại có dạng:

```
f(x) = sign( Σᵢ αᵢ yᵢ K(xᵢ, x) + b ),   K(xᵢ, x) = exp(−γ‖xᵢ − x‖²)
```

Trong đề tài, SVM được dùng làm bộ phân loại trên vector đặc trưng CNN đã trích xuất (không xử lý
video thô), với `StandardScaler` đứng trước để chuẩn hóa scale (bắt buộc với SVM vì margin nhạy
với thang đo của từng chiều đặc trưng) và `probability=True` để có `predict_proba` phục vụ dự đoán
cấp video theo xác suất trung bình (mean probability) thay vì bỏ phiếu đa số (majority voting).

**Ưu điểm:** hiệu quả với dữ liệu chiều cao (1280–2560 chiều ở đây), khái quát hóa tốt khi số mẫu
huấn luyện không quá lớn (1600 video). **Nhược điểm:** không tự học đặc trưng, phụ thuộc hoàn toàn
vào chất lượng đặc trưng đầu vào (CNN + motion) — đây là lý do dòng chuyển động (mục 3.4) quan
trọng: SVM không thể tự suy ra chuyển động nếu đặc trưng đầu vào không mã hóa nó.

### 2.3.2. Decision Tree

Decision Tree phân chia không gian đặc trưng bằng các luật ngưỡng đơn biến, chọn điểm chia tại mỗi
nút để tối thiểu hóa độ tạp (impurity), thường dùng Gini impurity:

```
Gini(t) = 1 − Σ_c p(c|t)²
```

hoặc entropy: `H(t) = − Σ_c p(c|t) log₂ p(c|t)`, với `p(c|t)` là tỉ lệ mẫu lớp `c` tại nút `t`. Cây
đơn dễ overfit (cây đủ sâu khớp hoàn toàn tập huấn luyện) — đây là động lực cho Random Forest.

### 2.3.3. Random Forest

Random Forest (Breiman, 2001 [14]) là phương pháp ensemble: huấn luyện `N` cây quyết định độc lập
trên các tập con bootstrap (lấy mẫu có hoàn lại từ tập huấn luyện) và tập đặc trưng ngẫu nhiên tại
mỗi lần chia nút, sau đó tổng hợp bằng bỏ phiếu đa số (bagging):

```
ŷ = mode{ h₁(x), h₂(x), …, h_N(x) }
```

Việc lấy mẫu ngẫu nhiên cả về dữ liệu và đặc trưng giảm tương quan giữa các cây, giúp giảm phương
sai (variance) của mô hình tổng hợp so với một cây đơn, dù độ chệch (bias) của mỗi cây gần như
không đổi. Random Forest còn cung cấp `feature_importances_` — được tận dụng trong đề tài để xấp
xỉ Class Activation Map khi không dùng kernel tuyến tính (xem `scripts/class_activation_map.py`).

**So sánh SVM vs Random Forest trong bài toán này:** cả hai đều là "bộ phân loại đóng băng" phía
sau một CNN backbone cố định — điểm khác biệt về hiệu năng giữa chúng (Chương 4, Bảng 4.1) phản
ánh cách mỗi thuật toán khai thác không gian đặc trưng 1280–2560 chiều, không phản ánh khả năng
học đặc trưng (cả hai đều không có khả năng đó).

## 2.4. Kiến trúc Deep Learning cho video

### 2.4.1. CNN và Transfer Learning

Convolutional Neural Network học các bộ lọc (filter) cục bộ qua nhiều lớp, mỗi lớp có "trường tiếp
nhận" (receptive field) tăng dần, cho phép mã hóa đặc trưng từ cạnh/texture cấp thấp đến đối tượng
cấp cao. **MobileNetV2** [15] dùng depthwise separable convolution (tách convolution chuẩn thành
depthwise + pointwise), giảm số phép tính so với convolution chuẩn từ `O(D_K² · M · N · D_F²)`
xuống `O(D_K² · M · D_F² + M · N · D_F²)` (với `D_K` kích thước kernel, `M, N` số kênh vào/ra,
`D_F` kích thước feature map), phù hợp chạy trên CPU/thiết bị biên. Trong đề tài, MobileNetV2
pretrained trên ImageNet được dùng làm feature extractor đóng băng (`include_top=False,
pooling='avg'`) — đúng tinh thần **transfer learning**: tận dụng đặc trưng thị giác tổng quát đã
học từ 1,2 triệu ảnh, không train lại từ đầu.

### 2.4.2. 3D-CNN

3D-CNN (C3D [5], I3D [16]) mở rộng convolution 2D thêm chiều thời gian, học trực tiếp đặc trưng
không gian-thời gian từ khối video thô (clip) thay vì xử lý từng frame rồi tổng hợp sau. Chi phí
tính toán cao hơn đáng kể so với 2D-CNN + tổng hợp hậu kỳ — đây là lý do đề tài chọn hướng
appearance+motion 2D (rẻ hơn) làm phương pháp chính, và chỉ dùng một kiến trúc video hiện đại
(X3D-S, biến thể nhẹ của họ 3D-CNN, Chương 3 mục 3.5.4) làm mô hình đối chứng.

### 2.4.3. Two-Stream Network

Simonyan & Zisserman [4] đề xuất kiến trúc hai luồng độc lập: một CNN xử lý RGB (không gian), một
CNN xử lý optical flow xếp chồng (thời gian), kết hợp điểm số ở tầng cuối (late fusion). Đây chính
là **nguyên mẫu lý thuyết cho phương pháp chính của đề tài** (Chương 3, mục 3.4): thay vì huấn
luyện hai CNN riêng biệt (tốn kém), đề tài dùng **chung một backbone đóng băng** cho cả ảnh RGB và
ảnh biểu diễn chuyển động (frame-difference hoặc optical-flow-as-image), rồi nối (concatenate) hai
vector đặc trưng trước khi đưa vào bộ phân loại — một biến thể "two-stream nhẹ", phù hợp ràng buộc
tính toán trên CPU của đề tài (không train CNN từ đầu, không cần hai backbone riêng).

### 2.4.4. Video Transformer và các kiến trúc hiện đại

TimeSformer [17], Video Swin Transformer [18], VideoMAE [19] áp dụng cơ chế self-attention cho
chuỗi patch không gian-thời gian, đạt SOTA trên các benchmark action recognition lớn (Kinetics).
X3D [10] và R(2+1)D [20] là các kiến trúc CNN video hiệu quả hơn (ít FLOPs hơn I3D/C3D ở cùng độ
chính xác), phù hợp fine-tune trên tập dữ liệu vừa (RWF-2000, 2000 clip) mà không cần huấn luyện
lại từ đầu. Đề tài chọn X3D-S/R(2+1)D-18 (pretrained Kinetics-400) làm mô hình đối chứng cận SOTA
(Chương 4) — không phải trọng tâm chính, mà là điểm neo để đánh giá khoảng cách giữa pipeline nhẹ
(appearance+motion trên CNN 2D đóng băng) và một kiến trúc video "đúng nghĩa" được fine-tune.

## 2.5. Khoảng trống nghiên cứu và định vị đề tài

Tổng hợp mục 2.2–2.4, đề tài định vị như sau:

- Không cạnh tranh SOTA tuyệt đối (CUE-Net, X3D fine-tuned đầy đủ) — các phương pháp đó cần GPU
  mạnh và huấn luyện end-to-end.
- Đóng góp là **định lượng có kiểm soát**: trên cùng một backbone CNN đóng băng, cùng pipeline,
  đo chính xác mức tăng hiệu năng khi đi từ appearance-only → +motion (two-stream nhẹ) →
  +temporal head học được, đối chiếu với baseline gốc (87,25%) và một mô hình fine-tune X3D làm
  điểm neo trên.
- Bổ sung góc phân tích chi phí (FPS, model size, memory) hiếm khi được báo cáo đầy đủ trong các
  công trình tập trung thuần vào độ chính xác, phù hợp định hướng ứng dụng của ngành Hệ thống
  Thông tin.
