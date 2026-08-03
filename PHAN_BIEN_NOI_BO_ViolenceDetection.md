# PHẢN BIỆN NỘI BỘ — ĐỀ TÀI "PHÁT HIỆN BẠO LỰC TRONG VIDEO"

**Môn:** Thị giác Máy tính Nâng cao — Thạc sĩ Hệ thống Thông tin
**Nhóm:** 6 (M25CQHT01) — 6 thành viên
**GVHD:** PGS.TS. Phạm Văn Cường
**Thời điểm review:** T-1 tháng trước báo cáo chính thức
**Ngày review:** 30/07/2026

---

## 0. TÀI LIỆU ĐÃ ĐỌC (và những gì KHÔNG có)

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Source code | ✅ Đã đọc toàn bộ | `github.com/longlouis1222/violence-detection`, 2 commit (25–26/07/2026), 36 file, 1.268 dòng Python |
| Báo cáo Word | ✅ Đã đọc toàn bộ | 338 đoạn text, 11 ảnh, 2 bảng — **dừng ở mục 2.2.2** |
| Notebook (6 file) | ✅ Đã đọc | **Tất cả `execution_count = null`, 0 output → chưa từng chạy** |
| Dataset | ✅ Đã tra cứu | RWF-2000 (Kaggle mirror `daniazehra`) — chưa thấy bằng chứng đã tải/dùng |
| Kết quả thực nghiệm | ❌ **KHÔNG CÓ** | Không có file metric, model, figure nào trong repo (bị `.gitignore` loại) |
| Slide | ❌ **KHÔNG CÓ** | Không được cung cấp |
| Video demo | ❌ **KHÔNG CÓ** | Không được cung cấp |

> **Kết luận đọc tài liệu:** Đề tài hiện đang ở trạng thái **"khung sườn + lý thuyết"**, chưa có bất kỳ con số thực nghiệm nào. Toàn bộ phần đánh giá dưới đây dựa trên bằng chứng trích dẫn cụ thể từ file/dòng code.

---

## 1. ĐỀ TÀI

### Điểm: ★★☆☆☆ (2/5)

**Bài toán thì đúng, nhưng cách tiếp cận thì dưới chuẩn Thạc sĩ.**

| Tiêu chí | Đánh giá | Bằng chứng |
|---|---|---|
| Phù hợp môn Advanced CV? | **Bài toán: CÓ. Phương pháp: KHÔNG.** | Video Classification là bài toán CV chính danh. Nhưng pipeline thực tế là *MobileNetV2 đóng băng → mean-pool → SVM/RF*, tức là công thức "CNN-as-feature-extractor + classic ML" của khoảng **2014–2016**. Không có một thành phần nào thuộc phạm vi "Nâng cao" (3D-CNN, two-stream, temporal attention, video transformer, self-supervised). |
| Đúng trình độ Thạc sĩ? | **KHÔNG** | Đây là mức đồ án tốt nghiệp Đại học khá. File `setup.md` (được commit vào repo) ghi rõ: *"đề tài nhỏ kết thúc môn **Data Mining** với thời gian khoảng **5 ngày**"* và liệt kê danh sách **KHÔNG triển khai**: `CNN-LSTM`, `Object detection`, `Custom CNN training`. Nói cách khác, đề tài **được thiết kế có chủ đích để loại bỏ toàn bộ phần khó của Computer Vision**. |
| Quá đơn giản? | **CÓ, nghiêm trọng** | Trung bình 16 frame → 16 vector 1280-d → lấy trung bình → 1 vector 1280-d → SVM. Toàn bộ thông tin **chuyển động** — thứ duy nhất phân biệt "đánh nhau" với "hai người đứng gần nhau" — bị **triệt tiêu hoàn toàn** bởi phép mean-pooling. |
| Demo paper hay có đóng góp? | **Không phải cả hai** | Không tái lập paper nào (không so sánh với Flow Gated Network của chính tác giả RWF-2000). Không có đóng góp. Không có ablation. Không có giả thuyết nghiên cứu. |
| Tính ứng dụng thực tế? | **Tiềm năng cao, hiện thực bằng 0** | `README.md` dòng 264 tự khai: *"does not include real-time CCTV, web API, Docker, or YOLO"*. Không có gì để triển khai. |
| Tính nghiên cứu? | **0/10** | Không có câu hỏi nghiên cứu, không có biến độc lập/phụ thuộc, không có thí nghiệm đối chứng. |
| Tính mới? | **0/10** | Baseline appearance-only trên RWF-2000 đã được chính paper gốc (Cheng et al., ICPR 2020) báo cáo và chứng minh là yếu. |
| Mở rộng thành bài báo? | **Không ở dạng hiện tại.** Có thể, nếu tái định hướng (xem §15.3) | |

**Nhận xét thẳng:** Đề tài đang bị "lệch môn". Bằng chứng `setup.md` cho thấy project được sinh ra cho môn Data Mining rồi mang sang môn Thị giác Máy tính Nâng cao. `README.md` dòng 3 vẫn ghi nguyên: *"Project MVP for a **Data Mining** course topic"*. Hội đồng chỉ cần mở README là thấy.

**Đề xuất tái định vị đề tài (giữ nguyên dataset, giữ nguyên công sức đã bỏ ra):**

> **"Khảo sát vai trò của đặc trưng thời gian trong phát hiện bạo lực: từ frozen-CNN baseline đến two-stream và video transformer trên RWF-2000, dưới ràng buộc chi phí tính toán"**

Cách này biến pipeline hiện tại thành **baseline chính đáng (điểm mốc thấp nhất trong bảng so sánh)** thay vì thành sản phẩm cuối — vừa cứu được toàn bộ code đã viết, vừa tạo ra trục nghiên cứu thực sự.

---

## 2. MỤC TIÊU NGHIÊN CỨU

Mục 1.2 báo cáo hiện viết:

> *"...áp dụng các **mô hình học sâu** để phân loại video thành hai nhóm... đánh giá hiệu quả của mô hình thông qua các tiêu chí như độ chính xác, khả năng nhận diện và **thời gian xử lý**."*

Mục 1.3 viết:

> *"...các mô hình học máy/học sâu như **CNN, RNN, LSTM hoặc các mô hình kết hợp CNN-LSTM**..."*

| Kiểm tra | Kết quả |
|---|---|
| Rõ ràng? | ❌ Toàn từ chung chung: "nghiên cứu", "tìm hiểu", "góp phần". Không có một mệnh đề nào kiểm chứng được. |
| Đo lường được? | ❌ Không có ngưỡng mục tiêu. "Độ chính xác cao" là bao nhiêu? 70%? 87%? |
| Khả thi? | ⚠️ Mục tiêu viết ra thì khả thi, nhưng **KHÔNG khớp với code**. |
| Quá rộng? | ❌ **CÓ — và đây là mâu thuẫn học thuật nghiêm trọng.** Báo cáo hứa CNN/RNN/LSTM/CNN-LSTM; `setup.md` dòng 704–714 ghi rõ **"Không triển khai: CNN-LSTM"**; code không có một dòng RNN/LSTM nào. **Hội đồng sẽ bắt lỗi này trong 2 phút.** |
| Quá hẹp? | ❌ Ngược lại: quá rộng trên giấy, quá hẹp trong code. |
| Đo "thời gian xử lý"? | ❌ Hứa trong 1.2 nhưng **không có một dòng code nào đo latency/FPS**. |

**Mục tiêu PHẢI LOẠI BỎ:**
1. "Áp dụng các mô hình học sâu" (1.2) — sai sự thật với code hiện tại. Hoặc bỏ, hoặc phải làm thật.
2. "RNN, LSTM, CNN-LSTM" (1.3) — bỏ hoặc chuyển xuống "Hướng phát triển".
3. "phát hiện đối tượng" (1.3) — không có object detection trong code.

**Mục tiêu PHẢI BỔ SUNG (viết lại theo dạng SMART, đây là bản mẫu để copy):**

> **MT1.** Xây dựng và đánh giá baseline appearance-only (MobileNetV2 frozen + mean-pooling + SVM/RF) trên bộ RWF-2000 theo split chuẩn 1600/400, báo cáo Accuracy, Precision, Recall, F1, ROC-AUC của lớp Violence.
> **MT2.** Định lượng mức đóng góp của **đặc trưng thời gian** bằng cách bổ sung nhánh chuyển động (frame-difference và Farnebäck optical flow) và so sánh late-fusion với baseline; giả thuyết: cải thiện ≥ 8 điểm % Accuracy.
> **MT3.** So sánh với ít nhất một mô hình video hiện đại (X3D-S hoặc R(2+1)D-18 pretrained Kinetics-400) và với kết quả công bố của Flow Gated Network (87,25%).
> **MT4.** Thực hiện ablation trên: số frame lấy mẫu (8/16/32), backbone (MobileNetV2 vs ResNet50), chiến lược tổng hợp (mean/max/mean+std/LSTM head).
> **MT5.** Đo chi phí triển khai: inference time/video, FPS trên CPU, model size (MB), peak RAM — lập biểu đồ Accuracy–FPS trade-off.
> **MT6.** Đánh giá khả năng tổng quát hóa xuyên tập: huấn luyện trên RWF-2000, kiểm thử zero-shot trên RLVS hoặc Hockey Fight.

6 mục tiêu này vừa khả thi trong 4 tuần, vừa đủ để bảo vệ trước một hội đồng khó tính.

---

## 3. TỔNG QUAN NGHIÊN CỨU

### Đánh giá: 🔴 **KHÔNG TỒN TẠI**

**Đây là lỗi nghiêm trọng nhất về mặt học thuật.**

Bằng chứng cứng:
- Toàn bộ báo cáo (338 đoạn) **không có một trích dẫn nào** dạng `[1]`, `(Cheng et al., 2020)`, hay tương đương.
- **Không có mục "Tài liệu tham khảo"** trong phần thân (mục lục có liệt kê, nhưng nội dung dừng ở 2.2.2).
- **Không có chương/mục "Related Work" hoặc "Các nghiên cứu liên quan"** trong mục lục.
- Chỉ có **1 chú thích hình duy nhất** ("Hình 2.1") cho **10 ảnh nhúng** → 9 hình không số, không caption, không nguồn.
- `image4.png` là hình minh họa kernel trick SVM (Input Space → Feature Space) — hình kinh điển lấy từ tài liệu khác, **không ghi nguồn** → rủi ro đạo văn hình ảnh.
- `image3.png` (infographic Random Forest tiếng Anh), `image1.png` (ảnh chụp cảnh bạo lực học đường) — **không nguồn**.

Với một báo cáo Thạc sĩ, thiếu hoàn toàn phần tổng quan + tài liệu tham khảo là **đủ điều kiện đánh trượt hoặc yêu cầu làm lại** ở nhiều hội đồng.

### 3.1 Paper BẮT BUỘC phải khảo sát (tối thiểu 20, dưới đây là 22 gợi ý)

**Nền tảng bài toán & dataset (bắt buộc tuyệt đối):**
1. Cheng, Cai, Li — *RWF-2000: An Open Large Scale Video Database for Violence Detection*, ICPR 2020. [arXiv:1911.05913](https://arxiv.org/abs/1911.05913) — **Đây là paper của chính dataset bạn dùng. Không trích dẫn = lỗi không thể bào chữa.** Baseline Flow Gated Network: **87,25%**.
2. Nievas et al. — *Violence Detection in Video Using Computer Vision Techniques*, CAIP 2011 (Hockey Fight dataset).
3. Hassner, Itcher, Kliper-Gross — *Violent Flows: Real-Time Detection of Violent Crowd Behavior*, CVPRW 2012.
4. Soliman et al. — *Violence Recognition from Videos using Deep Learning Techniques*, 2019 (RLVS dataset).
5. Sultani, Chen, Shah — *Real-world Anomaly Detection in Surveillance Videos*, CVPR 2018 (UCF-Crime, weakly-supervised).
6. Wu et al. — *Not only Look, but also Listen: Learning Multimodal Violence Detection under Weak Supervision*, ECCV 2020 (XD-Violence).

**Khảo sát tổng quan (dùng để viết Chương 2 nhanh và đúng):**
7. Omarov et al. / Ullah et al. — *An Overview of Violence Detection Techniques: Current Challenges and Future Directions*, [arXiv:2209.11680](https://arxiv.org/pdf/2209.11680). **Đọc file này trước tiên — nó cho bạn nguyên bộ khung Related Work.**

**Kiến trúc video hiện đại (phần "Nâng cao" mà đề tài đang thiếu):**
8. Simonyan & Zisserman — *Two-Stream Convolutional Networks for Action Recognition in Videos*, NeurIPS 2014.
9. Tran et al. — *Learning Spatiotemporal Features with 3D Convolutional Networks (C3D)*, ICCV 2015.
10. Carreira & Zisserman — *Quo Vadis, Action Recognition? (I3D)*, CVPR 2017.
11. Tran et al. — *A Closer Look at Spatiotemporal Convolutions (R(2+1)D)*, CVPR 2018.
12. Feichtenhofer et al. — *SlowFast Networks for Video Recognition*, ICCV 2019.
13. Feichtenhofer — *X3D: Expanding Architectures for Efficient Video Recognition*, CVPR 2020. **← khuyến nghị mạnh: nhẹ, chạy được, mạnh.**
14. Bertasius et al. — *Is Space-Time Attention All You Need for Video Understanding? (TimeSformer)*, ICML 2021.
15. Liu et al. — *Video Swin Transformer*, CVPR 2022.
16. Tong et al. — *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*, NeurIPS 2022.

**SOTA chuyên biệt cho violence detection (3–5 năm gần đây — phần đề tài đang trống hoàn toàn):**
17. Islam et al. — *Efficient Two-Stream Network for Violence Detection Using Separable Convolutional LSTM*, IJCNN 2021 (~89,75% trên RWF-2000). [GitHub](https://github.com/zahid58/TwoStreamSepConvLSTM_ViolenceDetection)
18. Senadeera et al. — *CUE-Net: Violence Detection Video Analytics with Spatial Cropping, Enhanced UniformerV2 and Modified Efficient Additive Attention*, CVPRW 2024. [arXiv:2404.18952](https://arxiv.org/pdf/2404.18952) — SOTA gần nhất trên RWF-2000.
19. *Two-stream Multi-dimensional Convolutional Network for Real-time Violence Detection*, [arXiv:2211.04255](https://arxiv.org/pdf/2211.04255).
20. *Streamlining Video Analysis for Efficient Violence Detection*, 2024, [arXiv:2412.02127](https://arxiv.org/html/2412.02127v1).
21. *Real-time violence detection and localization through subgroup analysis*, 2025 (87,2% RWF-2000). [PMC11821796](https://pmc.ncbi.nlm.nih.gov/articles/PMC11821796/)
22. Zanella et al. / Wu et al. — VadCLIP / LAVAD: *CLIP & VLM cho Video Anomaly Detection*, AAAI/CVPR 2024 — hướng zero-shot, rất "ăn điểm mới".

### 3.2 Dataset nên bổ sung
| Dataset | Quy mô | Vai trò đề xuất |
|---|---|---|
| **RWF-2000** | 2.000 clip × 5s @30fps, 1600/400 | Bộ chính (đang dùng) |
| **RLVS** (Real Life Violence Situations) | 2.000 clip | **Cross-dataset test** — điểm cộng lớn |
| **Hockey Fight** | 1.000 clip | Sanity check, dễ (SOTA ~99%) |
| **Movies Fight** | 200 clip | Sanity check |
| **Violent Flows** | 246 clip | Bạo lực đám đông |
| **XD-Violence** | 4.754 video, đa phương thức | Hướng mở rộng (audio+visual) |
| **UCF-Crime** | 1.900 video dài | Weakly-supervised, hướng mở rộng |

### 3.3 Benchmark & Framework cần dùng
- **PyTorchVideo** (Meta) — X3D/SlowFast/R(2+1)D pretrained sẵn, API 5 dòng.
- **MMAction2** (OpenMMLab) — chuẩn benchmark action recognition, có config sẵn cho RWF-style datasets.
- **torchvision.models.video** — `r3d_18`, `mc3_18`, `r2plus1d_18` pretrained Kinetics-400, dùng được ngay.
- **timm** — backbone 2D.
- **pytorch-grad-cam** — sinh Grad-CAM để phân tích định tính (§8).
- **RWF-2000 official repo:** [mchengny/RWF2000-Video-Database-for-Violence-Detection](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) — **lấy split gốc ở đây, đừng tin mirror Kaggle mà không kiểm tra**.

---

## 4. PHƯƠNG PHÁP

### 4.1 Trạng thái code: 🔴 **PROJECT KHÔNG CHẠY ĐƯỢC**

Đây là phát hiện quan trọng nhất về mặt kỹ thuật. Tôi đã quét tĩnh toàn bộ AST của repo:

**Các module bị import nhưng KHÔNG TỒN TẠI trong repository:**

| File import | Module bị thiếu |
|---|---|
| `main.py:6` | `src.data.dataset` ❌ |
| `src/pipeline/extract_features.py:13` | `src.data.dataset` ❌ |
| `src/pipeline/train.py:12–13` | `src.models.random_forest_model`, `src.models.svm_model` ❌ |
| `src/pipeline/predict.py:12–13` | `src.models.random_forest_model`, `src.models.svm_model` ❌ |
| `scripts/prepare_dataset.py:1` | `src.data.dataset` ❌ |
| `tests/test_dataset.py:3` | `src.data.dataset` ❌ |
| `tests/test_feature_extractor.py:6` | `src.data.dataset` ❌ |
| `tests/test_video_loader_and_frame_extractor.py:5` | `src.data.video_loader` ❌ |

Thư mục `src/data/` và `src/models/` **hoàn toàn không tồn tại** trong repo (đã kiểm tra qua GitHub Trees API và qua `git clone` — chỉ có 1 branch `main`, 2 commit).

**Hệ quả trực tiếp:**
- `python main.py explore` → `ModuleNotFoundError: No module named 'src.data'` **ngay dòng import đầu tiên**.
- **Không một lệnh CLI nào trong README chạy được.** Cả 6 lệnh đều chết.
- **4/6 file test không collect được.** Chỉ `tests/test_frame_extractor.py` có khả năng chạy.
- `HOW_TO_RUN.md` dòng 171–173 khẳng định: *"Kết quả hiện tại của project là: **9 tests pass**"* → **Đây là tuyên bố SAI SỰ THẬT.** Nếu hội đồng yêu cầu chạy `pytest` tại chỗ, đề tài sẽ sụp đổ ngay trên bàn bảo vệ.

**Nguyên nhân nhiều khả năng:** `.gitignore` hoặc thao tác commit đã bỏ sót; hoặc code được sinh theo từng phase và phase 1 chưa được commit. Dù nguyên nhân là gì, **repo hiện tại là repo chết**.

### 4.2 Lỗi phương pháp luận: Train/Inference mismatch 🔴

Ngay cả khi khôi phục được các module thiếu, pipeline vẫn **sai về mặt thống kê**:

```
HUẤN LUYỆN  (src/pipeline/extract_features.py:98)
  frames (16×224×224×3) → CNN → (16, 1280) → .mean(axis=0) → (1280,)  ← 1 mẫu / video
  → SVM.fit(X_train)                              [X_train: (N_video, 1280)]

SUY LUẬN    (src/pipeline/predict.py:63)
  frames (16×224×224×3) → CNN → (16, 1280)  ← KHÔNG mean-pool
  → SVM.predict_proba(features)                   [features: (16, 1280)]
  → np.mean(frame_probabilities)                  (predict.py:68)
```

Model được `fit` trên **vector trung bình**, nhưng lúc `predict` lại được cho ăn **vector từng frame riêng lẻ**. Hai phân phối này khác nhau căn bản: mean-pooling làm **phương sai giảm khoảng 16 lần**. Chiều vector khớp (1280) nên **không crash** — nó chỉ âm thầm cho kết quả sai. Đây đúng là loại lỗi mà hội đồng CV giỏi sẽ moi ra.

Đáng chú ý: `setup.md` mục 9 (dòng 378–406) mô tả đúng quy trình mong muốn (predict từng frame → aggregate), nhưng phần training lại được cài đặt ở mức video. **Hai đầu không khớp nhau.**

**Cách sửa (chọn 1, phải nhất quán):**
- **(A) Video-level nhất quán:** predict cũng mean-pool 16 frame thành 1 vector rồi mới `predict_proba`. Đơn giản nhất, đúng ngay.
- **(B) Frame-level nhất quán:** train ở mức frame (mỗi frame là 1 mẫu, nhãn kế thừa từ video), rồi aggregate lúc predict. **Cảnh báo:** cách này gây leakage nếu split ngẫu nhiên theo frame — bắt buộc phải `GroupKFold`/split theo `video_id`. `setup.md` dòng 293–299 đã cảnh báo đúng điểm này.

Khuyến nghị: **(A)**, và trong báo cáo trình bày (B) như một ablation.

### 4.3 Khuyết tật cốt lõi: KHÔNG CÓ MÔ HÌNH THỜI GIAN 🔴

`extract_video_feature()` = `frame_features.mean(axis=0)` (cnn_extractor.py:121).

Phép trung bình này **bất biến với hoán vị thứ tự frame**. Nghĩa là:
- Video đánh nhau chiếu xuôi và chiếu ngược → **feature vector giống hệt nhau**.
- Video 2 người đứng gần nhau bất động và video 2 người đấm nhau tại cùng bối cảnh → feature gần như trùng nhau.

Mà "bạo lực" **được định nghĩa bởi chuyển động**. Chính bản báo cáo mục 2.1.2b đã viết rất chuẩn:

> *"một hình ảnh chỉ thể hiện một người giơ tay chưa đủ để xác định đó là hành vi tấn công hay một hành động thông thường. Hệ thống cần quan sát quá trình chuyển động trước và sau đó..."*

**Báo cáo tự bác bỏ phương pháp của chính mình.** Hội đồng chắc chắn sẽ chỉ ra đoạn này.

Thêm nữa, RWF-2000 được thiết kế **có chủ đích** để loại bỏ manh mối appearance (video giám sát thật, bối cảnh tương đồng giữa 2 lớp). Dự đoán của tôi: pipeline hiện tại sẽ đạt khoảng **62–72% Accuracy**, so với **87,25%** của baseline paper gốc — tức **kém hơn baseline gốc khoảng 15–25 điểm %**.

### 4.4 Diagram trong báo cáo KHÔNG khớp với code 🔴

Hai hình kiến trúc trong báo cáo (`image7.png` — sơ đồ SVM, `image8.png` — sơ đồ Random Forest) mô tả một hệ thống có:
- "ĐẶC TRƯNG CHUYỂN ĐỘNG (TEMPORAL, e.g., **Optical Flow**)"
- "SỬ DỤNG MÔ HÌNH NHƯ CNN, **3D-CNN** HOẶC **SIFT**"
- "BIỂU DIỄN VECTƠ TẬP TRUNG (e.g., **Bag of Visual Words, PCA**)"
- "CẮT CLIP (CLIP SEGMENTATION)", "CHUYỂN **GRAYSCALE/HSV**"

**Không một thành phần nào trong số này tồn tại trong code.** Không Optical Flow, không 3D-CNN, không SIFT, không BoVW, không PCA, không clip segmentation, không grayscale/HSV conversion. Đây là **mô tả sai sản phẩm** — lỗi học thuật nặng.

Ngoài ra `image8.png` còn chứa **lỗi số học nội tại**: khối "Majority Voting" ghi `0.12%`, khối "Average Probability" ghi `(0.8+0.3+…+0.2)/N`, kết quả cuối ghi đồng thời `0.72` và `37.5%`. Ba con số này mâu thuẫn nhau. Hình này trông giống ảnh sinh bằng AI và **không được kiểm chứng**.

### 4.5 Các lỗi kỹ thuật khác trong code

| # | Vấn đề | Vị trí | Mức |
|---|---|---|---|
| 1 | `scripts/extract_frames.py`, `extract_features.py`, `predict_video.py`, `train_models.py` — **4 file giống hệt nhau, cùng 62 byte**, nội dung chỉ là `from main import main`. Không có logic riêng, không parse được subcommand tương ứng. README dòng 205 gọi chúng là "thin wrappers" — thực chất là **file rác**. | `scripts/` | 🟠 |
| 2 | `FrameExtractor.sample_frames` **decode tuần tự toàn bộ video** (`while True: cap.read()`) thay vì `cap.set(CAP_PROP_POS_FRAMES, idx)`. Với 2.000 video × 150 frame = 300.000 frame decode thừa. Chậm gấp ~9 lần mức cần thiết. | `frame_extractor.py:35–49` | 🟠 |
| 3 | `total = int(cap.get(CAP_PROP_FRAME_COUNT) or 0)`; nếu codec trả 0 → `return []` **âm thầm bỏ qua video**, chỉ log warning. Với dataset 2.000 video, bạn sẽ không biết đã mất bao nhiêu mẫu. Cần đếm và báo cáo số video bị loại. | `frame_extractor.py:25–28` | 🟠 |
| 4 | `np.linspace(0, total-1, 16)` → `set(indices)`. Video < 16 frame sẽ sinh index trùng, sau `set()` còn **ít hơn 16 frame** mà không có cảnh báo → số frame biến thiên giữa các video. | `frame_extractor.py:29–31` | 🟢 |
| 5 | `cv2.resize(frame, (224,224))` **không giữ tỉ lệ khung hình**. RWF-2000 có độ phân giải rất đa dạng → méo hình học khác nhau giữa các video, tạo bias giả. Nên dùng resize-shortest-side + center-crop. | `frame_extractor.py:42` | 🟠 |
| 6 | `cmd_extract_frames` khởi tạo `FrameExtractor` ở dòng 33 rồi **không dùng**, tạo lại instance mới trong vòng lặp (dòng 44). Code thừa. | `main.py:33` | 🟢 |
| 7 | `evaluate_models_from_features` load `train_features`, tính `y_train`, rồi **không bao giờ dùng** (dead code dòng 130–131). Hệ quả thật: **không có metric trên tập train → không thể chẩn đoán overfitting**. | `train.py:125–133` | 🟠 |
| 8 | Không có `class_weight`, không có `GridSearchCV`, không có cross-validation. SVC chạy default `C=1.0, kernel='rbf', gamma='scale'` trên không gian 1280 chiều — **gần như chắc chắn dưới tối ưu**. | `train.py:98–99` | 🔴 |
| 9 | `predict_proba` của SVC chỉ tồn tại khi `probability=True`. Không kiểm chứng được vì `src/models/svm_model.py` **không tồn tại**. Nếu thiếu flag này → `predict.py:32` ném `AttributeError`. | — | 🟠 |
| 10 | Không set seed cho `numpy`/`random` toàn cục. `random_state=42` chỉ truyền vào model. Reproducibility không đầy đủ. | `train.py` | 🟢 |
| 11 | Config `test_size: 0.2` khai báo nhưng **không được dùng ở đâu** (split đến từ cấu trúc thư mục). Config gây hiểu nhầm. | `config.yaml:19` | 🟢 |
| 12 | `FakeModel` sinh **feature ngẫu nhiên** (`np.random.rand`) nằm trong code production (`extract_features.py:21–27`). Nếu ai đó bật `use_fake_backend=True`, pipeline chạy trơn tru và cho ra kết quả **hoàn toàn vô nghĩa mà không báo lỗi**. Rất nguy hiểm khi demo. | `extract_features.py:21` | 🟠 |
| 13 | Cấu trúc RWF-2000 gốc là `train/` + **`val/`**, không phải `test/`. Config đang trỏ `data/raw/test`. Cần đổi tên và **nói rõ trong báo cáo rằng `val` được dùng làm test set**. | `config.yaml:3` | 🟠 |

### 4.6 Hướng cải tiến phương pháp (theo thứ tự ưu tiên)

**Cấp 1 — BẮT BUỘC để có đề tài (tuần 1–2):**
1. Khôi phục `src/data/dataset.py`, `src/data/video_loader.py`, `src/models/svm_model.py`, `src/models/random_forest_model.py`. Chạy `pytest` xanh thật.
2. Sửa train/inference mismatch (phương án A).
3. Chạy full pipeline trên RWF-2000 → **có bộ số thật đầu tiên**.

**Cấp 2 — Đóng góp nghiên cứu thực sự (tuần 2–3):** *(đây là phần cứu đề tài)*
4. **Nhánh chuyển động (motion stream):** với 16 frame, tính frame-difference `|f_t − f_{t−1}|` và Farnebäck optical flow (`cv2.calcOpticalFlowFarneback`), đưa qua cùng MobileNetV2 → vector 1280-d thứ hai. Concat [appearance‖motion] = 2560-d → SVM. **Chạy được trên CPU, chi phí thấp, hiệu quả cao.** Đây là two-stream cổ điển (Simonyan & Zisserman 2014) nhưng áp dụng có căn cứ.
5. **Ablation chiến lược tổng hợp:** `mean` / `max` / `mean+std` / `mean+std+Δ(temporal difference statistics)` / `VLAD`. Cho thấy bạn hiểu vì sao mean-pooling thất bại.
6. **Temporal head nhẹ:** giữ chuỗi (16, 1280) nguyên vẹn, huấn luyện BiLSTM 1 lớp hoặc 1D-TCN hoặc Transformer encoder 2 lớp bên trên. Vẫn đóng băng CNN → train trong vài phút trên CPU.

**Cấp 3 — Đưa lên mức "Nâng cao" thực thụ (tuần 3):**
7. **Fine-tune X3D-S hoặc R(2+1)D-18** (pretrained Kinetics-400, qua PyTorchVideo/torchvision). Trên Google Colab T4 free, X3D-S trên RWF-2000 mất khoảng 1–2 giờ. Đây là con số bạn đặt cạnh 87,25% của paper gốc.
8. **Grad-CAM** trên nhánh CNN → hình minh họa định tính "mô hình nhìn vào đâu". Cực kỳ ăn điểm khi trình bày.

**Cấp 4 — Nếu còn thời gian:**
9. Cross-dataset: train RWF-2000 → test RLVS (zero-shot).
10. Biểu đồ Accuracy vs FPS vs Model-size cho toàn bộ mô hình → góc nhìn Hệ thống Thông tin (khả năng triển khai), rất hợp với ngành đào tạo.

---

## 5. DATASET

| Tiêu chí | Đánh giá |
|---|---|
| **Đủ lớn?** | ⚠️ Vừa đủ. RWF-2000: 2.000 clip × 5s @ 30fps ≈ 300.000 frame. Cho fine-tuning deep video model thì **nhỏ** (dễ overfit) — bắt buộc phải dùng pretrained Kinetics + augmentation mạnh. Cho pipeline frozen-feature + SVM thì đủ. |
| **Mất cân bằng?** | ✅ **Cân bằng hoàn hảo** — 1.000 Fight / 1.000 NonFight. **Đây lại là điểm cần nói rõ trong báo cáo:** mục 2.1.2e viết dài về "mất cân bằng dữ liệu" và đề xuất class weighting — **nhưng dataset thực tế hoàn toàn cân bằng**. Đoạn đó hiện đang lạc đề. Cách sửa hay: giữ lại nhưng nêu rõ *"trong thực tế triển khai tỉ lệ là ~1:1000, khác hẳn RWF-2000 cân bằng 1:1 — đây là hạn chế về tính đại diện của benchmark"*. Nói được điều này là **ăn điểm**. |
| **Bias?** | 🔴 **Có, và phải phân tích:** (a) video thu thập từ YouTube → thiên lệch về cảnh "đáng quay/đáng đăng"; (b) đa số là camera giám sát góc cao, phân giải thấp; (c) bias văn hóa/địa lý theo nguồn video; (d) **không có metadata về điều kiện ánh sáng/ban đêm** → không đánh giá được robustness. Báo cáo hiện **không đề cập bias của dataset** — hội đồng sẽ hỏi. |
| **Nhiễu?** | ⚠️ Có: độ phân giải không đồng nhất, nén mạnh, rung camera, watermark. Chưa có bước lọc/kiểm định chất lượng nào trong code. |
| **Split train/val/test đúng?** | 🔴 **KHÔNG ĐÚNG CHUẨN.** RWF-2000 gốc chỉ có **2 tập: `train/` (1600) và `val/` (400)**. Code đang dùng `val` như test set → **không có tập validation riêng**. Nếu bạn chọn hyperparameter/backbone dựa trên tập này rồi lại báo cáo nó là kết quả test → **information leakage, số liệu bị thổi phồng**. **Bắt buộc phải:** tách 20% từ 1600 clip train ra làm validation (stratified, theo video), chỉ chạm vào 400 clip test **một lần duy nhất** ở cuối. Và phải viết rõ điều này trong Chương 4. |
| **Data leakage cấp frame?** | ⚠️ Hiện an toàn (split theo thư mục = theo video), nhưng nếu chuyển sang training frame-level (phương án B ở §4.2) thì **bắt buộc `GroupKFold(groups=video_id)`**. `setup.md` dòng 293–299 đã cảnh báo — hãy đưa cảnh báo đó vào báo cáo như một đóng góp về phương pháp luận. |
| **Augmentation?** | 🔴 **KHÔNG CÓ MỘT DÒNG NÀO.** Không flip, không crop, không color jitter, không temporal jitter. Với 1.600 mẫu train, đây là thiếu sót lớn. |
| **Nguồn dataset** | ⚠️ Đang dùng mirror Kaggle (`daniazehra/rwf-2000`). **Phải kiểm chứng mirror này có giữ đúng split gốc 1600/400 hay không** (mirror có thể đã trộn lại). Nếu không kiểm chứng → mọi so sánh với 87,25% đều vô nghĩa. Nguồn chính thống: [mchengny/RWF2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection). Phải trích dẫn Cheng et al. 2020 và ghi rõ điều khoản sử dụng (dataset gốc yêu cầu ký agreement — **cần nêu trong phần Đạo đức nghiên cứu**). |

**Augmentation đề xuất (spatial + temporal):**
```python
# Spatial (áp dụng nhất quán cho cả 16 frame của cùng 1 video)
- RandomHorizontalFlip(p=0.5)
- RandomResizedCrop(224, scale=(0.7, 1.0))
- ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)
- RandomGrayscale(p=0.1)          # mô phỏng camera hồng ngoại ban đêm
- GaussianBlur / JPEG compression  # mô phỏng camera CCTV chất lượng thấp
# Temporal
- Random temporal crop / random start offset (thay vì luôn uniform từ frame 0)
- Temporal jitter khi lấy mẫu index
- (nâng cao) MixUp / CutMix ở mức feature vector
```
Lưu ý quan trọng: **flip ngang phải áp dụng đồng nhất cho cả clip**, không được flip từng frame độc lập.

**Dataset bổ sung khuyến nghị:** RLVS (cross-dataset test — điểm cộng lớn nhất), Hockey Fight + Movies Fight (sanity check nhanh), XD-Violence/UCF-Crime (nêu trong Hướng phát triển).

---

## 6. THỰC NGHIỆM

### 🔴 **HIỆN TRẠNG: KHÔNG CÓ MỘT CON SỐ THỰC NGHIỆM NÀO**

Bằng chứng không thể chối cãi:
- **Cả 6 notebook đều có `execution_count: null` và `outputs: []`** → chưa từng được chạy một lần nào.
- `.gitignore` loại bỏ `data/`, `models/`, `results/` → **không có artifact nào trong repo**.
- Báo cáo Word **dừng ở mục 2.2.2**; Chương 4 "THỰC NGHIỆM VÀ ĐÁNH GIÁ" chỉ tồn tại trong mục lục.
- Không có bảng kết quả, không có confusion matrix, không có biểu đồ nào trong báo cáo.

### 6.1 Checklist metric — hiện trạng vs yêu cầu

| Metric | Code hỗ trợ? | Đã có số? | Bắt buộc? | Ghi chú |
|---|---|---|---|---|
| Accuracy | ✅ `metrics.py:57` | ❌ | ✅ | |
| Precision | ✅ `metrics.py:58` | ❌ | ✅ | Phải tách riêng lớp Violence |
| Recall | ✅ `metrics.py:59` | ❌ | ✅ | **Metric quan trọng nhất** với bài toán an ninh |
| F1-score | ✅ `metrics.py:60` | ❌ | ✅ | |
| Confusion Matrix | ✅ `metrics.py:61,103` | ❌ | ✅ | |
| Classification Report | ✅ `metrics.py:62` | ❌ | ✅ | |
| ROC-AUC (số) | ✅ `metrics.py:67` | ❌ | ✅ | |
| **ROC Curve (đồ thị)** | ❌ | ❌ | ✅ | **Phải bổ sung** |
| **PR Curve** | ❌ | ❌ | ✅ | **Bắt buộc** — quan trọng hơn ROC khi lệch lớp thực tế |
| **Average Precision (AP)** | ❌ | ❌ | ✅ | |
| **FPS** | ❌ | ❌ | ✅ | Báo cáo mục 1.2 đã hứa "thời gian xử lý" |
| **Latency (ms/video)** | ❌ | ❌ | ✅ | Tách riêng: decode / feature extraction / classify |
| **Inference time** | ❌ | ❌ | ✅ | |
| **Model size (MB)** | ❌ | ❌ | ✅ | MobileNetV2 ~14MB, SVM joblib có thể rất lớn |
| **Peak memory (MB)** | ❌ | ❌ | ✅ | |
| **Training time** | ❌ | ❌ | ✅ | |
| **Std/CI qua nhiều seed** | ❌ | ❌ | ⚠️ Nên có | Chạy 3–5 seed, báo cáo mean ± std |
| **k-fold CV** | ❌ | ❌ | ⚠️ Nên có | 5-fold GroupKFold trên tập train |
| **Threshold analysis** | ❌ | ❌ | ⚠️ Nên có | Chọn ngưỡng tối ưu Recall ở FPR cho trước |
| mAP / IoU | — | — | ❌ Không áp dụng | Chỉ dùng cho detection/localization, không phải bài toán này. **Nếu hội đồng hỏi, phải trả lời được vì sao không áp dụng** (xem Q17 §12). |

### 6.2 Bảng kết quả BẮT BUỘC phải có trong Chương 4

**Bảng 4.1 — Kết quả chính trên RWF-2000 test set (400 clip)**
| Mô hình | Acc | P (Vio) | R (Vio) | F1 (Vio) | ROC-AUC | Params | Size (MB) | Inference (ms/clip) | FPS |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 + mean-pool + SVM (baseline) | | | | | | | | | |
| MobileNetV2 + mean-pool + RF | | | | | | | | | |
| + Motion stream (frame-diff) | | | | | | | | | |
| + Motion stream (optical flow) | | | | | | | | | |
| + BiLSTM temporal head | | | | | | | | | |
| R(2+1)D-18 (fine-tuned) | | | | | | | | | |
| X3D-S (fine-tuned) | | | | | | | | | |
| *Flow Gated Network (Cheng et al. 2020)* | *87,25* | — | — | — | — | — | — | — | — |
| *SepConvLSTM-M (Islam et al. 2021)* | *≈89,8* | — | — | — | — | — | — | — | — |

**Bảng 4.2 — Ablation: số frame lấy mẫu** (8 / 16 / 32 / 64)
**Bảng 4.3 — Ablation: chiến lược tổng hợp** (mean / max / mean+std / BiLSTM)
**Bảng 4.4 — Ablation: backbone** (MobileNetV2 / ResNet50 / EfficientNet-B0)
**Bảng 4.5 — Ablation: augmentation** (none / spatial / spatial+temporal)
**Bảng 4.6 — Cross-dataset:** train RWF-2000 → test RLVS / Hockey

**Hình bắt buộc:** Confusion matrix (mỗi model), ROC curve chồng nhau, PR curve chồng nhau, biểu đồ Accuracy–FPS scatter, Grad-CAM 6–8 ví dụ, 4–6 ví dụ fail case có frame minh họa.

---

## 7. SO SÁNH

### 🔴 **HIỆN TRẠNG: KHÔNG CÓ BẤT KỲ SO SÁNH NÀO**

| Loại so sánh | Trạng thái | Bắt buộc bổ sung |
|---|---|---|
| **So với baseline đơn giản** | ❌ | Random guess (50%), majority class (50%), HOG+SVM, đặc trưng chuyển động thủ công (mean frame-difference magnitude + SVM) |
| **So với paper gốc dataset** | ❌ | Flow Gated Network 87,25% (Cheng et al., ICPR 2020) — **bắt buộc tuyệt đối** |
| **So với SOTA gần đây** | ❌ | SepConvLSTM (2021), CUE-Net (2024), subgroup-analysis (2025, 87,2%) |
| **So giữa các mô hình của chính mình** | ⚠️ Chỉ có SVM vs RF | Quá nghèo. Phải thêm: Logistic Regression, k-NN, XGBoost, MLP, BiLSTM head, X3D |
| **So các phiên bản của cùng một mô hình** | ❌ | SVM linear/RBF/poly, C ∈ {0.1,1,10,100}; RF n_estimators ∈ {100,300,500}, max_depth |
| **So chi phí tính toán** | ❌ | Accuracy vs FPS vs Size — **đây là trục so sánh phù hợp nhất với ngành Hệ thống Thông tin** |
| **Kiểm định thống kê** | ❌ | McNemar test giữa 2 mô hình tốt nhất, hoặc paired t-test qua 5 seed. Không có test thống kê thì "mô hình A tốt hơn B 1,2%" là **vô nghĩa**. |

**Cảnh báo về tính công bằng khi so sánh:** Bạn **không được** đặt số của mình cạnh 87,25% nếu dùng split khác. Phải xác nhận mirror Kaggle giữ nguyên split 1600/400 gốc, và ghi rõ trong báo cáo: *"Chúng tôi sử dụng đúng split công bố của Cheng et al. (2020), do đó kết quả có thể so sánh trực tiếp."*

---

## 8. PHÂN TÍCH KẾT QUẢ

### 🔴 **KHÔNG CÓ KẾT QUẢ ⇒ KHÔNG CÓ PHÂN TÍCH**

Theo yêu cầu đề bài: *"Nếu chỉ đưa bảng kết quả thì hãy phê bình"* — hiện tại **còn chưa tới mức có bảng kết quả để phê bình**.

**Khung phân tích bắt buộc cho Chương 4 (mục 4.4), viết theo 6 lớp:**

**(1) Phân tích định lượng — vì sao tốt / chưa tốt**
- Không được viết "mô hình đạt 71% accuracy" rồi dừng. Phải giải thích **cơ chế**: *"Baseline chỉ đạt 71% vì mean-pooling triệt tiêu thông tin thời gian; RWF-2000 gồm video giám sát trong đó hai lớp chia sẻ bối cảnh gần như đồng nhất, nên đặc trưng appearance mang rất ít thông tin phân biệt. Điều này được xác nhận bởi thí nghiệm ablation: thay mean bằng mean+std (thêm thống kê biến thiên theo thời gian) làm Accuracy tăng X điểm %, cho thấy phần lớn tín hiệu nằm ở phương sai thời gian chứ không ở giá trị trung bình."*

**(2) Phân tích lỗi — bóc tách confusion matrix**
- False Negative (bỏ sót bạo lực) vs False Positive (báo động giả) — **trong bài toán an ninh, FN nguy hiểm hơn FP nhiều lần**. Phải nói rõ và phải chọn ngưỡng theo hướng ưu tiên Recall.
- Đếm và phân loại FN theo nhóm nguyên nhân: bạo lực ngắn (<1s) / bị che khuất / đám đông / ánh sáng yếu / camera xa.
- Đếm FP theo nhóm: thể thao, đùa giỡn, ôm nhau, chạy nhảy, đám đông đông đúc.

**(3) Fail case cụ thể — bắt buộc có hình**
- Chọn 4–6 video sai, trích 4 frame mỗi video, đặt cạnh xác suất dự đoán từng frame. Chú thích lý do.

**(4) Phân tích định tính — Grad-CAM**
- Chồng heatmap Grad-CAM lên frame. Câu hỏi cần trả lời: *mô hình nhìn vào người hay nhìn vào background?* Nếu mô hình nhìn vào background → bằng chứng mạnh cho thấy nó học shortcut, không học hành vi. **Đây là loại phân tích mà hội đồng CV đánh giá rất cao.**

**(5) Phân tích theo lát cắt (slice analysis)**
- Accuracy theo độ phân giải video, theo số người trong khung hình, theo điều kiện sáng. Cho thấy mô hình gãy ở đâu.

**(6) Phân tích chi phí — góc Hệ thống Thông tin**
- *"Mô hình X đạt 89% nhưng cần 340ms/clip trên CPU → không đạt real-time trên 16 camera đồng thời; mô hình Y đạt 84% với 45ms/clip → khả thi triển khai edge."* Đây là kết luận có giá trị thực tiễn cao.

---

## 9. SẢN PHẨM

### Đánh giá với tư cách khách hàng doanh nghiệp: **KHÔNG CÓ SẢN PHẨM ĐỂ ĐÁNH GIÁ**

| Tiêu chí | Hiện trạng |
|---|---|
| **UI** | ❌ Không có. Chỉ có CLI, và CLI **không chạy được** (§4.1). |
| **UX** | ❌ N/A |
| **Demo** | ❌ Không có video demo, không có notebook đã chạy, không có ảnh chụp màn hình |
| **Tính ổn định** | 🔴 0/10 — `ModuleNotFoundError` ngay lệnh đầu tiên |
| **Tính thực tế** | 🔴 README dòng 264 tự khai không có real-time/API/Docker |
| **Khả năng triển khai** | 🔴 Không có Dockerfile, không có API, không có model artifact, không đo throughput |

**Góc nhìn khách hàng doanh nghiệp (giả định: chuỗi siêu thị muốn giám sát 200 camera):**

> *"Tôi cần biết: hệ thống bỏ sót bao nhiêu % vụ ẩu đả thật (Recall)? Bao nhiêu báo động giả mỗi ca trực 8 tiếng? Một server xử lý được đồng thời bao nhiêu luồng camera? Chi phí hạ tầng mỗi camera/tháng? Độ trễ từ lúc sự việc xảy ra đến lúc bảo vệ nhận cảnh báo? Hệ thống có chạy được ban đêm/hồng ngoại không? Dữ liệu khuôn mặt được xử lý thế nào theo Nghị định 13/2023/NĐ-CP về bảo vệ dữ liệu cá nhân? Ai chịu trách nhiệm khi hệ thống báo nhầm và bảo vệ hành động sai?*
>
> *Bản trình bày hiện tại không trả lời được một câu nào trong số đó. Tôi chưa thể đánh giá."*

**Đề xuất sản phẩm tối thiểu (2–3 ngày công, đủ để bảo vệ):**
1. **Streamlit app** (~120 dòng): upload video → thanh tiến trình → nhãn + confidence + biểu đồ xác suất theo thời gian + 4 frame có Grad-CAM. Rất dễ làm, hiệu quả trình bày rất cao.
2. **Video demo 90 giây** quay màn hình: 1 ca Violence đúng, 1 ca NonViolence đúng, 1 ca fail + giải thích tại sao. **Việc dám chiếu ca fail sẽ gây ấn tượng tốt với hội đồng.**
3. **Bảng "Yêu cầu triển khai"**: FPS/luồng, RAM, cấu hình tối thiểu, số camera tối đa/server.
4. **Mục "Đạo đức & Quyền riêng tư"** trong báo cáo: bias, hệ quả của FP với người bị nghi oan, tuân thủ Nghị định 13/2023/NĐ-CP, khuyến nghị "human-in-the-loop" (hệ thống chỉ gợi ý, không tự động hành động). **Hội đồng Thạc sĩ HTTT rất hay hỏi mục này và hiện đề tài trống hoàn toàn.**

---

## 10. BÁO CÁO

### Cấu trúc thực tế đã đọc

| Phần | Trạng thái | Đánh giá |
|---|---|---|
| Bìa | ✅ Có | Nhưng **tên file là `ThiGiacMayTinh_Nhom2_FaceRecognition.docx`** trong khi nội dung là Nhóm 6, đề tài Phát hiện bạo lực. 🔴 Lỗi cẩu thả nghiêm trọng — hội đồng nhận file này sẽ nghi ngờ ngay. |
| Mục lục | ✅ Có | Liệt kê đủ 5 chương + TLTK, **nhưng ~60% nội dung không tồn tại** |
| Lời mở đầu | ✅ Có | Viết được, văn phong ổn |
| Ch.1 Tổng quan | ✅ Có | 1.1 Đặt vấn đề viết khá tốt. 1.2, 1.3 mắc lỗi mâu thuẫn với code (§2) |
| Ch.2 Cơ sở lý thuyết | ⚠️ **~40%** | Có 2.1, 2.1.1, 2.1.2, 2.2, 2.2.1 (SVM), 2.2.2 (RF). **Dừng đột ngột giữa chừng.** |
| 2.2.3 Decision Tree | 🔴 **TRỐNG** | Có trong mục lục, không có nội dung |
| 2.3 Deep Learning (CNN/RNN/LSTM) | 🔴 **TRỐNG** | Có trong mục lục, không có nội dung |
| **Ch.3 Phương pháp đề xuất** | 🔴 **TRỐNG HOÀN TOÀN** | 3.1 Kiến trúc, 3.2 Thu thập dữ liệu, 3.3 Tiền xử lý, 3.4 Xây dựng mô hình — **không có gì** |
| **Ch.4 Thực nghiệm và đánh giá** | 🔴 **TRỐNG HOÀN TOÀN** | 4.1 Môi trường, 4.2 Dataset, 4.3 Kết quả huấn luyện, 4.4 Đánh giá — **không có gì** |
| **Ch.5 Kết luận** | 🔴 **TRỐNG HOÀN TOÀN** | |
| **Tài liệu tham khảo** | 🔴 **TRỐNG HOÀN TOÀN** | Không có một trích dẫn nào trong toàn bộ báo cáo |
| Phân công công việc | 🔴 **KHÔNG CÓ** | 6 thành viên, không có bảng phân công — hội đồng thường yêu cầu |

### Đánh giá chi tiết

**Logic:** 🔴 Đứt gãy. Chương 2 dành ~50% dung lượng cho SVM và Random Forest (2 thuật toán ML cổ điển) trong một môn **Thị giác Máy tính Nâng cao**, trong khi CNN — thứ thực sự làm việc trong pipeline — không có một dòng nào. Tỉ lệ nội dung hoàn toàn lệch so với trọng tâm môn học.

**Cấu trúc:** ⚠️ Khung mục lục đúng chuẩn. Vấn đề là 3/5 chương rỗng.

**Hình ảnh:** 🔴 Nhiều vấn đề:
- 10 ảnh nhúng nhưng **chỉ 1 caption đánh số** ("Hình 2.1"). 9 hình còn lại không số, không tên, không nguồn.
- Hình `image7.png`, `image8.png` (sơ đồ phương pháp) **mô tả sai hệ thống thực tế** (§4.4).
- `image8.png` chứa **mâu thuẫn số học nội tại** (0.12% / 0.72 / 37.5%).
- Hình `image4.png` (SVM kernel), `image3.png` (RF bagging) rõ ràng lấy từ nguồn khác — **không ghi nguồn = rủi ro đạo văn hình ảnh**.
- `image9.png` chỉ 70 byte → ảnh hỏng/trống.
- Không có một hình nào là **kết quả của chính nhóm** (không confusion matrix, không biểu đồ, không ảnh Grad-CAM, không ảnh chụp màn hình).

**Biểu đồ:** 🔴 **Không có biểu đồ nào.** Zero.

**Thuật ngữ:** ⚠️ Nhìn chung nhất quán (giữ song ngữ Việt–Anh đúng cách). Nhưng: đoạn 2.1.1 trong thân bài đặt tên là *"Định nghĩa bài toán: Phân loại video"* trong khi mục lục ghi *"Định nghĩa bài toán: Violence và Non-Violence"* → không khớp.

**Trích dẫn:** 🔴 **Bằng 0.** Đây là lỗi học thuật nghiêm trọng nhất của báo cáo. Các phát biểu như *"được giới thiệu bởi Vladimir Vapnik và các cộng sự vào những năm 1990"*, *"được phát triển bởi Leo Breiman vào năm 2001"* là **claim lịch sử cần citation** — hiện không có.

**Chính tả:** 🟠 Có lỗi rõ:
- Mục 2.1.2: **"hát hiện bạo lực trong video là một bài toán phức tạp..."** → mất chữ "P" đầu dòng.
- Caption Hình 2.1: **"Non-Violenc"** → thiếu chữ "e".
- Mã số sinh viên trên bìa bị vỡ định dạng: "B25CHHT0 / 91", "B25CHHT / 104" (số bị xuống dòng tách khỏi tiền tố).
- Đánh số mục lộn xộn: "2.**3.1**", "2.**3** .2", "2.**3.3**" (khoảng trắng thừa trong số mục).

**Văn phong học thuật:** 🟠 Trung bình.
- Ưu: câu đúng ngữ pháp, thuật ngữ chuẩn, mạch lạc trong từng đoạn.
- Nhược: **quá nhiều đoạn "văn tả cảnh"** không mang thông tin. Ví dụ mục 1.1 dùng ~5 đoạn dài để nói "camera nhiều, người xem mệt, cần tự động hóa" — ý này gói gọn trong 3 câu là đủ ở cấp Thạc sĩ. Toàn bộ mục 2.1 (Tổng quan Computer Vision) là kiến thức nhập môn, **không phù hợp với môn Nâng cao**, nên rút xuống 1 đoạn.
- Nhược: **giọng văn giống nội dung sinh tự động** — cấu trúc lặp khuôn "1. Khái niệm / 2. Nguyên lý / 3. Áp dụng / 4. Sơ đồ / 5. Ưu điểm / 6. Nhược điểm / 7. Đánh giá" y hệt nhau cho cả SVM lẫn RF, không có phân tích riêng. Hội đồng sẽ nhận ra.

### Các phần PHẢI VIẾT LẠI (theo thứ tự ưu tiên)

| Ưu tiên | Phần | Hành động |
|---|---|---|
| 🔴 1 | **Chương 3** | Viết mới hoàn toàn. Phải có: sơ đồ pipeline **do nhóm tự vẽ** (draw.io/Mermaid, **không dùng ảnh AI**), công thức toán của từng bước, bảng siêu tham số, lý do chọn từng thành phần |
| 🔴 2 | **Chương 4** | Viết mới hoàn toàn. Môi trường (CPU/GPU/RAM/version), dataset + split, bảng kết quả, biểu đồ, phân tích lỗi, fail case |
| 🔴 3 | **Tài liệu tham khảo** | Tạo mới. ≥ 20 tài liệu, ≥ 60% trong 5 năm gần đây, chuẩn IEEE. Dùng Zotero/Mendeley |
| 🔴 4 | **Mục 2.x "Các nghiên cứu liên quan"** | Thêm mới. Bảng so sánh 8–10 công trình: phương pháp / dataset / accuracy / ưu / nhược |
| 🔴 5 | **Mục 1.2, 1.3** | Viết lại theo 6 mục tiêu SMART ở §2. Xóa mọi lời hứa về RNN/LSTM/object detection nếu không làm |
| 🟠 6 | **Chương 5** | Viết mới: kết luận + hạn chế **thành thật** + hướng phát triển |
| 🟠 7 | **Mục 2.3 CNN** | Viết mới. **Đây mới là phần cần dài nhất** trong môn CV: convolution, pooling, receptive field, transfer learning, MobileNetV2 depthwise separable conv, 3D-CNN, two-stream |
| 🟠 8 | **Mục 2.1** | Rút gọn từ ~6 đoạn xuống 1–2 đoạn |
| 🟠 9 | **Mục 2.2.1, 2.2.2** | Rút gọn 50%, bổ sung công thức (hàm mục tiêu SVM, Gini/entropy), thêm citation |
| 🟠 10 | **Toàn bộ hình** | Đánh số lại, thêm caption đầy đủ, thêm nguồn. **Thay 2 sơ đồ AI sai bằng sơ đồ tự vẽ đúng** |
| 🟢 11 | **Tên file** | Đổi thành `ThiGiacMayTinh_Nhom6_ViolenceDetection.docx` |
| 🟢 12 | **Thêm** | Bảng phân công 6 thành viên; Danh mục hình; Danh mục bảng; Danh mục viết tắt; Mục Đạo đức & Quyền riêng tư |

---

## 11. SLIDE

### 🔴 **KHÔNG CÓ SLIDE ĐỂ ĐÁNH GIÁ**

Còn 1 tháng — chưa có slide là bình thường, nhưng cần chốt cấu trúc ngay để tránh làm vội tuần cuối.

**Cấu trúc slide đề xuất (18 slide / 18 phút — quy tắc ~1 phút/slide):**

| # | Nội dung | Thời lượng | Ghi chú |
|---|---|---|---|
| 1 | Bìa | 15s | |
| 2 | Bài toán & động lực | 1' | **1 hình + 3 dòng**, không viết đoạn văn |
| 3 | Thách thức của bài toán | 1' | 4 icon + 4 cụm từ ngắn |
| 4 | Các nghiên cứu liên quan | 1'30 | **Bảng 6 dòng**: phương pháp / dataset / acc. Kết ở dòng "khoảng trống nghiên cứu" |
| 5 | Mục tiêu & Đóng góp | 1' | 3 gạch đầu dòng, in đậm phần đóng góp |
| 6 | Dataset RWF-2000 | 1' | Ảnh gallery + bảng thống kê + sơ đồ split |
| 7 | Pipeline tổng thể | 1'30 | **Slide quan trọng nhất.** 1 sơ đồ full-width tự vẽ |
| 8 | Trích xuất frame & tiền xử lý | 1' | Ảnh minh họa 16 frame |
| 9 | Trích xuất đặc trưng CNN | 1'30 | MobileNetV2, giải thích vì sao chọn |
| 10 | **Nhánh chuyển động (đóng góp)** | 1'30 | Ảnh optical flow — **đây là slide "wow"** |
| 11 | Bộ phân lớp & tổng hợp | 1' | |
| 12 | Thiết lập thực nghiệm | 45s | Bảng cấu hình + siêu tham số |
| 13 | **Kết quả chính** | 2' | Bảng chính, tô đậm dòng tốt nhất, có dòng so với 87,25% |
| 14 | Ablation | 1'30 | 2 biểu đồ cột |
| 15 | Phân tích lỗi + Grad-CAM | 1'30 | Confusion matrix + 4 ảnh fail case |
| 16 | Chi phí & khả năng triển khai | 1' | Biểu đồ Accuracy vs FPS |
| 17 | Demo | 1'30 | **Video quay sẵn**, tuyệt đối không demo live |
| 18 | Kết luận, hạn chế, hướng phát triển | 1' | |
| — | Backup (8–10 slide) | — | Công thức SVM, kiến trúc MobileNetV2, siêu tham số chi tiết, bảng kết quả đầy đủ, phân tích thống kê, so sánh cross-dataset — **để trả lời câu hỏi hội đồng** |

**Nguyên tắc:** ≤ 6 dòng chữ/slide; font ≥ 24pt; mỗi slide phải có ít nhất 1 yếu tố hình ảnh; **không copy đoạn văn từ báo cáo sang slide**; số liệu quan trọng in đậm/đổi màu.

---

## 12. 32 CÂU HỎI HỘI ĐỒNG SẼ HỎI (kèm câu trả lời mẫu)

### A. Đóng góp & Phạm vi

**Q1. Đóng góp khoa học của đề tài là gì? Nếu chỉ ghép MobileNetV2 với SVM thì khác gì bài blog?**
> *Mẫu (sau khi đã sửa):* "Đóng góp của chúng em không nằm ở việc dùng MobileNetV2, mà ở việc **định lượng vai trò của thông tin thời gian** trong bài toán này. Chúng em xây dựng một baseline appearance-only có kiểm soát, chứng minh nó chỉ đạt X%, rồi bổ sung nhánh chuyển động và cho thấy mức tăng Y điểm % — từ đó kết luận rằng khoảng Y/(X+Y) hiệu năng của bài toán này đến từ đặc trưng thời gian chứ không phải đặc trưng ngoại hình. Kèm theo đó là phân tích Accuracy–FPS cho triển khai thực tế trên CPU."
> ⚠️ **Nếu chưa làm được cải tiến, không nên bịa. Hãy trả lời trung thực:** "Ở phiên bản hiện tại, đóng góp chủ yếu là kỹ thuật: một pipeline tái lập được và một phân tích chi phí. Đóng góp khoa học còn hạn chế, đây là hạn chế chúng em đã nêu ở Chương 5."

**Q2. Vì sao chọn SVM/Random Forest trong một môn Thị giác Máy tính *Nâng cao*?**
> "Chúng em dùng SVM/RF làm **baseline có kiểm soát**, không phải làm phương pháp cuối. Lý do: khi đóng băng backbone và chỉ thay bộ phân lớp, mọi thay đổi hiệu năng đều quy được về chất lượng đặc trưng — điều này giúp cô lập tác động của đặc trưng thời gian. Mô hình cuối cùng của chúng em là [two-stream / X3D], được so sánh trực tiếp với baseline này."

**Q3. Nếu bỏ hết chương 2 về SVM/RF thì đề tài còn gì?**
> Câu hỏi bẫy. Trả lời: "Chương 2 hiện phân bổ chưa hợp lý, chúng em sẽ rút gọn phần ML cổ điển và mở rộng phần kiến trúc video (3D-CNN, two-stream, video transformer) để đúng trọng tâm môn học."

**Q4. Đề tài này có mới không? Đã có bao nhiêu người làm rồi?**
> "Bài toán không mới — có hơn 100 công trình kể từ 2011. Cái mới của chúng em là góc phân tích: đo lường sự đánh đổi giữa độ chính xác và chi phí tính toán trên phần cứng phổ thông, hướng tới khả năng triển khai thực tế trên hệ thống nhiều camera."

### B. Dataset

**Q5. Vì sao chọn RWF-2000 mà không phải Hockey Fight hay RLVS?**
> "RWF-2000 là video giám sát **thật**, không dàn dựng, độ khó cao nhất trong nhóm benchmark phổ biến — SOTA mới chỉ quanh 87–94%, trong khi Hockey Fight đã bão hòa ở ~99%, không còn khả năng phân biệt các phương pháp. RWF-2000 cũng có split chuẩn công bố nên kết quả so sánh được trực tiếp."

**Q6. Split train/test như thế nào? Có leakage không?**
> "Chúng em dùng đúng split công bố của Cheng et al. (2020): 1600 clip train, 400 clip test, đã được tác giả kiểm tra leakage. Chúng em tách thêm 20% từ tập train làm validation (stratified theo video) để chọn siêu tham số, và **chỉ chạm vào 400 clip test một lần duy nhất** ở bước báo cáo cuối."
> ⚠️ **Nếu chưa làm đúng vậy, phải sửa TRƯỚC khi bảo vệ.**

**Q7. Dataset có mất cân bằng không? Xử lý thế nào?**
> "RWF-2000 cân bằng hoàn hảo 1000/1000. Tuy nhiên đây chính là **hạn chế về tính đại diện**: trong triển khai thực tế tỉ lệ sự kiện bạo lực có thể là 1:1000. Vì vậy chúng em bổ sung PR-curve và Average Precision — hai chỉ số nhạy với lệch lớp — bên cạnh Accuracy, và mô phỏng kịch bản lệch lớp bằng cách hạ tỉ lệ lớp Violence ở tập test."

**Q8. Có bias trong dataset không?**
> "Có. Video thu từ YouTube nên thiên lệch về những cảnh 'đáng quay/đáng đăng'; đa số là camera góc cao, phân giải thấp; phân bố địa lý/văn hóa không kiểm soát được. Hệ quả: mô hình có thể không tổng quát sang bối cảnh Việt Nam. Chúng em kiểm chứng bằng thí nghiệm cross-dataset sang RLVS, kết quả giảm Z điểm %, xác nhận giới hạn tổng quát hóa."

**Q9. Vì sao lấy 16 frame? Sao không phải 8 hay 32?**
> "Ban đầu chọn 16 theo thông lệ. Sau đó chúng em làm ablation 8/16/32/64 (Bảng 4.2): [kết quả]. 16 frame là điểm cân bằng giữa độ chính xác và chi phí — 32 frame chỉ tăng W điểm % nhưng tốn gấp đôi thời gian."
> ⚠️ **Nếu chưa có ablation, hội đồng sẽ đánh giá đây là chọn tùy tiện.**

**Q10. Uniform sampling có bỏ sót khoảnh khắc bạo lực không?**
> "Có nguy cơ. Video RWF-2000 dài 5s và hành vi bạo lực thường chiếm phần lớn thời lượng nên rủi ro thấp. Nhưng với video dài thực tế thì uniform sampling là điểm yếu — hướng khắc phục là dense sampling theo cửa sổ trượt hoặc sampling có hướng dẫn bởi cường độ chuyển động. Chúng em nêu trong Hướng phát triển."

### C. Phương pháp

**Q11. Mean-pooling 16 frame có làm mất thông tin thời gian không?**
> ⚠️ **CÂU HỎI CHÍ MẠNG — chắc chắn sẽ bị hỏi.**
> "Đúng, mất hoàn toàn. Phép trung bình bất biến với hoán vị thứ tự frame, nghĩa là video chiếu xuôi và chiếu ngược cho cùng một vector. Chúng em **cố tình** để baseline như vậy nhằm đo lường chính xác cái giá của việc bỏ thông tin thời gian: baseline đạt X%, khi bổ sung nhánh chuyển động tăng lên Y%, chênh lệch Y−X chính là đóng góp định lượng của đặc trưng thời gian. Đây là kết quả chính của đề tài."

**Q12. Tại sao không dùng 3D-CNN / CNN-LSTM ngay từ đầu?**
> "Ràng buộc phần cứng (không có GPU chuyên dụng) và mục tiêu khảo sát trade-off chi phí. Chúng em đã bổ sung X3D-S fine-tuned làm mô hình đối chứng cận SOTA, kết quả Z%, nhưng chi phí suy luận cao hơn K lần — đó là dữ liệu đầu vào cho quyết định triển khai."

**Q13. Vì sao chọn MobileNetV2 mà không phải ResNet50 hay EfficientNet?**
> "MobileNetV2 dùng depthwise separable convolution nên chỉ ~3,5M tham số và ~14MB, phù hợp mục tiêu triển khai edge. Chúng em có ablation so với ResNet50 (Bảng 4.4): ResNet50 tăng W điểm % nhưng chậm hơn K lần."

**Q14. ImageNet pretrained có phù hợp cho video giám sát không? Domain gap ra sao?**
> "Có domain gap đáng kể: ImageNet là ảnh tĩnh, vật thể ở trung tâm, chất lượng cao; video giám sát là góc cao, phân giải thấp, nhiều nhiễu nén. Đây là một trong các lý do baseline hạn chế. Giải pháp tốt hơn là pretrain trên **Kinetics-400** (dữ liệu video, học được đặc trưng chuyển động) — chúng em áp dụng cho mô hình X3D."

**Q15. Optical flow tính bằng thuật toán gì? Chi phí bao nhiêu?**
> "Farnebäck (`cv2.calcOpticalFlowFarneback`) — dense flow, chạy được trên CPU, ~15ms/cặp frame ở 224×224. TV-L1 cho chất lượng tốt hơn nhưng chậm hơn ~10 lần nên không phù hợp ràng buộc real-time của chúng em."

**Q16. Siêu tham số SVM chọn thế nào? C và gamma bao nhiêu?**
> "Grid search 5-fold trên tập validation: C ∈ {0.1, 1, 10, 100}, gamma ∈ {'scale', 0.001, 0.01}, kernel ∈ {linear, rbf}. Giá trị tối ưu: [điền]. Tập test không tham gia quá trình này."
> ⚠️ **Nếu để mặc định C=1, RBF thì hãy nói thẳng là chưa tối ưu — đừng bịa.**

**Q17. Sao không báo cáo mAP và IoU?**
> "mAP và IoU là chỉ số của bài toán **detection/localization** — cần bounding box hoặc temporal interval làm ground truth. RWF-2000 chỉ có **nhãn ở cấp clip**, không có annotation không gian hay thời gian, nên hai chỉ số này không định nghĩa được. Nếu muốn dùng, phải chuyển sang bài toán temporal action localization với dataset như UCF-Crime hoặc XD-Violence."

**Q18. Feature 1280 chiều với 1600 mẫu — có bị nguyền rủa số chiều không?**
> "Có nguy cơ (tỉ lệ chiều/mẫu ≈ 0,8). Chúng em xử lý bằng: (a) StandardScaler trước SVM; (b) thử PCA giữ 95% phương sai, giảm còn ~D chiều; (c) so sánh với kernel linear ít tham số hơn. Kết quả ablation: [điền]."

### D. Thực nghiệm & Kết quả

**Q19. Accuracy bao nhiêu? So với paper gốc thế nào?**
> "Baseline đạt X%, mô hình tốt nhất của chúng em đạt Y%, so với 87,25% của Flow Gated Network (Cheng et al., ICPR 2020) trên cùng split. [Nếu thấp hơn:] Chúng em thấp hơn P điểm %, nguyên nhân chính là [không dùng 3D-CNN / không có GPU để fine-tune đầy đủ]."
> ⚠️ **Nói thật con số. Hội đồng đánh giá cao sự trung thực hơn nhiều so với số đẹp không giải thích được.**

**Q20. Recall của lớp Violence là bao nhiêu? Đây mới là con số quan trọng.**
> "Recall lớp Violence = R%. Trong bài toán an ninh, **False Negative (bỏ sót ẩu đả) nguy hiểm hơn False Positive (báo động giả)**, vì FP chỉ tốn công kiểm tra còn FN có thể dẫn đến thương vong. Vì vậy chúng em hạ ngưỡng quyết định từ 0,5 xuống T để đẩy Recall lên R'%, chấp nhận Precision giảm xuống P'% — tương ứng khoảng N báo động giả mỗi ca 8 tiếng."

**Q21. Kết quả có ổn định không? Chạy bao nhiêu lần?**
> "Chúng em chạy 5 seed khác nhau, báo cáo mean ± std: X ± σ%. Ngoài ra dùng McNemar test so sánh hai mô hình tốt nhất, p = [giá trị], [có/không] khác biệt có ý nghĩa thống kê ở mức 0,05."

**Q22. Mô hình có overfitting không? Bằng chứng?**
> "Accuracy train = A%, validation = B%, test = C%. Khoảng cách A−C = D điểm %. [Nếu lớn:] Có dấu hiệu overfitting, do tập train chỉ 1.280 mẫu sau khi tách validation. Biện pháp: augmentation, tăng regularization (giảm C của SVM), giới hạn max_depth của RF."

**Q23. Thời gian xử lý một video là bao lâu? Có real-time được không?**
> "Trên CPU [cấu hình]: decode+sampling M ms, trích đặc trưng N ms, phân lớp K ms, tổng T ms/clip 5 giây → hệ số real-time = 5000/T. Một server xử lý được đồng thời ~S luồng camera."

**Q24. Model size bao nhiêu? Chạy được trên Raspberry Pi / camera edge không?**
> "MobileNetV2 ~14MB, SVM joblib ~S MB (phụ thuộc số support vector — với 1600 mẫu có thể lên vài chục MB, đây là điểm yếu ít người để ý của SVM). Tổng ~T MB. Về nguyên tắc chạy được trên Jetson Nano; trên Raspberry Pi 4 cần lượng tử hóa INT8 qua TFLite."

### E. Phân tích & Hạn chế

**Q25. Mô hình sai ở những trường hợp nào? Cho ví dụ cụ thể.**
> "Ba nhóm lỗi chính: (1) **FP** ở video thể thao/đùa giỡn có chuyển động mạnh — mô hình học 'chuyển động mạnh = bạo lực'; (2) **FN** ở bạo lực ngắn (<1s) bị uniform sampling bỏ qua; (3) **FN** ở cảnh đông người, đối tượng bị che khuất. Chúng em trình bày 6 fail case với frame minh họa ở slide 15."

**Q26. Grad-CAM cho thấy mô hình nhìn vào đâu?**
> "Ở các ca đúng, heatmap tập trung vào vùng có người tương tác. Ở các ca sai, heatmap lan ra background — bằng chứng cho thấy mô hình học **shortcut theo bối cảnh** thay vì học hành vi. Đây là hạn chế nghiêm trọng về khả năng tổng quát hóa mà chúng em nêu ở Chương 5."

**Q27. Hạn chế lớn nhất của đề tài là gì?**
> ⚠️ **Trả lời thật. Đừng nói "không có hạn chế nào đáng kể".**
> "Ba hạn chế: (1) chỉ phân loại ở cấp clip, chưa định vị được thời điểm và vị trí bạo lực; (2) chỉ đánh giá trên một dataset chính, khả năng tổng quát hóa sang bối cảnh Việt Nam chưa được kiểm chứng đầy đủ; (3) chưa có cơ chế xử lý luồng video liên tục theo thời gian thực."

**Q28. Triển khai thực tế thì rào cản là gì?**
> "Kỹ thuật: xử lý luồng liên tục, chi phí hạ tầng cho hàng trăm camera, robustness với ánh sáng ban đêm. Phi kỹ thuật: quyền riêng tư theo Nghị định 13/2023/NĐ-CP, trách nhiệm pháp lý khi báo động sai, yêu cầu phải có human-in-the-loop — hệ thống chỉ gợi ý, không được tự động ra quyết định."

**Q29. Nếu có thêm 6 tháng thì làm gì?**
> "Ba hướng: (1) chuyển sang temporal action localization trên XD-Violence/UCF-Crime để định vị thời điểm; (2) khai thác VLM/CLIP cho phát hiện zero-shot, giảm phụ thuộc dữ liệu gán nhãn; (3) thu thập bộ dữ liệu camera giám sát Việt Nam để đánh giá và tinh chỉnh theo bối cảnh nội địa."

### F. Kỹ thuật & Kỹ nghệ

**Q30. Cho tôi xem code chạy ngay bây giờ.**
> ⚠️ **CÂU HỎI NGUY HIỂM NHẤT.** Với repo hiện tại (thiếu `src/data/`, `src/models/`), **đề tài sẽ sụp đổ tại chỗ**. Bắt buộc phải sửa và test end-to-end trước ngày bảo vệ. Nên có sẵn: notebook đã chạy đầy đủ có output, video demo, và repo `pytest` xanh thật.

**Q31. Kết quả này có tái lập được không? Ai đó chạy lại có ra đúng số không?**
> "Có. Chúng em cố định seed (numpy, random, sklearn), pin version trong `requirements.txt`, công bố split file và config YAML. README có hướng dẫn tái lập từng bước và checksum của feature file."
> ⚠️ Hiện `requirements.txt` **không pin version nào** — 13 dòng tên thư viện trần. Phải sửa: `numpy==1.26.4`, `tensorflow==2.15.0`, ...

**Q32. Nhóm 6 người phân công thế nào? Ai làm phần nào?**
> Phải có bảng phân công cụ thể. Hội đồng thường hỏi trực tiếp một thành viên về phần người đó phụ trách — **mọi thành viên phải nắm được toàn bộ pipeline, không chỉ phần của mình.**

---

## 13. RỦI RO — PHÂN LOẠI THEO MỨC ĐỘ

### 🔴 NGHIÊM TRỌNG (có thể dẫn tới không đạt / phải làm lại)

| # | Rủi ro | Bằng chứng | Hệ quả |
|---|---|---|---|
| R1 | **Code không chạy được** — thiếu `src/data/`, `src/models/` | 10 import trỏ tới module không tồn tại | Hội đồng yêu cầu chạy → sụp đổ tại chỗ |
| R2 | **Không có kết quả thực nghiệm nào** | 6/6 notebook chưa chạy, repo không có artifact | Không có gì để bảo vệ |
| R3 | **Báo cáo thiếu 3/5 chương** | Nội dung dừng ở mục 2.2.2 | Không đủ điều kiện nộp |
| R4 | **Không có tài liệu tham khảo, không có trích dẫn nào** | 0 citation trong 338 đoạn | Lỗi học thuật nặng ở cấp Thạc sĩ |
| R5 | **Không có tổng quan nghiên cứu / related work** | Không có trong mục lục lẫn thân bài | Không chứng minh được tính mới |
| R6 | **`setup.md` — prompt AI — được commit vào repo** | File 804 dòng, mở đầu "Bạn là Senior Python Developer..." | Bằng chứng công khai về quy trình sinh code; đồng thời phơi bày câu "đề tài môn **Data Mining**, **5 ngày**" |
| R7 | **README ghi sai môn học** | `README.md:3` "Project MVP for a **Data Mining** course topic" | Hội đồng mở README là thấy ngay |
| R8 | **Sơ đồ phương pháp trong báo cáo mô tả sai hệ thống** | `image7/8.png` ghi Optical Flow, 3D-CNN, SIFT, BoVW, PCA — code không có gì trong số đó | Mô tả sai sản phẩm = lỗi trung thực học thuật |
| R9 | **Train/inference mismatch** | train dùng vector mean-pool; predict dùng vector từng frame | Kết quả demo không đáng tin |
| R10 | **Không có mô hình thời gian** trong bài toán mà thời gian là tất cả | `cnn_extractor.py:121` mean(axis=0) | Sai lầm phương pháp cốt lõi |
| R11 | **Không có tập validation** — dùng test set để tinh chỉnh | RWF-2000 chỉ có train/val; code coi val là test | Số liệu bị thổi phồng, không so sánh được với paper |
| R12 | **Tuyên bố sai trong tài liệu** | `HOW_TO_RUN.md:172` "9 tests pass" — thực tế 4/6 file test không collect nổi | Mất uy tín toàn bộ báo cáo |

### 🟠 TRUNG BÌNH (chắc chắn bị trừ điểm)

| # | Rủi ro |
|---|---|
| R13 | Không có so sánh với baseline / paper gốc / SOTA |
| R14 | Không có ablation study |
| R15 | Không có phân tích lỗi, không có fail case, không có phân tích định tính |
| R16 | Không đo FPS/latency/model size dù mục 1.2 đã hứa "thời gian xử lý" |
| R17 | Không có augmentation |
| R18 | Không có tuning siêu tham số, không có cross-validation |
| R19 | Không có sản phẩm demo (UI/video/notebook đã chạy) |
| R20 | Không có slide |
| R21 | Mục tiêu 1.3 hứa CNN/RNN/LSTM/CNN-LSTM nhưng không làm |
| R22 | 9/10 hình không có caption và không ghi nguồn → rủi ro đạo văn hình ảnh |
| R23 | `image8.png` chứa mâu thuẫn số học (0.12% / 0.72 / 37.5%) |
| R24 | `requirements.txt` không pin version nào → không tái lập được |
| R25 | 4 file trong `scripts/` giống hệt nhau (62 byte), là file rác |
| R26 | `FakeModel` sinh feature ngẫu nhiên nằm trong code production |
| R27 | Không có mục Đạo đức & Quyền riêng tư (rất quan trọng với đề tài giám sát) |
| R28 | Không có bảng phân công công việc cho 6 thành viên |
| R29 | Resize 224×224 không giữ tỉ lệ → méo hình, tạo bias |
| R30 | Không kiểm chứng mirror Kaggle có giữ đúng split gốc |
| R31 | Không có metric trên tập train → không chẩn đoán được overfitting (`train.py:130` dead code) |

### 🟢 NHỎ (nên sửa cho gọn)

| # | Rủi ro |
|---|---|
| R32 | Tên file báo cáo sai: `Nhom2_FaceRecognition` trong khi là Nhóm 6, Violence Detection |
| R33 | Lỗi chính tả: "hát hiện bạo lực" (mục 2.1.2), "Non-Violenc" (caption Hình 2.1) |
| R34 | Mã số học viên trên bìa bị vỡ dòng ("B25CHHT0 / 91") |
| R35 | Đánh số mục lộn xộn: "2.3 .2", "2. 3.1" |
| R36 | Tên mục 2.1.1 trong mục lục ≠ trong thân bài |
| R37 | Mục 2.1 (Tổng quan CV nhập môn) quá dài so với môn Nâng cao |
| R38 | Cấu trúc 7 mục lặp khuôn y hệt cho SVM và RF → giọng văn máy |
| R39 | `image9.png` chỉ 70 byte (ảnh hỏng) |
| R40 | `main.py:33` tạo object không dùng; `config.yaml:19` `test_size` không được dùng ở đâu |
| R41 | Chưa set seed toàn cục cho numpy/random |
| R42 | Chỉ 2 commit, cả 6 thành viên không có dấu vết đóng góp trong git history |

---

## 14. KẾ HOẠCH HOÀN THIỆN TRONG 4 TUẦN

**Giả định:** 6 thành viên, mỗi người ~10–12 giờ/tuần → tổng ~250–290 giờ công.
**Nguyên tắc:** Tuần 1 sống còn (có số thật). Tuần 2 tạo đóng góp. Tuần 3 nâng tầm + viết. Tuần 4 đóng gói + diễn tập.

### 🔴 TUẦN 1 (31/07 – 06/08): CỨU SỐNG PROJECT — "phải có con số đầu tiên"

**Mục tiêu chốt cuối tuần: chạy được `python main.py evaluate` và có `model_comparison.csv` thật.**

| Nhiệm vụ | Người | Giờ |
|---|---|---|
| Viết lại `src/data/dataset.py` (`DatasetScanner.scan()` → `{split: [(path,label)]}`) và `src/data/video_loader.py` (`read_video_meta` → fps/w/h/frame_count/duration) | A | 6h |
| Viết lại `src/models/svm_model.py` (`Pipeline([StandardScaler, SVC(probability=True)])`) và `random_forest_model.py` | A | 4h |
| Sửa train/inference mismatch: `predict.py` mean-pool trước khi `predict_proba` | B | 3h |
| Chạy `pytest` xanh THẬT (6/6 file); cập nhật lại con số trong `HOW_TO_RUN.md` | B | 4h |
| Tải RWF-2000, **xác minh split 1600/400 khớp bản gốc**, tách 20% train làm validation (stratified, theo video) | C | 8h |
| Tối ưu `sample_frames` dùng `cap.set(CAP_PROP_POS_FRAMES)`; đếm & log số video lỗi | C | 4h |
| Chạy extract-features full dataset (ước lượng 3–6h CPU, chạy qua đêm) | C | 2h + máy |
| Train + evaluate SVM/RF → **bộ số đầu tiên** | D | 4h |
| Bổ sung `metrics.py`: ROC curve, PR curve, Average Precision, đo latency/FPS/model size/peak RAM | D | 8h |
| Pin toàn bộ version trong `requirements.txt`; xóa 4 file rác trong `scripts/`; xóa `setup.md` khỏi repo | E | 3h |
| Sửa `README.md`: đổi "Data Mining" → "Thị giác Máy tính Nâng cao"; xóa mọi tuyên bố sai | E | 2h |
| **Bắt đầu Related Work**: đọc survey arXiv:2209.11680 + paper RWF-2000, lập bảng so sánh 10 công trình | F | 12h |
| Dựng thư mục Zotero, nhập 20 tài liệu, xuất bibliography IEEE | F | 4h |

**Cột mốc T1:** ✅ `pytest` xanh · ✅ pipeline chạy end-to-end · ✅ bảng kết quả baseline đầu tiên · ✅ 20 tài liệu tham khảo

### 🟠 TUẦN 2 (07/08 – 13/08): TẠO ĐÓNG GÓP NGHIÊN CỨU

| Nhiệm vụ | Người | Giờ |
|---|---|---|
| **Nhánh chuyển động 1:** frame-difference `|f_t − f_{t−1}|` → MobileNetV2 → concat với appearance | A+B | 10h |
| **Nhánh chuyển động 2:** Farnebäck optical flow → encode magnitude+angle thành 3 kênh → MobileNetV2 | A+B | 12h |
| Chạy lại full pipeline cho 2 biến thể trên | B | 6h |
| **Ablation 1:** số frame 8/16/32/64 | C | 8h |
| **Ablation 2:** chiến lược tổng hợp mean / max / mean+std / mean+std+Δ | C | 8h |
| **Ablation 3:** backbone MobileNetV2 vs ResNet50 | D | 8h |
| Grid search siêu tham số SVM & RF trên tập validation (5-fold) | D | 8h |
| Bổ sung augmentation (flip/crop/jitter nhất quán theo clip) + đo lại | E | 10h |
| Chạy 5 seed, báo cáo mean±std, McNemar test | E | 6h |
| **Viết Chương 3 (Phương pháp đề xuất)** — tự vẽ sơ đồ pipeline bằng draw.io | F | 16h |
| Viết mục "Các nghiên cứu liên quan" vào Chương 2 | F | 8h |

**Cột mốc T2:** ✅ Bảng 4.1 đầy đủ ≥5 dòng · ✅ 3 bảng ablation · ✅ Chương 3 xong bản nháp

### 🟡 TUẦN 3 (14/08 – 20/08): NÂNG TẦM + VIẾT

| Nhiệm vụ | Người | Giờ |
|---|---|---|
| **Fine-tune X3D-S hoặc R(2+1)D-18** trên Colab T4 (pretrained Kinetics-400, ~2h train) | A | 14h |
| **Grad-CAM**: sinh 8 hình heatmap cho ca đúng và ca sai | B | 8h |
| **Phân tích lỗi**: bóc tách confusion matrix, phân loại FN/FP theo nguyên nhân, chọn 6 fail case + trích frame | B+C | 10h |
| **Cross-dataset**: train RWF-2000 → test RLVS (zero-shot) | C | 10h |
| Vẽ toàn bộ hình: ROC, PR, confusion matrix, biểu đồ Accuracy–FPS | D | 8h |
| **Streamlit demo app** (upload → nhãn + confidence + biểu đồ xác suất theo thời gian + Grad-CAM) | D+E | 14h |
| **Viết Chương 4 (Thực nghiệm & Đánh giá)** đầy đủ | E+F | 18h |
| **Viết Chương 5** (kết luận + hạn chế thành thật + hướng phát triển) | F | 6h |
| Viết mục 2.3 (CNN, 3D-CNN, two-stream, video transformer); rút gọn 2.1, 2.2 | F | 10h |
| Viết mục Đạo đức & Quyền riêng tư (Nghị định 13/2023/NĐ-CP, bias, human-in-the-loop) | A | 4h |

**Cột mốc T3:** ✅ Báo cáo đủ 5 chương · ✅ Demo app chạy · ✅ Toàn bộ hình/bảng xong

### 🟢 TUẦN 4 (21/08 – 27/08): ĐÓNG GÓI + DIỄN TẬP

| Nhiệm vụ | Người | Giờ |
|---|---|---|
| Rà soát toàn bộ báo cáo: đánh số hình/bảng, caption, nguồn, thống nhất thuật ngữ, sửa chính tả | Cả nhóm | 12h |
| Kiểm tra chéo mọi con số trong báo cáo khớp với output thật của code | B+D | 6h |
| Hoàn thiện Tài liệu tham khảo (≥20, chuẩn IEEE, ≥60% trong 5 năm) | F | 4h |
| Bảng phân công công việc + danh mục hình/bảng/viết tắt | E | 3h |
| Đổi tên file báo cáo đúng chuẩn | E | 0,5h |
| **Làm 18 slide + 10 slide backup** | C+D | 16h |
| **Quay video demo 90 giây** (1 ca đúng Violence, 1 ca đúng NonViolence, 1 ca fail có giải thích) | D | 6h |
| Dọn repo: README chuẩn, notebook đã chạy có output đầy đủ, tag release, xóa file rác | A | 6h |
| **Diễn tập lần 1** — bấm giờ, cả nhóm ngồi nghe, ghi lỗi | Cả nhóm | 4h |
| **Diễn tập lần 2** — chất vấn chéo, mỗi người trả lời 6 câu trong bộ 32 câu ở §12 | Cả nhóm | 4h |
| Chuẩn bị plan B: laptop dự phòng, video demo offline, bản PDF báo cáo in sẵn | E | 3h |

**Cột mốc T4:** ✅ Báo cáo final · ✅ Slide + backup · ✅ Video demo · ✅ 2 buổi diễn tập · ✅ Repo sạch

### Ước lượng khối lượng tổng

| Tuần | Giờ công | Rủi ro |
|---|---|---|
| T1 | ~64h | **Cao** — nếu không khôi phục được module hoặc extract features quá chậm thì cả kế hoạch trượt |
| T2 | ~100h | Trung bình |
| T3 | ~102h | Trung bình — X3D cần Colab, có thể tắc GPU quota |
| T4 | ~65h | Thấp |
| **Tổng** | **~330h** | ≈ 55h/người, ≈ 14h/tuần/người |

⚠️ **Cảnh báo:** Đây là kế hoạch **căng**. Nếu chỉ có 3 người thực sự làm việc, hãy cắt Tuần 3 xuống còn Grad-CAM + phân tích lỗi (bỏ X3D và cross-dataset), giữ nguyên T1, T2, T4. Ưu tiên tuyệt đối: **T1 > viết Chương 3+4 > T2 > T3**.

---

## 15. ĐÁNH GIÁ TỔNG THỂ

### 15.1 Điểm theo thang 100 (trạng thái hôm nay, 30/07/2026)

| Hạng mục | Điểm | Lý do |
|---|---|---|
| **Ý tưởng** | **55**/100 | Bài toán đúng, có ý nghĩa xã hội, dataset chuẩn. Nhưng cách tiếp cận lạc hậu ~10 năm và lệch khỏi trọng tâm môn Nâng cao |
| **Giá trị nghiên cứu** | **8**/100 | Không có câu hỏi nghiên cứu, không tổng quan, không trích dẫn, không ablation, không so sánh, không đóng góp |
| **Giá trị ứng dụng** | **12**/100 | Bài toán rất có giá trị thực tế, nhưng sản phẩm bằng 0: không UI, không API, không đo được throughput, code không chạy |
| **Thuật toán** | **25**/100 | Pipeline thiết kế module hóa hợp lý và code style sạch (type hints, docstring, logging, pathlib). Nhưng: mất hoàn toàn thông tin thời gian, train/inference mismatch, không tuning, và **thiếu 4 module cốt lõi** |
| **Thực nghiệm** | **0**/100 | Không tồn tại một con số nào. 6/6 notebook chưa chạy |
| **Báo cáo** | **22**/100 | Chương 1 và một phần Chương 2 viết được. Nhưng thiếu 3/5 chương, 0 trích dẫn, 0 biểu đồ, 9/10 hình không nguồn, sơ đồ mô tả sai hệ thống |
| **Slide** | **0**/100 | Không có |
| **Demo** | **0**/100 | Không có; và CLI không chạy được |
| **Mức độ hoàn thiện** | **15**/100 | Ước tính hoàn thành ~20–25% khối lượng cần thiết |

**Điểm tổng hợp có trọng số:** ≈ **17/100**

### 15.2 Nếu bảo vệ NGAY HÔM NAY

| Chỉ số | Dự báo |
|---|---|
| **Điểm dự kiến** | **2,5 – 4,0 / 10** |
| **Xếp loại** | **Không đạt / Kém** |
| **Xác suất ĐẠT (≥5,0)** | **~10–15%** — và chỉ trong trường hợp hội đồng không yêu cầu chạy code, không hỏi kết quả thực nghiệm, và không mở phần Tài liệu tham khảo. Xác suất cả ba điều đó cùng xảy ra là rất thấp |
| **Xác suất XUẤT SẮC (≥9,0)** | **~0%** |
| **Kịch bản xấu nhất** | Hội đồng yêu cầu chạy `python main.py explore` tại chỗ → `ModuleNotFoundError` → phát hiện repo chết → phát hiện `setup.md` là prompt AI → phát hiện báo cáo thiếu 3 chương và 0 trích dẫn → **yêu cầu làm lại toàn bộ** |

### 15.3 Dự báo NẾU thực hiện đầy đủ kế hoạch 4 tuần

| Kịch bản | Điểm | Xác suất |
|---|---|---|
| Chỉ hoàn thành Tuần 1 (có số baseline + Ch.3, Ch.4 sơ sài) | 5,5 – 6,5 | Đạt, Trung bình |
| Hoàn thành T1 + T2 (có nhánh chuyển động + ablation + báo cáo đủ) | 7,0 – 8,0 | **Khá — mục tiêu thực tế nhất** |
| Hoàn thành T1+T2+T3+T4 đầy đủ | 8,5 – 9,3 | Giỏi/Xuất sắc — cần cả 6 người thực sự làm |
| Thêm cross-dataset + bài viết dạng workshop paper | 9,0 – 9,5 | Xuất sắc; đủ chất lượng gửi hội thảo trong nước (FAIR, NICS, KSE) |

---

## 🎯 TỔNG HỢP CUỐI CÙNG

### A. 10 VIỆC QUAN TRỌNG NHẤT CẦN LÀM NGAY (theo đúng thứ tự)

1. **Khôi phục 4 module bị thiếu** — `src/data/dataset.py`, `src/data/video_loader.py`, `src/models/svm_model.py`, `src/models/random_forest_model.py`. **Không có việc gì khác quan trọng hơn việc này.** Không có nó, mọi thứ còn lại đều vô nghĩa. *(Hạn: 02/08)*
2. **Chạy `pytest` xanh thật 6/6 file**, rồi sửa lại tuyên bố "9 tests pass" trong `HOW_TO_RUN.md`. *(Hạn: 03/08)*
3. **Tải RWF-2000 và xác minh split 1600/400 khớp bản gốc**; tách thêm 20% train làm validation. *(Hạn: 03/08)*
4. **Chạy full pipeline → lấy bộ số thật đầu tiên.** Dù kết quả xấu cũng phải có. *(Hạn: 06/08)*
5. **Sửa train/inference mismatch** — thống nhất mean-pool ở cả hai đầu. *(Hạn: 04/08)*
6. **Xóa `setup.md` khỏi repo** và sửa `README.md` dòng 3 ("Data Mining" → "Thị giác Máy tính Nâng cao"). *(Hạn: ngay hôm nay)*
7. **Xây dựng Tài liệu tham khảo ≥ 20 mục** và viết mục "Các nghiên cứu liên quan". Bắt đầu từ survey arXiv:2209.11680 và paper RWF-2000. *(Hạn: 06/08)*
8. **Thêm nhánh chuyển động (frame-difference + optical flow)** — đây là đóng góp nghiên cứu rẻ nhất và hiệu quả nhất. *(Hạn: 11/08)*
9. **Viết Chương 3 và Chương 4** — hai chương trống hoàn toàn này chiếm phần lớn điểm số. *(Hạn: 18/08)*
10. **Đặt lịch cứng 2 buổi diễn tập** vào tuần 4 và tuyệt đối không dời. *(Hạn: đặt lịch hôm nay)*

### B. 10 LỖI NGHIÊM TRỌNG NHẤT CẦN SỬA

| # | Lỗi | Mức |
|---|---|---|
| 1 | **Repo không chạy được** — 10 import trỏ tới `src/data/` và `src/models/` không tồn tại | 🔴🔴🔴 |
| 2 | **Không có bất kỳ kết quả thực nghiệm nào** — 6/6 notebook `execution_count: null` | 🔴🔴🔴 |
| 3 | **Báo cáo thiếu Chương 3, 4, 5 và Tài liệu tham khảo** — nội dung dừng ở mục 2.2.2 | 🔴🔴🔴 |
| 4 | **Zero trích dẫn trong toàn bộ báo cáo** — kể cả paper của chính dataset đang dùng | 🔴🔴 |
| 5 | **Mất hoàn toàn thông tin thời gian** do mean-pooling, trong khi bài toán được định nghĩa bởi chuyển động — và **chính báo cáo mục 2.1.2b đã tự bác bỏ điều này** | 🔴🔴 |
| 6 | **Train/inference mismatch** — fit trên vector mean-pool, predict trên vector từng frame | 🔴🔴 |
| 7 | **Sơ đồ phương pháp trong báo cáo mô tả sai hệ thống** (Optical Flow, 3D-CNN, SIFT, BoVW, PCA — không có gì được cài đặt) | 🔴🔴 |
| 8 | **`setup.md` — prompt AI 804 dòng — được commit công khai**, để lộ "môn Data Mining, 5 ngày"; `README.md:3` cũng ghi sai môn | 🔴🔴 |
| 9 | **Không có tập validation** — dùng test set để chọn mô hình → số liệu không so sánh được với 87,25% của paper gốc | 🔴 |
| 10 | **Tuyên bố sai sự thật trong tài liệu** — `HOW_TO_RUN.md:172` "9 tests pass" trong khi 4/6 file test không collect nổi | 🔴 |

### C. 10 ĐỀ XUẤT ĐỂ ĐẠT MỨC XUẤT SẮC (A/A+)

1. **Đổi định vị đề tài thành một câu hỏi nghiên cứu, không phải một sản phẩm.** *"Thông tin thời gian đóng góp bao nhiêu vào bài toán phát hiện bạo lực, và cái giá tính toán của nó là gì?"* — Câu hỏi này biến toàn bộ code hiện có thành baseline chính đáng thay vì thành điểm yếu.
2. **Two-stream với nhánh chuyển động (frame-difference + Farnebäck optical flow), late fusion.** Chi phí thấp, chạy CPU, tăng hiệu năng rõ rệt. Đây là đóng góp thực sự đầu tiên.
3. **Temporal head nhẹ** (BiLSTM 1 lớp hoặc TCN hoặc Transformer encoder 2 lớp) trên chuỗi (16, 1280) — chứng minh bằng thực nghiệm rằng mean-pooling là nút thắt cổ chai.
4. **Fine-tune X3D-S hoặc R(2+1)D-18** (Kinetics-400 pretrained, Colab free) và đặt cạnh 87,25% của Flow Gated Network — đây là điểm neo học thuật cho toàn bộ bảng kết quả.
5. **Bốn bảng ablation có hệ thống** (số frame / chiến lược tổng hợp / backbone / augmentation) — thứ phân biệt rõ nhất giữa "báo cáo Thạc sĩ" và "bài tập lớn Đại học".
6. **Grad-CAM + phân tích 6 fail case có hình.** Nếu chỉ ra được mô hình học shortcut theo bối cảnh, đó là một insight thật sự và hội đồng sẽ nhớ.
7. **Cross-dataset generalization**: train RWF-2000 → test zero-shot trên RLVS. Rất ít đồ án môn học làm điều này; đây là điểm khác biệt lớn nhất.
8. **Biểu đồ Accuracy–FPS–Model size + phân tích năng lực triển khai** (bao nhiêu luồng camera/server, chi phí hạ tầng). Đây chính là góc **Hệ thống Thông tin** — hợp ngành đào tạo, và là thứ đa số đồ án CV bỏ qua.
9. **Mục Đạo đức, Bias & Quyền riêng tư**: bias của dataset, hệ quả xã hội của false positive, tuân thủ Nghị định 13/2023/NĐ-CP, nguyên tắc human-in-the-loop. Với đề tài giám sát, thiếu mục này là điểm yếu; có mục này là điểm cộng lớn.
10. **Tính chặt chẽ thực nghiệm ở mức công bố được**: 5 seed với mean±std, McNemar test, split file công bố, version pinned, notebook có output đầy đủ, tag release. Kèm README có mục "Tái lập kết quả". Chuẩn bị đủ mức này thì đề tài **đủ chất lượng gửi FAIR / NICS / KSE**.

---

## 📌 LỜI KẾT CỦA NGƯỜI PHẢN BIỆN

Tôi phải nói thẳng: **ở trạng thái hôm nay, đề tài này chưa thể bảo vệ.** Không phải vì ý tưởng tồi — bài toán tốt, dataset chuẩn, kiến trúc code có tổ chức và code style thực sự sạch. Vấn đề là **giữa tài liệu và hiện thực có một khoảng trống lớn**: README mô tả một hệ thống 6 lệnh CLI mà không lệnh nào chạy được; báo cáo có mục lục 5 chương mà chỉ tồn tại 2; sơ đồ phương pháp vẽ Optical Flow và 3D-CNN trong khi code không có gì trong số đó; `HOW_TO_RUN.md` khẳng định 9 test pass trong khi 4/6 file test còn không import nổi.

Tin tốt là **hầu hết các vấn đề đều sửa được trong 4 tuần**, và phần khó nhất — thiết kế module, code style, khung báo cáo, chương 1 — thì đã xong. Việc còn lại chủ yếu là **thực thi**: khôi phục 4 file thiếu, chạy dữ liệu thật, thêm một nhánh chuyển động, và viết 3 chương.

**Ưu tiên tuyệt đối của tuần này: có được con số thực nghiệm đầu tiên.** Mọi thứ khác — ablation, X3D, Grad-CAM, demo — đều là tùy chọn. Nhưng nếu đến ngày bảo vệ mà vẫn không có một bảng kết quả thật, thì không có kỹ năng thuyết trình nào cứu được đề tài.

Tôi khuyến nghị **họp nhóm trong 48 giờ tới**, phân công theo bảng Tuần 1 ở §14, và chốt cột mốc "pipeline chạy được" vào **ngày 06/08**. Hẹn review lần 2 vào **giữa tuần 2 (khoảng 11–12/08)** để kiểm tra bộ số baseline và bản nháp Chương 3.

---

### Nguồn tham khảo đã tra cứu trong buổi review này

- [RWF-2000: An Open Large Scale Video Database for Violence Detection (arXiv:1911.05913)](https://arxiv.org/abs/1911.05913) — Cheng et al., ICPR 2020, baseline 87,25%
- [RWF-2000 official repository](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
- [An Overview of Violence Detection Techniques: Current Challenges and Future Directions (arXiv:2209.11680)](https://arxiv.org/pdf/2209.11680)
- [CUE-Net: Violence Detection Video Analytics... (arXiv:2404.18952)](https://arxiv.org/pdf/2404.18952) — CVPRW 2024
- [Two-stream Multi-dimensional Convolutional Network for Real-time Violence Detection (arXiv:2211.04255)](https://arxiv.org/pdf/2211.04255)
- [Streamlining Video Analysis for Efficient Violence Detection (arXiv:2412.02127)](https://arxiv.org/html/2412.02127v1)
- [Real-time violence detection and localization through subgroup analysis (PMC11821796)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11821796/) — 2025, 87,2% RWF-2000
- [TwoStreamSepConvLSTM_ViolenceDetection (GitHub)](https://github.com/zahid58/TwoStreamSepConvLSTM_ViolenceDetection) — Islam et al., IJCNN 2021
- [Repository được review: longlouis1222/violence-detection](https://github.com/longlouis1222/violence-detection)
