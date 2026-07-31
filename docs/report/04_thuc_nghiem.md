# CHƯƠNG 4: THỰC NGHIỆM VÀ ĐÁNH GIÁ

> **Ghi chú quan trọng:** các bảng trong chương này được đánh dấu `[CHỜ CHẠY THẬT]` chứa số liệu
> placeholder, KHÔNG phải kết quả thực nghiệm thật. Toàn bộ script sinh ra các bảng này đã được
> viết, kiểm thử cú pháp (`py_compile`), và một phần logic đã được kiểm thử bằng fake backend
> (35/35 unit test pass — xem `HOW_TO_RUN.md`). Lý do chưa có số thật: môi trường phát triển
> phiên bản này không có GPU và không có sẵn bộ dữ liệu RWF-2000 (yêu cầu ký thỏa thuận sử dụng
> và tải ~10GB video — xem `docs/EXPERIMENTS_RUNBOOK.md`). **Việc còn lại duy nhất trước khi nộp
> báo cáo là chạy các lệnh trong `docs/EXPERIMENTS_RUNBOOK.md` trên máy có dataset thật và thay
> các placeholder bằng số liệu thật.**

## 4.1. Môi trường thực nghiệm

| Thành phần | Giá trị |
|---|---|
| Python | 3.12 (venv `.venv`, xác nhận qua `pytest` — xem `HOW_TO_RUN.md`) |
| Hệ điều hành | Windows 11 |
| GPU | NVIDIA GeForce RTX 3060, 12GB VRAM (dùng cho fine-tune PyTorch, mục 3.5.4; TensorFlow chạy CPU-only — xem ghi chú GPU bên dưới) |
| TensorFlow | 2.21.0, CPU-only (xem `requirements.txt`) — TensorFlow ≥2.11 không hỗ trợ GPU trên Windows native (chỉ qua WSL2 hoặc `tensorflow-directml-plugin`); không ảnh hưởng nhiều vì CNN backbone chỉ dùng để trích đặc trưng đóng băng, không huấn luyện |
| PyTorch | 2.6.0+cu124, GPU-enabled (`torch.cuda.is_available() == True`, dùng cho `src/pipeline/finetune_video_model.py`) |
| scikit-learn | 1.9.0 |
| Seed cố định | 42 (`random_state=42` xuyên suốt `src/models/`, `src/pipeline/train.py`) |

## 4.2. Dataset và thiết lập split

- **Dataset:** RWF-2000 [1], 2.000 clip, cân bằng 1000 Fight / 1000 NonFight, 5 giây/clip, 30fps.
- **Split gốc:** `train/` (1.600 clip) + `val/` (400 clip) — dùng làm test set cuối cùng trong đề
  tài (xem ghi chú trong `configs/config.yaml`).
- **Split nội bộ:** `scripts/make_val_split.py` tách 20% của `train/` (stratified theo nhãn, cấp
  video) làm validation, dùng cho grid search siêu tham số (mục 4.3.3) — **không** dùng tập test
  400 clip cho bất kỳ quyết định chọn mô hình/tham số nào.
- **Xác minh nguồn:** trước khi chạy, đối chiếu số lượng và (nếu có thể) checksum file giữa mirror
  Kaggle đang dùng và [repo chính thống](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
  để đảm bảo split khớp với split được dùng để công bố 87,25% — nếu không khớp, mọi so sánh trực
  tiếp với con số này không còn hợp lệ và phải nêu rõ trong Thảo luận (mục 4.5).

**Bảng 4.0 — Thống kê dataset** `[CHỜ CHẠY THẬT — sinh bởi python main.py explore]`

| Split | Fight | NonFight | Tổng |
|---|---|---|---|
| Train (nội bộ, 80%) | `[?]` | `[?]` | `[?]` |
| Validation (nội bộ, 20%) | `[?]` | `[?]` | `[?]` |
| Test (= RWF-2000 val/) | `[?]` | `[?]` | `[?]` |

## 4.3. Thiết kế thực nghiệm

### 4.3.1. Baseline

Appearance-only: MobileNetV2 đóng băng + mean-pooling (16 frame) + SVM/Random Forest — tái lập
đúng thiết kế gốc của đề tài (trước khi bổ sung dòng motion), dùng làm mốc so sánh cho mọi cải
tiến ở các mục sau. Lệnh: `python main.py extract-features --split all && python main.py train &&
python main.py evaluate`.

### 4.3.2. Two-stream (đóng góp chính)

Appearance + motion (frame-diff / optical flow), late fusion — mục 3.4.3. Hai biến thể được chạy
độc lập để so sánh: `motion_mode='frame_diff'` (rẻ) và `motion_mode='optical_flow'` (chính xác
hơn, tốn hơn — đo cả hai để có dữ liệu cho Bảng 4.1 lẫn phân tích chi phí ở mục 4.7).

### 4.3.3. Grid search siêu tham số

`grid_search_svm` / `grid_search_random_forest` (`src/pipeline/train.py`), 5-fold CV trên tập
validation nội bộ. Lưới tham số mặc định:

- SVM: `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {'scale', 0.001, 0.01}`, `kernel ∈ {'rbf', 'linear'}`
- Random Forest: `n_estimators ∈ {100, 300, 500}`, `max_depth ∈ {None, 10, 20}`

### 4.3.4. Ablation study

| Ablation | Giá trị được so sánh | Script | Bảng |
|---|---|---|---|
| Số frame lấy mẫu | 8 / 16 / 32 / 64 | `scripts/run_ablation.py --study num_frames` | 4.2 |
| Chiến lược tổng hợp | mean / max / mean+std / BiLSTM | `scripts/run_ablation.py --study pooling` + `temporal_head.py` | 4.3 |
| Backbone CNN | MobileNetV2 / ResNet50 | `scripts/run_ablation.py --study backbone` | 4.4 |
| Augmentation | none / spatial / spatial+temporal | chạy `extract-features` với/không `ClipAugmentor` | 4.5 |

### 4.3.5. So sánh SOTA

Đối chiếu kết quả của đề tài với baseline gốc RWF-2000 (87,25%) và các công trình SOTA đã khảo sát
ở Chương 2, Bảng 2.1 (Islam et al. ~89,75%, CUE-Net, subgroup analysis 87,2%).

### 4.3.6. Cross-dataset generalization

`scripts/cross_dataset_eval.py --target-dir <RLVS>`: đánh giá zero-shot (không huấn luyện lại) mô
hình tốt nhất trên RWF-2000 lên tập RLVS [6], định lượng khoảng cách tổng quát hóa.

## 4.4. Kết quả thực nghiệm

**Bảng 4.1 — Kết quả chính trên tập test RWF-2000 (400 clip)** `[CHỜ CHẠY THẬT]`

| Mô hình | Acc | P(Vio) | R(Vio) | F1(Vio) | ROC-AUC | AP | Params | Size (MB) | Inference (ms/clip) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| Appearance-only + SVM (baseline gốc) | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` |
| Appearance-only + Random Forest | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` |
| + Motion (frame-diff) + SVM | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` |
| + Motion (optical flow) + SVM | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` |
| + BiLSTM temporal head | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` |
| X3D-S (fine-tuned, mô hình đối chứng) | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` | `[?]` |
| *Flow Gated Network (Cheng et al., 2020) [1]* | *87,25* | — | — | — | — | — | — | — | — | — |
| *SepConv-LSTM (Islam et al., 2021) [9]* | *≈89,75* | — | — | — | — | — | — | — | — | — |

**Bảng 4.2 — Ablation: số frame lấy mẫu** `[CHỜ CHẠY THẬT — scripts/run_ablation.py --study num_frames]`

| num_frames | Accuracy | F1 | Thời gian trích đặc trưng (s/video, ước tính) |
|---|---|---|---|
| 8 | `[?]` | `[?]` | `[?]` |
| 16 | `[?]` | `[?]` | `[?]` |
| 32 | `[?]` | `[?]` | `[?]` |
| 64 | `[?]` | `[?]` | `[?]` |

**Bảng 4.3 — Ablation: chiến lược tổng hợp** `[CHỜ CHẠY THẬT — scripts/run_ablation.py --study pooling]`

| Chiến lược | Accuracy | F1 |
|---|---|---|
| mean (baseline) | `[?]` | `[?]` |
| max | `[?]` | `[?]` |
| mean + std | `[?]` | `[?]` |
| BiLSTM (có học) | `[?]` | `[?]` |

**Bảng 4.4 — Ablation: backbone CNN** `[CHỜ CHẠY THẬT — scripts/run_ablation.py --study backbone]`

| Backbone | Accuracy | F1 | Model size (MB) | Inference (ms/frame) |
|---|---|---|---|---|
| MobileNetV2 | `[?]` | `[?]` | `[?]` | `[?]` |
| ResNet50 | `[?]` | `[?]` | `[?]` | `[?]` |

**Bảng 4.5 — Ablation: augmentation** `[CHỜ CHẠY THẬT]`

| Cấu hình | Accuracy (test) | Accuracy (train) | Gap (overfitting) |
|---|---|---|---|
| Không augmentation | `[?]` | `[?]` | `[?]` |
| Spatial augmentation | `[?]` | `[?]` | `[?]` |
| Spatial + temporal jitter | `[?]` | `[?]` | `[?]` |

**Bảng 4.6 — Cross-dataset generalization (RWF-2000 → RLVS, zero-shot)** `[CHỜ CHẠY THẬT — scripts/cross_dataset_eval.py]`

| | RWF-2000 (in-domain) | RLVS (zero-shot) | Khoảng cách |
|---|---|---|---|
| Accuracy | `[?]` | `[?]` | `[?]` |
| Recall (Violence) | `[?]` | `[?]` | `[?]` |

**Hình bắt buộc** (sinh tự động, xem `results/metrics/`, `results/figures/`):
Confusion matrix mỗi mô hình (`*_confusion_matrix.png`), ROC curve chồng nhau (`roc_curve.png`),
PR curve chồng nhau (`pr_curve.png`), biểu đồ Accuracy–FPS (mục 4.7), CAM overlay
(`results/figures/cam/`), contact sheet fail case (`results/figures/fail_cases/`).

## 4.5. Phân tích và thảo luận (Discussion)

`[CHỜ CHẠY THẬT — điền sau khi có Bảng 4.1–4.6]`. Khung phân tích bắt buộc phải trả lời (không
được chỉ dán bảng số):

1. **Đóng góp của dòng motion có ý nghĩa thống kê không?** Dùng `mcnemar_test()`
   (`src/evaluation/metrics.py`) so sánh appearance-only vs two-stream trên cùng tập test; báo cáo
   `p-value`. Nếu `p < 0.05`, khẳng định chênh lệch không phải do ngẫu nhiên.
2. **Mean-pooling mất bao nhiêu?** Đối chiếu Bảng 4.3 (mean vs mean+std vs BiLSTM) — nếu BiLSTM >
   mean+std > mean rõ rệt, đây là bằng chứng thực nghiệm trực tiếp cho lập luận lý thuyết ở
   Chương 1/3 rằng mean-pooling bỏ lỡ thông tin thời gian.
3. **So với 87,25% (Flow Gated Network):** nếu kết quả tốt nhất thấp hơn, giải thích bằng khác
   biệt kiến trúc (2D-CNN đóng băng + fusion vs 3D-CNN end-to-end); nếu cao hơn/gần bằng, cần kiểm
   tra lại tính hợp lệ của split (mục 4.2) trước khi kết luận.
4. **Overfitting (Bảng 4.5, cột Gap):** khoảng cách train-test lớn → tập 1600 video là nhỏ so với
   không gian đặc trưng 2560 chiều, augmentation cần thiết.
5. **Chi phí đổi lấy độ chính xác:** đối chiếu Bảng 4.1 cột Accuracy với cột FPS/Size — mô hình
   nào nằm trên đường Pareto-optimal (không có mô hình khác vừa chính xác hơn vừa nhanh hơn)?

## 4.6. Phân tích lỗi định tính

`[CHỜ CHẠY THẬT — scripts/error_analysis.py, scripts/class_activation_map.py]`

- **Phân loại lỗi theo nguyên nhân:** với mỗi False Negative (bỏ sót bạo lực) và False Positive
  (báo động giả), gán 1 trong các nhãn nguyên nhân: bạo lực ngắn (<1s), che khuất, đám đông, ánh
  sáng yếu (cho FN); thể thao, đùa giỡn, ôm/tương tác gần, chạy nhảy (cho FP). Lập bảng đếm số
  lượng theo từng nhóm.
- **6 fail case minh họa:** chọn từ `results/figures/fail_cases/`, mỗi ca 4 frame + chú thích lý
  do sai — không được chỉ đưa bảng số mà không có ví dụ trực quan.
- **CAM (Class Activation Mapping):** dùng `scripts/class_activation_map.py` (xem giải thích kỹ
  thuật — vì sao dùng CAM chứ không phải Grad-CAM — ngay trong docstring của script) để kiểm tra
  mô hình nhìn vào vùng có người tương tác hay nhìn vào bối cảnh (background). Nếu heatmap tập
  trung vào background ở các ca sai, đây là bằng chứng mô hình học "shortcut" theo bối cảnh thay
  vì học hành vi — hạn chế cần nêu rõ ở Chương 5.

## 4.7. Chi phí tính toán và khả năng triển khai

`[CHỜ CHẠY THẬT — scripts/benchmark_latency.py]`

**Bảng 4.7 — Yêu cầu triển khai**

| | Baseline (appearance-only) | Two-stream (optical flow) | X3D-S fine-tuned |
|---|---|---|---|
| FPS (video/s, CPU) | `[?]` | `[?]` | `[?]` |
| Model size (MB) | `[?]` | `[?]` | `[?]` |
| Peak RAM (MB) | `[?]` | `[?]` | `[?]` |
| Số luồng camera tối đa/server (ước tính) | `[?]` | `[?]` | `[?]` |

Biểu đồ scatter Accuracy (trục y) vs FPS (trục x), kích thước điểm = model size, giúp trả lời câu
hỏi triển khai thực tế: mô hình nào phù hợp cho hệ thống nhiều camera đồng thời trên CPU, mô hình
nào chỉ khả thi khi có GPU.

## 4.8. Đạo đức và quyền riêng tư

- **Bias của dataset:** RWF-2000 thu thập từ YouTube nên thiên lệch về cảnh "đáng quay/đáng
  đăng"; đa số góc camera cao, độ phân giải thấp — mô hình có thể không tổng quát tốt sang bối
  cảnh/văn hóa khác (một phần được kiểm chứng bằng cross-dataset, mục 4.3.6/Bảng 4.6).
- **Hệ quả của False Positive:** trong triển khai thực tế, báo động giả liên tục dẫn đến "cảnh báo
  mệt mỏi" (alert fatigue), giảm hiệu quả giám sát; hệ thống nên được thiết kế **human-in-the-loop**
  — mô hình chỉ đưa ra gợi ý/cảnh báo, quyết định cuối cùng (can thiệp) do con người thực hiện,
  không tự động hóa hoàn toàn.
- **Tuân thủ pháp lý:** hệ thống giám sát video liên quan dữ liệu cá nhân (hình ảnh khuôn mặt) và
  phải tuân thủ Nghị định 13/2023/NĐ-CP về bảo vệ dữ liệu cá nhân nếu triển khai tại Việt Nam —
  bao gồm thông báo cho người bị giám sát, giới hạn mục đích sử dụng, và thời gian lưu trữ.
- **Giấy phép dataset:** RWF-2000 yêu cầu đăng ký sử dụng cho mục đích nghiên cứu — nêu rõ nguồn
  và điều khoản sử dụng khi công bố kết quả.
