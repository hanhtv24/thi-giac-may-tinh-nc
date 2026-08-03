# KẾ HOẠCH TRIỂN KHAI — ĐỀ TÀI "PHÁT HIỆN BẠO LỰC TRONG VIDEO"

**Chuyển đổi từ:** [Biên bản phản biện nội bộ](PHAN_BIEN_NOI_BO_ViolenceDetection.md)
**Nhóm:** 6 (M25CQHT01) — 6 thành viên · **GVHD:** PGS.TS. Phạm Văn Cường
**Ngày lập kế hoạch:** 31/07/2026 · **Ngày bảo vệ dự kiến:** 28–31/08/2026
**Repo làm việc:** `thi_giac_may_tinh/violence-detection` (đã clone)

---

## 1. EXECUTIVE SUMMARY

### 1.1 Bản chất công việc

Bản phản biện liệt kê **42 rủi ro** (12 🔴 / 19 🟠 / 11 🟢) và **30 khuyến nghị**. Toàn bộ được chuyển thành **104 công việc có thể giao khoán** thuộc 7 nhóm, tổng **≈ 395 giờ công**.

Với 6 thành viên trong 4 tuần, mức tải là **≈ 16,5 giờ/người/tuần**. Đây là mức căng nhưng khả thi nếu **cả 6 người cùng làm**. Kế hoạch được thiết kế phân tầng để có thể cắt giảm mà không sụp đổ:

| Đường đi | Giờ công | Kết quả kỳ vọng |
|---|---|---|
| **Core path (P1 only)** — bắt buộc để bảo vệ được | ≈ 195h | 6,5 – 7,0 |
| **Standard path (P1+P2)** — mục tiêu thực tế | ≈ 310h | 7,5 – 8,3 |
| **Full path (P1+P2+P3)** — mục tiêu tối đa | ≈ 395h | 8,7 – 9,3 |

### 1.2 Ba nút thắt quyết định toàn bộ tiến độ

| # | Nút thắt | Hạn chót cứng | Nếu trượt |
|---|---|---|---|
| **B1** | Khôi phục 4 module thiếu → `pytest` xanh 6/6 | **02/08** | Mọi việc sau đó dừng. Không có đường vòng. |
| **B2** | Có bộ số thực nghiệm baseline đầu tiên | **06/08** | Chương 4 không viết được → mất ~35% điểm |
| **B3** | Chương 3 + Chương 4 hoàn thành bản nháp | **18/08** | Không đủ thời gian rà soát → lỗi số liệu lọt vào bản final |

### 1.3 Nguyên tắc điều hành

1. **Không ai được viết Chương 4 trước khi có số thật.** Cấm tuyệt đối việc điền số giả để "viết trước".
2. **Mỗi con số trong báo cáo phải truy ngược được về một file trong `results/`.** Ai viết số nào, ghi tên file nguồn vào comment.
3. **Test set (400 clip) chỉ được chạm 1 lần duy nhất**, ở tuần 4, sau khi đã chốt mô hình trên validation.
4. **Daily standup 15 phút, 21:00 mỗi ngày** trên nhóm chat: hôm nay xong gì / mai làm gì / đang tắc ở đâu.
5. **Mọi task đều có Definition of Done (DoD).** Chưa đạt DoD = chưa xong, không tính.

### 1.4 Phân vai 6 thành viên

| Mã | Vai trò | Trách nhiệm chính | Tải (h) |
|---|---|---|---|
| **TV-A** | Code Lead / Infrastructure | Khôi phục module, môi trường, repo hygiene, X3D | 68 |
| **TV-B** | Pipeline & QA | Sửa mismatch, test suite, motion stream, Grad-CAM | 70 |
| **TV-C** | Data Engineer | Dataset, split, frame extraction, augmentation, ablation | 68 |
| **TV-D** | Experiments & Metrics | Metrics, profiling, ablation, biểu đồ, demo app | 70 |
| **TV-E** | DevOps & Demo & Docs | Requirements, README, Streamlit, video demo, slide | 60 |
| **TV-F** | Research & Writing Lead | Related Work, tài liệu tham khảo, Chương 3/4/5 | 62 |

> Nhóm tự ánh xạ 6 tên thật vào 6 mã vai trò và ghi vào bảng phân công của báo cáo (task **RPT-15**).

---

## 2. ACTION ITEMS

Ký hiệu ưu tiên: **P1** = bắt buộc, không có sẽ không bảo vệ được · **P2** = quyết định điểm Khá/Giỏi · **P3** = nâng lên Xuất sắc.

---

## NHÓM 1 — CODE

### CODE-01 · Khôi phục `src/data/dataset.py`
- **Mục tiêu:** Gỡ `ModuleNotFoundError` chặn toàn bộ pipeline.
- **Việc cần làm:** Tạo `src/data/__init__.py` và `src/data/dataset.py`. Cài đặt class `DatasetScanner(train_dir, test_dir)` với method `scan() -> dict[str, list[tuple[Path, str]]]` trả về `{"train": [(video_path, label)], "test": [...]}`. Quét đệ quy các thư mục con làm nhãn (`Fight`, `NonFight`). Chấp nhận đuôi `.avi/.mp4/.mov/.mkv`. Trả về list rỗng nếu thư mục không tồn tại (yêu cầu của `tests/test_dataset.py`). Nhận cả `str` và `Path`.
- **File cần sửa:** `src/data/__init__.py` (mới), `src/data/dataset.py` (mới)
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 4h
- **DoD:** `pytest tests/test_dataset.py` PASS; `python main.py explore` in ra số video mỗi lớp mà không lỗi.
- **Đầu ra:** 2 file Python, 1 test xanh.

### CODE-02 · Khôi phục `src/data/video_loader.py`
- **Mục tiêu:** Cung cấp metadata video cho notebook 02 và cho phần "môi trường thực nghiệm" của báo cáo.
- **Việc cần làm:** Hàm `read_video_meta(path) -> VideoMeta` (dataclass: `fps, width, height, frame_count, duration, path`). Dùng `cv2.VideoCapture`. Ném `IOError` khi không mở được. Tính `duration = frame_count / fps` với bảo vệ chia 0.
- **File cần sửa:** `src/data/video_loader.py` (mới)
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 2h
- **DoD:** `pytest tests/test_video_loader_and_frame_extractor.py` PASS (`meta.frame_count > 0`).
- **Đầu ra:** 1 file Python, 1 test xanh.

### CODE-03 · Khôi phục `src/models/svm_model.py` và `random_forest_model.py`
- **Mục tiêu:** Gỡ import chết ở `train.py:12-13` và `predict.py:12-13`; đảm bảo `predict_proba` hoạt động.
- **Việc cần làm:** `build_svm_pipeline(random_state=42, **kwargs)` trả `Pipeline([("scaler", StandardScaler()), ("svc", SVC(probability=True, random_state=random_state, class_weight="balanced"))])`. **`probability=True` là bắt buộc** — thiếu sẽ làm `predict.py:32` ném `AttributeError`. `build_random_forest_pipeline(random_state=42, n_estimators=300, n_jobs=-1, class_weight="balanced")`. Cả hai nhận tham số ngoài để phục vụ grid search (CODE-11).
- **File cần sửa:** `src/models/__init__.py` (mới), `src/models/svm_model.py` (mới), `src/models/random_forest_model.py` (mới)
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 3h
- **DoD:** `pytest tests/test_models.py` PASS; `joblib.load(...).predict_proba(X)` trả ma trận `(n, 2)`.
- **Đầu ra:** 3 file Python, 1 test xanh.

### CODE-04 · Sửa train/inference mismatch
- **Mục tiêu:** Loại bỏ lỗi phương pháp: model `fit` trên vector mean-pool nhưng `predict` trên vector từng frame.
- **Việc cần làm:** Trong `VideoPredictor.predict()`, thay `extract_frame_features(frames)` bằng `extract_video_feature(frames)` rồi `reshape(1, -1)` trước khi `predict_proba`. Giữ lại `frame_probabilities` cho mục đích trực quan hóa nhưng **tính riêng và ghi chú rõ đây là thông tin phụ trợ, không dùng để ra quyết định**. Cập nhật `VideoPredictionResult.confidence` lấy từ xác suất video-level. Cập nhật `tests/test_predict.py` cho khớp.
- **File cần sửa:** `src/pipeline/predict.py:58-76`, `tests/test_predict.py`
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 3h
- **DoD:** Train và predict dùng **cùng một biểu diễn đặc trưng**; test xanh; chạy `main.py predict` trên 1 video cho kết quả ổn định qua nhiều lần chạy.
- **Đầu ra:** Patch code + test cập nhật + ghi chú 3 dòng để đưa vào Chương 3.

### CODE-05 · Đưa test suite về xanh 6/6 và sửa tuyên bố sai
- **Mục tiêu:** Xóa rủi ro R12 — `HOW_TO_RUN.md:172` khẳng định "9 tests pass" trong khi 4/6 file không collect nổi.
- **Việc cần làm:** Chạy `pytest -v`, sửa mọi lỗi còn lại. Đếm số test thật. Cập nhật `HOW_TO_RUN.md` mục 7 bằng con số đúng. Thêm `pytest.ini` (hoặc `pyproject.toml`) đặt `pythonpath = .` để không phải set `PYTHONPATH` thủ công.
- **File cần sửa:** `HOW_TO_RUN.md:163-173`, `pytest.ini` (mới), các file test nếu cần
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 4h
- **DoD:** `python -m pytest -q` → **6 file, 0 failed, 0 errors**. Ảnh chụp màn hình kết quả lưu vào `docs/evidence/pytest_pass.png`.
- **Đầu ra:** Test suite xanh + screenshot làm bằng chứng khi bảo vệ.

### CODE-06 · Tối ưu `sample_frames` bằng seek
- **Mục tiêu:** Giảm thời gian trích xuất đặc trưng ~9 lần (hiện decode tuần tự toàn bộ video).
- **Việc cần làm:** Thay vòng `while True: cap.read()` bằng `cap.set(cv2.CAP_PROP_POS_FRAMES, idx)` + `cap.read()` cho từng index cần lấy. Giữ fallback về chế độ tuần tự khi seek thất bại (một số codec không seek chính xác) — phát hiện bằng cách so `cap.get(CAP_PROP_POS_FRAMES)` sau khi set.
- **File cần sửa:** `src/preprocessing/frame_extractor.py:19-52`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 4h
- **DoD:** Benchmark trên 50 video: thời gian giảm ≥ 5 lần; số frame và nội dung frame giống hệt bản cũ (so sánh hash).
- **Đầu ra:** Patch + bảng benchmark before/after (dùng cho Chương 4 mục "tối ưu triển khai").

### CODE-07 · Xử lý và thống kê video lỗi
- **Mục tiêu:** Không âm thầm mất mẫu — hiện `frame_count == 0` sẽ `return []` chỉ với 1 warning.
- **Việc cần làm:** Thêm bộ đếm `skipped_videos` vào `FeatureExtractionPipeline`, ghi danh sách video bị loại kèm lý do ra `results/logs/skipped_videos.csv`. In tổng kết cuối mỗi lần chạy: `Processed X/Y videos, skipped Z (list saved to ...)`. Fallback: nếu `CAP_PROP_FRAME_COUNT == 0`, thử đọc tuần tự để đếm frame thật.
- **File cần sửa:** `src/preprocessing/frame_extractor.py:25-28`, `src/pipeline/extract_features.py:92-118`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Chạy full dataset in ra đúng số video xử lý được / bị loại; file CSV tồn tại.
- **Đầu ra:** `results/logs/skipped_videos.csv` — số liệu này **bắt buộc đưa vào Chương 4 mục 4.2**.

### CODE-08 · Sửa lỗi dedup index khi video ngắn
- **Mục tiêu:** Đảm bảo luôn lấy đúng `num_frames`, không âm thầm trả về ít hơn.
- **Việc cần làm:** Khi `total < num_frames`, lặp lại frame cuối (padding) hoặc lấy mẫu có hoàn lại để đủ `num_frames`. Bỏ `set()` dedup, dùng list có thứ tự. Log cảnh báo khi phải padding.
- **File cần sửa:** `src/preprocessing/frame_extractor.py:29-31`
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 1h
- **DoD:** Unit test mới: video 5 frame với `num_frames=16` → trả về đúng 16 frame.
- **Đầu ra:** Patch + 1 test mới.

### CODE-09 · Resize giữ tỉ lệ khung hình
- **Mục tiêu:** Loại bỏ méo hình học do `cv2.resize(frame, (224,224))` trên dataset có độ phân giải đa dạng.
- **Việc cần làm:** Thay bằng resize cạnh ngắn về 256 (giữ aspect ratio) rồi center-crop 224×224. Thêm tham số config `preprocessing.resize_mode: {stretch, shortest_side_crop}` để so sánh được hai chế độ trong ablation.
- **File cần sửa:** `src/preprocessing/frame_extractor.py:42`, `configs/config.yaml`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Cả 2 chế độ chạy được; ảnh output kiểm tra bằng mắt không méo.
- **Đầu ra:** Patch + 1 dòng trong bảng ablation augmentation (EXP-09).

### CODE-10 · Dọn dead code và config gây hiểu nhầm
- **Mục tiêu:** Loại các điểm mà hội đồng có thể chỉ ra là cẩu thả.
- **Việc cần làm:** (a) Xóa `FrameExtractor` khởi tạo thừa ở `main.py:33`. (b) Trong `evaluate_models_from_features`, hiện load `train_features` và tính `y_train` rồi không dùng — **thay vì xóa, hãy dùng nó**: tính và ghi metric trên tập train để chẩn đoán overfitting (phục vụ Q22). (c) `config.yaml:19` `test_size: 0.2` hiện không dùng ở đâu — chuyển thành `validation_size: 0.2` và dùng thật ở CODE-13.
- **File cần sửa:** `main.py:33`, `src/pipeline/train.py:125-155`, `configs/config.yaml:18-20`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** `model_comparison.csv` có thêm cột `Train_Accuracy`; không còn biến khai báo mà không dùng.
- **Đầu ra:** Patch + cột metric train trong bảng kết quả.

### CODE-11 · Grid search siêu tham số + cross-validation
- **Mục tiêu:** Bỏ cấu hình mặc định `SVC(C=1, rbf)` trên không gian 1280 chiều.
- **Việc cần làm:** Thêm `src/pipeline/tune.py` với `GridSearchCV` 5-fold **trên tập validation**, không chạm test. Lưới: SVM `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {scale, 0.001, 0.01}`, `kernel ∈ {linear, rbf}`; RF `n_estimators ∈ {100, 300, 500}`, `max_depth ∈ {None, 10, 20}`, `max_features ∈ {sqrt, log2}`. Xuất toàn bộ `cv_results_` ra CSV. Thêm subcommand `python main.py tune`.
- **File cần sửa:** `src/pipeline/tune.py` (mới), `main.py`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 6h
- **DoD:** `results/metrics/gridsearch_svm.csv` và `gridsearch_rf.csv` tồn tại; best params ghi vào `configs/best_params.yaml`.
- **Đầu ra:** 2 file CSV + bảng "Siêu tham số tối ưu" cho Chương 3, trả lời trực tiếp Q16.

### CODE-12 · Cách ly `FakeModel` khỏi đường chạy production
- **Mục tiêu:** Loại rủi ro demo ra kết quả vô nghĩa mà không báo lỗi (`FakeModel` sinh `np.random.rand`).
- **Việc cần làm:** Chuyển `FakeModel` từ `src/pipeline/extract_features.py` sang `tests/conftest.py`. Nếu vẫn cần cờ `use_fake_backend`, bắt buộc in cảnh báo cấp `ERROR` và ghi `"backend": "FAKE"` vào mọi file output để không thể nhầm lẫn.
- **File cần sửa:** `src/pipeline/extract_features.py:21-27,144-150`, `tests/conftest.py` (mới)
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 2h
- **DoD:** `grep -r "np.random.rand" src/` không còn kết quả; test vẫn xanh.
- **Đầu ra:** Patch + `conftest.py`.

### CODE-13 · Cấu trúc lại split train/validation/test
- **Mục tiêu:** Hiện chỉ có train/test (dùng `val` của RWF-2000 làm test) → không có tập validation, mọi tinh chỉnh đều rò rỉ vào test.
- **Việc cần làm:** Mở rộng `DatasetScanner` hỗ trợ 3 split. Viết `scripts/make_splits.py` tách **20% từ 1600 clip train** làm validation, **stratified theo lớp và group theo video_id**, seed cố định. Xuất `data/splits/train.txt`, `val.txt`, `test.txt` (đường dẫn tương đối + nhãn) và **commit 3 file này vào git** để tái lập được. Cập nhật `config.yaml` thành `train_dir / val_dir / test_dir`.
- **File cần sửa:** `scripts/make_splits.py` (mới), `src/data/dataset.py`, `configs/config.yaml:1-4`, `main.py`
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 5h
- **DoD:** 3 file split tồn tại, tổng 2000 clip, không giao nhau (assert trong script); tỉ lệ lớp cân bằng ở cả 3 tập.
- **Đầu ra:** 3 file split + đoạn mô tả cho Chương 4 mục 4.2, trả lời trực tiếp Q6.

### CODE-14 · Bổ sung ROC curve, PR curve, Average Precision, threshold analysis
- **Mục tiêu:** Lấp 4 metric bắt buộc còn thiếu trong `metrics.py`.
- **Việc cần làm:** Thêm `save_roc_curve()`, `save_pr_curve()` (nhiều model chồng nhau trên cùng 1 hình), tính `average_precision_score`, và `threshold_analysis()` quét ngưỡng 0,05→0,95 xuất bảng `threshold, precision, recall, f1, n_false_alarm`. Bổ sung `Average Precision` vào `model_comparison.csv`.
- **File cần sửa:** `src/evaluation/metrics.py`
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 6h
- **DoD:** Sinh được `results/figures/roc_all_models.png`, `pr_all_models.png`, `results/metrics/threshold_analysis.csv`.
- **Đầu ra:** 2 hình + 1 CSV, dùng cho Chương 4 và slide 13, trả lời Q20.

### CODE-15 · Module đo chi phí tính toán
- **Mục tiêu:** Báo cáo mục 1.2 đã hứa "thời gian xử lý" nhưng không có dòng code nào đo.
- **Việc cần làm:** Tạo `src/evaluation/profiling.py`: đo tách bạch **decode+sampling / feature extraction / classification**, tính latency trung bình (ms/clip), FPS, hệ số real-time (5000ms ÷ latency), model size trên đĩa (MB), peak RAM (`tracemalloc` + `psutil`), thời gian huấn luyện. Xuất `results/metrics/profiling.csv`. Chạy 3 lần lấy trung bình, ghi rõ cấu hình CPU/RAM.
- **File cần sửa:** `src/evaluation/profiling.py` (mới), `main.py` (subcommand `profile`)
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 6h
- **DoD:** `profiling.csv` có đủ 7 cột cho mọi mô hình trong bảng kết quả.
- **Đầu ra:** CSV + biểu đồ Accuracy–FPS (slide 16), trả lời Q23, Q24.

### CODE-16 · Module augmentation (spatial + temporal)
- **Mục tiêu:** Hiện không có một dòng augmentation nào, trong khi tập train chỉ 1.280 clip sau khi tách validation.
- **Việc cần làm:** Tạo `src/preprocessing/augmentation.py`. **Ràng buộc quan trọng: mọi phép biến đổi không gian phải áp dụng đồng nhất cho cả 16 frame của cùng một clip** — sinh tham số 1 lần rồi áp cho cả clip. Gồm: `RandomHorizontalFlip(0.5)`, `RandomResizedCrop(224, scale=(0.7,1.0))`, `ColorJitter(0.3,0.3,0.2)`, `RandomGrayscale(0.1)`, `GaussianBlur`, JPEG compression. Temporal: random start offset, temporal jitter khi chọn index. Cờ bật/tắt trong config.
- **File cần sửa:** `src/preprocessing/augmentation.py` (mới), `src/preprocessing/frame_extractor.py`, `configs/config.yaml`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 10h
- **DoD:** Unit test kiểm chứng 16 frame cùng clip nhận **cùng một** phép flip/crop; xuất 1 hình lưới minh họa augmentation cho báo cáo.
- **Đầu ra:** Module + hình minh họa + 1 dòng trong bảng ablation EXP-09.

### CODE-17 · Nhánh chuyển động 1 — frame difference
- **Mục tiêu:** Đóng góp nghiên cứu rẻ nhất, khắc phục việc mean-pooling triệt tiêu thông tin thời gian.
- **Việc cần làm:** Tạo `src/features/motion_extractor.py`. Tính `|f_t − f_{t−1}|` cho 15 cặp frame liên tiếp, chuẩn hóa về [0,255], đưa qua cùng MobileNetV2 → mean-pool → vector 1280-d. Hàm `extract_motion_feature(frames) -> np.ndarray`.
- **File cần sửa:** `src/features/motion_extractor.py` (mới)
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 6h
- **DoD:** Đầu ra shape `(1280,)`; unit test với clip giả (chuyển động biết trước) cho vector khác rõ rệt so với clip tĩnh.
- **Đầu ra:** Module + 1 dòng trong Bảng 4.1.

### CODE-18 · Nhánh chuyển động 2 — Farnebäck optical flow
- **Mục tiêu:** Đặc trưng chuyển động chất lượng cao hơn frame-difference, vẫn chạy được trên CPU.
- **Việc cần làm:** Dùng `cv2.calcOpticalFlowFarneback` trên ảnh xám cho 15 cặp frame. Encode `(magnitude, angle)` thành ảnh 3 kênh theo chuẩn HSV flow visualization → MobileNetV2 → mean-pool. Cache flow ra đĩa vì tính lại rất tốn. Đo và ghi lại chi phí ms/cặp frame (phục vụ Q15).
- **File cần sửa:** `src/features/motion_extractor.py`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 10h
- **DoD:** Sinh được `data/features/train_flow_features.pkl`; xuất 4 ảnh minh họa optical flow cho báo cáo và slide 10.
- **Đầu ra:** Feature file + 4 hình minh họa + số đo chi phí.

### CODE-19 · Late fusion và các chiến lược tổng hợp
- **Mục tiêu:** Ghép 2 nhánh và cung cấp hạ tầng cho ablation aggregation.
- **Việc cần làm:** Hàm `fuse_features(appearance, motion, mode)` với `mode ∈ {concat, weighted_sum}`. Tách riêng `aggregate(frame_features, strategy)` với `strategy ∈ {mean, max, mean_std, mean_std_delta, vlad}`. Cấu hình qua YAML để chạy ablation bằng cách đổi config, không sửa code.
- **File cần sửa:** `src/features/aggregation.py` (mới), `src/pipeline/extract_features.py`, `configs/config.yaml`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 8h
- **DoD:** 5 chiến lược đều chạy được, xuất đúng shape; `concat` cho vector 2560-d.
- **Đầu ra:** Module + hạ tầng cho EXP-07 và EXP-11/12.

### CODE-20 · Temporal head (BiLSTM / TCN)
- **Mục tiêu:** Chứng minh bằng thực nghiệm rằng mean-pooling là nút thắt cổ chai.
- **Việc cần làm:** Giữ nguyên chuỗi `(16, 1280)` thay vì pool. Cài BiLSTM 1 lớp (hidden 128) và 1D-TCN, huấn luyện với CNN đóng băng. Early stopping trên validation. Train được trên CPU trong vài phút.
- **File cần sửa:** `src/models/temporal_head.py` (mới), `src/pipeline/train_temporal.py` (mới)
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 10h
- **DoD:** Model train hội tụ, lưu checkpoint, đánh giá bằng cùng bộ metric như các model khác.
- **Đầu ra:** 2 dòng mới trong Bảng 4.1 + luận cứ trực tiếp cho câu trả lời Q11.

### CODE-21 · Fine-tune X3D-S hoặc R(2+1)D-18
- **Mục tiêu:** Có điểm neo cận SOTA để đặt cạnh 87,25% của Flow Gated Network.
- **Việc cần làm:** Notebook Colab riêng (`notebooks/07_x3d_finetune.ipynb`) dùng PyTorchVideo hoặc `torchvision.models.video.r2plus1d_18` pretrained Kinetics-400. Đầu vào 16 frame × 224×224. Fine-tune toàn mạng, lr 1e-4, AdamW, cosine schedule, ~15 epoch. Lưu checkpoint và log về Drive. **Chạy trên Colab T4 free, ~1,5–2h.**
- **File cần sửa:** `notebooks/07_x3d_finetune.ipynb` (mới), `src/models/video_backbone.py` (mới)
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 14h
- **DoD:** Accuracy trên test set ghi vào bảng chung; checkpoint lưu trữ; đo cả latency để đưa vào biểu đồ Accuracy–FPS.
- **Đầu ra:** 1 dòng quan trọng nhất trong Bảng 4.1 + notebook có output đầy đủ.

### CODE-22 · Module Grad-CAM
- **Mục tiêu:** Phục vụ phân tích định tính — trả lời "mô hình nhìn vào đâu".
- **Việc cần làm:** Dùng `pytorch-grad-cam` (hoặc tự cài cho Keras qua `tf.GradientTape`). Sinh heatmap trên lớp conv cuối của MobileNetV2, chồng lên frame gốc. Hàm CLI `python main.py explain --video X --out results/figures/gradcam/`.
- **File cần sửa:** `src/evaluation/gradcam.py` (mới), `main.py`
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 8h
- **DoD:** Sinh được ≥ 8 hình heatmap (4 ca đúng, 4 ca sai), độ phân giải in được.
- **Đầu ra:** 8 hình cho Chương 4 mục 4.4 và slide 15, trả lời Q26.

### CODE-23 · Đánh giá cross-dataset
- **Mục tiêu:** Kiểm chứng khả năng tổng quát hóa — điểm khác biệt lớn nhất so với các đồ án cùng loại.
- **Việc cần làm:** Script `scripts/eval_cross_dataset.py`: nạp model đã train trên RWF-2000, chạy zero-shot trên RLVS (và Hockey Fight nếu kịp). Xử lý ánh xạ nhãn khác tên. Báo cáo mức sụt giảm.
- **File cần sửa:** `scripts/eval_cross_dataset.py` (mới)
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 10h
- **DoD:** Bảng 4.6 có số cho ≥ 1 dataset ngoài.
- **Đầu ra:** Bảng cross-dataset, trả lời Q8 và Q27.

### CODE-24 · Seed toàn cục và đảm bảo tái lập
- **Mục tiêu:** Trả lời được Q31 "ai đó chạy lại có ra đúng số không".
- **Việc cần làm:** Hàm `set_global_seed(seed)` set `random`, `numpy`, `PYTHONHASHSEED`, TensorFlow, PyTorch (nếu dùng). Gọi ở đầu mọi entry point. Ghi seed vào mọi file kết quả. Ghi checksum SHA256 của feature file vào `results/manifest.json`.
- **File cần sửa:** `src/utils/seed.py` (mới), `main.py`, `src/pipeline/*.py`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Chạy 2 lần cùng seed → `model_comparison.csv` giống hệt nhau (diff rỗng).
- **Đầu ra:** Module + mục "Tái lập kết quả" trong README.

### CODE-25 · Pin toàn bộ version trong `requirements.txt`
- **Mục tiêu:** Hiện là 13 dòng tên thư viện trần, không tái lập được.
- **Việc cần làm:** Sau khi môi trường ổn định, `pip freeze` và pin chính xác. Ghi rõ Python 3.12 ở đầu file. **Lưu ý môi trường máy: `python` mặc định đang là 3.14.3 — TensorFlow không hỗ trợ; phải dùng `py -3.12`.** Bổ sung mục "Yêu cầu môi trường" vào README.
- **File cần sửa:** `requirements.txt`, `README.md`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Cài lại từ đầu trên máy sạch bằng `py -3.12 -m venv` → pipeline chạy được.
- **Đầu ra:** `requirements.txt` đã pin + mục README.

### CODE-26 · Xóa hoặc viết lại 4 script rác
- **Mục tiêu:** `scripts/extract_frames.py`, `extract_features.py`, `predict_video.py`, `train_models.py` hiện **giống hệt nhau, cùng 62 byte**, chỉ chứa `from main import main`.
- **Việc cần làm:** Hoặc xóa cả 4 và cập nhật README, hoặc viết lại thành wrapper thật gọi đúng subcommand tương ứng. Khuyến nghị: **xóa**, giữ CLI duy nhất qua `main.py`.
- **File cần sửa:** `scripts/*.py`, `README.md:197-205`, `HOW_TO_RUN.md`
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 1h
- **DoD:** Không còn file trùng lặp; README không nhắc tới file không tồn tại.
- **Đầu ra:** Repo gọn.

### CODE-27 · Xóa `setup.md` khỏi repository
- **Mục tiêu:** Loại bỏ file prompt AI 804 dòng đang phơi bày "môn Data Mining, 5 ngày" và danh sách "không triển khai CNN-LSTM".
- **Việc cần làm:** `git rm setup.md`, commit. Nếu muốn lưu nội bộ, chuyển sang thư mục cá nhân ngoài repo. **Cân nhắc `git filter-repo` để xóa khỏi lịch sử** nếu muốn triệt để (lưu ý sẽ rewrite history — thống nhất cả nhóm trước).
- **File cần sửa:** `setup.md` (xóa)
- **Ưu tiên:** 🔴 **P1** — làm **ngay hôm nay**
- **Thời gian:** 0,5h
- **DoD:** `setup.md` không còn ở branch `main`.
- **Đầu ra:** 1 commit.

### CODE-28 · Sửa `README.md` — môn học và các tuyên bố sai
- **Mục tiêu:** Dòng 3 hiện ghi *"Project MVP for a **Data Mining** course topic"*.
- **Việc cần làm:** Đổi thành "Thị giác Máy tính Nâng cao — Cao học HTTT, PTIT". Cập nhật mục Limitations cho khớp phạm vi mới (đã có motion stream, đã có so sánh). Cập nhật cấu trúc thư mục cho khớp thực tế (hiện README mô tả `src/data/` và `src/models/` mà repo không có — sau CODE-01/03 thì sẽ khớp). Thêm mục "Kết quả chính" với bảng tóm tắt và mục "Tái lập kết quả".
- **File cần sửa:** `README.md`
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 3h
- **DoD:** Mọi tuyên bố trong README đều đúng với repo tại thời điểm đọc.
- **Đầu ra:** README chuẩn.

### CODE-29 · Chạy nhiều seed và kiểm định thống kê
- **Mục tiêu:** Không để "mô hình A tốt hơn B 1,2%" trở thành phát biểu vô nghĩa.
- **Việc cần làm:** Script chạy 5 seed cho mỗi cấu hình, xuất `mean ± std`. Cài `mcnemar_test(y_true, pred_a, pred_b)` (statsmodels) so sánh 2 mô hình tốt nhất, báo cáo p-value.
- **File cần sửa:** `scripts/run_multi_seed.py` (mới), `src/evaluation/statistics.py` (mới)
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 6h
- **DoD:** Mọi số trong Bảng 4.1 có dạng `X,X ± σ`; có 1 bảng p-value.
- **Đầu ra:** Bảng kết quả có độ tin cậy thống kê, trả lời Q21.

### CODE-30 · Dọn repo và đóng gói bàn giao
- **Mục tiêu:** Repo sẵn sàng để hội đồng mở ra xem.
- **Việc cần làm:** Chạy lại toàn bộ 6 notebook để có output đầy đủ, commit kèm output. Cập nhật `.gitignore` để **vẫn commit `results/metrics/` và `results/figures/`** (hiện đang bị loại toàn bộ `results/`). Tạo `docs/` chứa báo cáo PDF + slide. Tag `v1.0-defense`. Viết `CONTRIBUTORS.md`.
- **File cần sửa:** `.gitignore`, `notebooks/*.ipynb`, `docs/` (mới), `CONTRIBUTORS.md` (mới)
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 6h
- **DoD:** Clone mới về → mở notebook thấy đầy đủ output → đọc README hiểu ngay kết quả.
- **Đầu ra:** Repo có tag release.

### CODE-31 · Cài đặt các baseline đơn giản để so sánh
- **Mục tiêu:** Bảng kết quả cần mốc dưới, không chỉ có SVM/RF.
- **Việc cần làm:** Cài 4 baseline: (a) random guess, (b) majority class, (c) HOG + SVM, (d) motion-magnitude thủ công (trung bình độ lớn frame-difference) + SVM. Cả 4 chạy qua cùng pipeline đánh giá.
- **File cần sửa:** `src/models/baselines.py` (mới)
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 6h
- **DoD:** 4 dòng đầu tiên của Bảng 4.1.
- **Đầu ra:** Baseline rows — đặc biệt quan trọng: nếu motion-magnitude thủ công **vượt** MobileNetV2 mean-pool thì đó là một phát hiện rất mạnh cho báo cáo.

**Tổng nhóm CODE: 31 task · ≈ 152 giờ**

---

## NHÓM 2 — BÁO CÁO

### RPT-01 · Viết Chương 3 — Phương pháp đề xuất
- **Mục tiêu:** Chương hiện **trống hoàn toàn** (chỉ có trong mục lục).
- **Việc cần làm:** Viết 4 mục: **3.1 Kiến trúc tổng thể** (sơ đồ tự vẽ, mô tả luồng dữ liệu), **3.2 Thu thập và xử lý dữ liệu** (nguồn RWF-2000, giấy phép, split), **3.3 Tiền xử lý video** (uniform sampling, công thức chọn index, resize + center crop, chuẩn hóa MobileNetV2, augmentation), **3.4 Xây dựng mô hình** (kiến trúc MobileNetV2 + công thức depthwise separable conv, chiến lược tổng hợp, nhánh chuyển động + công thức Farnebäck, bộ phân lớp SVM/RF với hàm mục tiêu, bảng siêu tham số). Mỗi lựa chọn phải có **1 đoạn "lý do chọn"**.
- **File cần sửa:** Báo cáo Word, Chương 3
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 16h
- **DoD:** ≥ 12 trang; có ≥ 4 hình tự vẽ; có ≥ 5 công thức đánh số; mọi thành phần trong sơ đồ đều tồn tại trong code.
- **Đầu ra:** Chương 3 hoàn chỉnh.

### RPT-02 · Viết Chương 4 — Thực nghiệm và Đánh giá
- **Mục tiêu:** Chương hiện **trống hoàn toàn** — đây là chương chiếm nhiều điểm nhất.
- **Việc cần làm:** **4.1 Môi trường** (CPU/RAM/OS/Python 3.12/version thư viện, thời gian huấn luyện). **4.2 Dataset** (thống kê RWF-2000, bảng phân bố split 3 tập, số video bị loại từ `skipped_videos.csv`, thảo luận bias, augmentation áp dụng). **4.3 Kết quả huấn luyện** (Bảng 4.1 chính + Bảng 4.2–4.6 ablation, ROC, PR, confusion matrix). **4.4 Đánh giá mô hình** → giao cho RPT-22.
- **File cần sửa:** Báo cáo Word, Chương 4
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 18h
- **DoD:** ≥ 15 trang; ≥ 6 bảng; ≥ 8 hình; **mọi số đều truy ngược được về file trong `results/`**.
- **Đầu ra:** Chương 4 hoàn chỉnh. **Phụ thuộc cứng vào EXP-04 trở đi.**

### RPT-03 · Viết Chương 5 — Kết luận và Hướng phát triển
- **Mục tiêu:** Chương hiện trống.
- **Việc cần làm:** **5.1 Kết luận:** tóm tắt 3–5 phát hiện chính bằng con số cụ thể. **5.2 Hạn chế:** viết thành thật (chỉ phân loại cấp clip, chưa định vị thời điểm/vị trí; chỉ 1 dataset chính; chưa xử lý luồng liên tục; mô hình có dấu hiệu học shortcut theo bối cảnh nếu Grad-CAM cho thấy vậy). **5.3 Hướng phát triển:** temporal action localization trên XD-Violence/UCF-Crime, VLM/CLIP zero-shot, thu thập dữ liệu CCTV Việt Nam.
- **File cần sửa:** Báo cáo Word, Chương 5
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 6h
- **DoD:** ≥ 4 trang; mục Hạn chế có ≥ 3 hạn chế cụ thể, không né tránh.
- **Đầu ra:** Chương 5 + nội dung slide 18, trả lời sẵn Q27 và Q29.

### RPT-04 · Xây dựng Tài liệu tham khảo
- **Mục tiêu:** Toàn bộ 338 đoạn văn hiện **không có một trích dẫn nào**.
- **Việc cần làm:** Dựng thư viện Zotero, nhập ≥ 22 tài liệu (danh sách ở nhóm PAPER), xuất bibliography chuẩn **IEEE**. Chèn citation vào **toàn bộ** các phát biểu cần dẫn nguồn, đặc biệt: mốc lịch sử SVM (Vapnik), Random Forest (Breiman 2001), mọi con số benchmark, mọi định nghĩa thuật ngữ. Kiểm tra ≥ 60% tài liệu trong 5 năm gần đây.
- **File cần sửa:** Báo cáo Word — toàn bộ + mục Tài liệu tham khảo
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 10h
- **DoD:** ≥ 22 mục; mọi mục đều được trích dẫn ít nhất 1 lần trong thân bài; định dạng IEEE nhất quán.
- **Đầu ra:** Mục Tài liệu tham khảo + citation rải khắp báo cáo.

### RPT-05 · Viết mục "Các nghiên cứu liên quan" (Related Work)
- **Mục tiêu:** Báo cáo hiện không có phần này ở cả mục lục lẫn thân bài.
- **Việc cần làm:** Thêm mục 2.4 (hoặc chương riêng). Chia 3 dòng nghiên cứu: (a) phương pháp thủ công (HOG, optical flow, ViF), (b) deep learning không gian–thời gian (C3D, I3D, R(2+1)D, SlowFast, X3D), (c) transformer & self-supervised (TimeSformer, Video Swin, VideoMAE) và nhóm chuyên biệt violence detection. Kết thúc bằng **bảng so sánh 10 công trình** (phương pháp / dataset / accuracy / ưu / nhược) và **1 đoạn "khoảng trống nghiên cứu"** dẫn thẳng vào mục tiêu của nhóm.
- **File cần sửa:** Báo cáo Word, Chương 2 mục mới
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 12h
- **DoD:** ≥ 6 trang; bảng ≥ 10 dòng; mọi dòng có citation.
- **Đầu ra:** Mục Related Work + bảng cho slide 4.

### RPT-06 · Viết lại mục 1.2 và 1.3 theo 6 mục tiêu SMART
- **Mục tiêu:** Loại mâu thuẫn: 1.3 hứa CNN/RNN/LSTM/CNN-LSTM và object detection nhưng không làm.
- **Việc cần làm:** Thay bằng 6 mục tiêu đo lường được (MT1–MT6 trong biên bản phản biện §2). Xóa mọi cam kết về RNN/LSTM/object detection, chuyển xuống mục 5.3 Hướng phát triển. Bổ sung mục tiêu đo chi phí tính toán cho khớp với CODE-15.
- **File cần sửa:** Báo cáo Word, mục 1.2, 1.3
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 4h
- **DoD:** Mỗi mục tiêu có tiêu chí định lượng; đối chiếu 1-1 với các mục của Chương 4 — không mục tiêu nào bị bỏ dở.
- **Đầu ra:** Mục 1.2, 1.3 mới + nội dung slide 5.

### RPT-07 · Viết mục 2.3 — Deep Learning cho video
- **Mục tiêu:** Đây là phần cần dài nhất trong môn Thị giác Máy tính, hiện **trống**.
- **Việc cần làm:** **2.3.1 CNN:** convolution, pooling, receptive field, transfer learning, kiến trúc MobileNetV2 và depthwise separable convolution (có công thức tính chi phí so với conv thường). **2.3.2 Từ ảnh sang video:** 3D-CNN, two-stream, (2+1)D factorization. **2.3.3 Attention & Transformer cho video:** TimeSformer, Video Swin. **2.3.4 RNN/LSTM** (giữ ngắn, chỉ để giải thích vì sao chọn/không chọn).
- **File cần sửa:** Báo cáo Word, mục 2.3
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 10h
- **DoD:** ≥ 8 trang; ≥ 4 hình có nguồn; ≥ 3 công thức.
- **Đầu ra:** Mục 2.3, trả lời sẵn Q12, Q13, Q14.

### RPT-08 · Viết mục 2.2.3 — Decision Tree
- **Mục tiêu:** Mục có trong mục lục, không có nội dung.
- **Việc cần làm:** Viết ngắn gọn 2–3 trang: khái niệm, tiêu chí chia nút (Gini, Entropy — có công thức), overfitting, mối quan hệ với Random Forest. Đặt **trước** mục 2.2.2 cho đúng logic.
- **File cần sửa:** Báo cáo Word, mục 2.2.3 → sắp xếp lại thứ tự
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Có nội dung, có công thức Gini/Entropy, có citation.
- **Đầu ra:** Mục 2.2.3.

### RPT-09 · Rút gọn mục 2.1 (Tổng quan Computer Vision)
- **Mục tiêu:** ~6 đoạn kiến thức nhập môn không phù hợp môn Nâng cao.
- **Việc cần làm:** Rút xuống 1–2 đoạn, chuyển trọng tâm sang định nghĩa bài toán video classification và các thách thức đặc thù. **Giữ nguyên mục 2.1.2** (các thách thức) — đây là phần viết tốt nhất của báo cáo hiện tại.
- **File cần sửa:** Báo cáo Word, mục 2.1
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Giảm ≥ 50% độ dài, không mất thông tin cần thiết.
- **Đầu ra:** Mục 2.1 gọn.

### RPT-10 · Rút gọn và bổ sung công thức cho 2.2.1, 2.2.2
- **Mục tiêu:** Hai mục hiện lặp khuôn 7 tiểu mục y hệt nhau (Khái niệm/Nguyên lý/Áp dụng/Sơ đồ/Ưu/Nhược/Đánh giá), giọng văn máy móc.
- **Việc cần làm:** Rút gọn ~50%. Phá vỡ cấu trúc lặp — viết theo mạch riêng cho từng thuật toán. Bổ sung công thức: hàm mục tiêu SVM (primal + dual), hàm kernel RBF, công thức Gini/Entropy, cơ chế bootstrap của RF. Thêm citation Vapnik và Breiman.
- **File cần sửa:** Báo cáo Word, mục 2.2.1, 2.2.2
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 5h
- **DoD:** Không còn 2 mục dùng chung khung 7 tiểu mục; có ≥ 4 công thức đánh số.
- **Đầu ra:** 2 mục viết lại.

### RPT-11 · Thay 2 sơ đồ phương pháp mô tả sai hệ thống
- **Mục tiêu:** `image7.png` và `image8.png` vẽ Optical Flow, 3D-CNN, SIFT, BoVW, PCA, grayscale/HSV — không có thứ nào trong code. `image8.png` còn mâu thuẫn số học (0.12% / 0.72 / 37.5%).
- **Việc cần làm:** **Xóa cả hai.** Vẽ mới bằng draw.io hoặc Mermaid, mô tả **đúng** hệ thống sau khi hoàn thành: video → uniform sampling 16 frame → 2 nhánh (appearance MobileNetV2 / motion optical flow) → aggregation → concat → SVM/RF → nhãn. **Tuyệt đối không dùng ảnh sinh bằng AI cho sơ đồ kỹ thuật.**
- **File cần sửa:** Báo cáo Word, Chương 3; file nguồn `docs/figures/pipeline.drawio`
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 6h
- **DoD:** Từng khối trong sơ đồ ánh xạ được tới một file/hàm cụ thể trong code; có bảng ánh xạ khối↔module trong Chương 3.
- **Đầu ra:** 2 sơ đồ mới (dùng chung cho báo cáo và slide 7).

### RPT-12 · Chuẩn hóa toàn bộ hình ảnh
- **Mục tiêu:** 10 ảnh nhúng nhưng chỉ 1 caption đánh số; 9 hình không nguồn → rủi ro đạo văn hình ảnh. `image9.png` chỉ 70 byte (hỏng).
- **Việc cần làm:** Đánh số lại toàn bộ theo chương (Hình 2.1, 2.2, 3.1...). Mỗi hình có caption đầy đủ dưới hình. Hình lấy từ nguồn khác phải ghi *"Nguồn: [x]"* và có mục trong Tài liệu tham khảo. Thay hình hỏng. Thêm tham chiếu chéo trong thân bài ("như minh họa ở Hình 3.2").
- **File cần sửa:** Báo cáo Word — toàn bộ hình
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 5h
- **DoD:** 100% hình có số + caption + nguồn (nếu không tự tạo); không hình hỏng.
- **Đầu ra:** Hệ thống hình chuẩn + Danh mục hình.

### RPT-13 · Chèn toàn bộ hình kết quả
- **Mục tiêu:** Báo cáo hiện **không có một biểu đồ nào** và không hình nào là kết quả của nhóm.
- **Việc cần làm:** Chèn: confusion matrix (mỗi model), ROC curve chồng, PR curve chồng, biểu đồ cột ablation (số frame, aggregation), scatter Accuracy–FPS, ≥ 8 hình Grad-CAM, 6 fail case có frame minh họa, hình lưới augmentation, hình minh họa optical flow. Tất cả ≥ 300 DPI.
- **File cần sửa:** Báo cáo Word, Chương 4
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 6h
- **DoD:** ≥ 12 hình kết quả do nhóm tự sinh; mọi hình được nhắc tới trong thân bài.
- **Đầu ra:** Bộ hình kết quả. **Phụ thuộc: EXP-18, EXP-19, EXP-20.**

### RPT-14 · Viết mục Đạo đức, Bias và Quyền riêng tư
- **Mục tiêu:** Đề tài giám sát mà không có mục này là điểm yếu; có mục này là điểm cộng lớn.
- **Việc cần làm:** Viết mục riêng (đề xuất đặt ở 4.5 hoặc chương phụ lục): bias của RWF-2000 (nguồn YouTube, góc camera, phân bố địa lý/văn hóa), hệ quả xã hội của false positive (người bị nghi oan), tuân thủ **Nghị định 13/2023/NĐ-CP** về bảo vệ dữ liệu cá nhân, nguyên tắc **human-in-the-loop** (hệ thống chỉ gợi ý, không tự động ra quyết định), điều khoản sử dụng dataset RWF-2000 (yêu cầu ký agreement với tác giả).
- **File cần sửa:** Báo cáo Word, mục mới
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 4h
- **DoD:** ≥ 3 trang; có tham chiếu văn bản pháp luật cụ thể.
- **Đầu ra:** Mục Đạo đức, trả lời sẵn Q8 và Q28.

### RPT-15 · Bảng phân công công việc 6 thành viên
- **Mục tiêu:** Hội đồng thường yêu cầu; repo hiện chỉ có 2 commit từ 1 tài khoản, không có dấu vết đóng góp.
- **Việc cần làm:** Bảng: Họ tên / MSHV / Vai trò / Công việc cụ thể / Tỉ lệ đóng góp. Đồng thời **từ tuần 1 mọi người phải commit bằng tài khoản git của chính mình** để lịch sử phản ánh đúng.
- **File cần sửa:** Báo cáo Word, phần đầu; `CONTRIBUTORS.md`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 2h
- **DoD:** Bảng đầy đủ 6 người; `git shortlog -sn` cho thấy ≥ 4 tác giả.
- **Đầu ra:** Bảng phân công + lịch sử git đa tác giả.

### RPT-16 · Danh mục hình, bảng, từ viết tắt
- **Mục tiêu:** Chuẩn trình bày báo cáo Thạc sĩ.
- **Việc cần làm:** Tạo 3 danh mục tự động bằng chức năng Word (Insert Caption + Insert Table of Figures). Danh mục viết tắt: CNN, SVM, RF, ROC, AUC, PR, FPS, RWF, SOTA, IoU, mAP...
- **File cần sửa:** Báo cáo Word, phần đầu
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 2h
- **DoD:** 3 danh mục tự cập nhật được, số trang khớp.
- **Đầu ra:** 3 danh mục.

### RPT-17 · Sửa lỗi chính tả, đánh số mục và trang bìa
- **Mục tiêu:** Xóa các lỗi cẩu thả dễ thấy.
- **Việc cần làm:** Sửa **"hát hiện bạo lực"** → "Phát hiện bạo lực" (mục 2.1.2); **"Non-Violenc"** → "Non-Violence" (caption Hình 2.1); mã số học viên bị vỡ dòng trên bìa ("B25CHHT0 / 91" → "B25CHHT091"); đánh số mục lộn xộn ("2. 3.1", "2.3 .2" → "2.3.1", "2.3.2"); tên mục 2.1.1 trong mục lục khác thân bài → thống nhất. Chạy soát chính tả toàn văn.
- **File cần sửa:** Báo cáo Word — toàn bộ
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 4h
- **DoD:** Đọc soát chéo bởi 2 thành viên khác nhau, không còn lỗi.
- **Đầu ra:** Bản sạch lỗi.

### RPT-18 · Đổi tên file báo cáo
- **Mục tiêu:** File hiện tên `ThiGiacMayTinh_Nhom2_FaceRecognition.docx` trong khi nội dung là Nhóm 6, Violence Detection.
- **Việc cần làm:** Đổi thành `ThiGiacMayTinh_Nhom6_PhatHienBaoLucTrongVideo.docx`. Kiểm tra lại toàn bộ metadata file (Author, Title trong Properties).
- **File cần sửa:** Tên file + docProps
- **Ưu tiên:** 🟢 **P3**
- **Thời gian:** 0,5h
- **DoD:** Tên file và metadata khớp nội dung.
- **Đầu ra:** File đúng tên.

### RPT-19 · Cập nhật `HOW_TO_RUN.md`
- **Mục tiêu:** Xóa tuyên bố sai "9 tests pass" và bổ sung quy trình mới.
- **Việc cần làm:** Cập nhật số test đúng. Thêm hướng dẫn `py -3.12 -m venv` (vì máy mặc định Python 3.14 không chạy TensorFlow). Thêm bước `make_splits.py`, `tune`, `profile`, `explain`. Cập nhật cấu trúc dataset 3 tập.
- **File cần sửa:** `HOW_TO_RUN.md`
- **Ưu tiên:** 🟠 **P2**
- **Thời gian:** 3h
- **DoD:** Một người ngoài nhóm làm theo tài liệu, chạy được từ đầu đến cuối.
- **Đầu ra:** Tài liệu vận hành đúng.

### RPT-20 · Rà soát chéo mọi con số trong báo cáo
- **Mục tiêu:** Đảm bảo không con số nào trong báo cáo sai lệch so với output thật.
- **Việc cần làm:** Lập bảng đối chiếu: mỗi con số trong báo cáo ↔ file nguồn trong `results/` ↔ người xác nhận. Hai người kiểm chéo, không ai tự kiểm số của mình.
- **File cần sửa:** Báo cáo Word — toàn bộ; `docs/number_audit.csv` (mới)
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 6h
- **DoD:** 100% số liệu có nguồn truy vết; bảng audit đầy đủ.
- **Đầu ra:** `number_audit.csv` — cũng là "bảo hiểm" khi hội đồng hỏi bất kỳ con số nào.

### RPT-21 · Viết mục 4.2 — Mô tả dataset và giao thức đánh giá
- **Mục tiêu:** Phần này quyết định độ tin cậy của toàn bộ kết quả.
- **Việc cần làm:** Nêu rõ: nguồn dataset và citation Cheng et al. 2020; **xác nhận dùng đúng split công bố** để so sánh trực tiếp được với 87,25%; bảng phân bố 3 tập; số video bị loại; thảo luận cân bằng lớp 1:1 và **hạn chế về tính đại diện** (thực tế có thể 1:1000) → lý do bổ sung PR/AP; bias dataset.
- **File cần sửa:** Báo cáo Word, mục 4.2
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 5h
- **DoD:** Người đọc tái lập được split từ mô tả; trả lời sẵn Q5, Q6, Q7.
- **Đầu ra:** Mục 4.2.

### RPT-22 · Viết mục 4.4 — Phân tích kết quả theo 6 lớp
- **Mục tiêu:** Không để báo cáo chỉ dừng ở "đưa bảng số".
- **Việc cần làm:** Viết theo đúng 6 lớp: (1) định lượng — giải thích **cơ chế** tại sao tốt/chưa tốt, không chỉ đọc số; (2) phân tích lỗi — bóc tách confusion matrix, nêu rõ FN nguy hiểm hơn FP trong bài toán an ninh; (3) fail case cụ thể có hình; (4) định tính bằng Grad-CAM — mô hình nhìn người hay nhìn background; (5) slice analysis theo độ phân giải/số người/ánh sáng; (6) phân tích chi phí triển khai.
- **File cần sửa:** Báo cáo Word, mục 4.4
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 10h
- **DoD:** Đủ 6 lớp; ≥ 6 fail case có hình; có ít nhất 1 kết luận phản trực giác hoặc bất ngờ.
- **Đầu ra:** Mục 4.4 — phần "ăn điểm" nhất của báo cáo. **Phụ thuộc: EXP-19, EXP-20, EXP-21.**

**Tổng nhóm BÁO CÁO: 22 task · ≈ 140 giờ**

---

## NHÓM 3 — THỰC NGHIỆM

### EXP-01 · Tải RWF-2000 và xác minh tính toàn vẹn của split
- **Mục tiêu:** Nếu mirror Kaggle đã trộn lại split, mọi so sánh với 87,25% đều vô nghĩa.
- **Việc cần làm:** Tải bộ Kaggle `daniazehra/rwf-2000`. Đếm chính xác: train 1600 (800/800), val 400 (200/200). **Đối chiếu danh sách tên file với repo gốc** `mchengny/RWF2000-Video-Database-for-Violence-Detection`. Kiểm tra không có file trùng tên giữa 2 split. Ghi lại kết luận xác minh.
- **File cần sửa:** `data/raw/`, `docs/dataset_verification.md` (mới)
- **Ưu tiên:** 🔴 **P1**
- **Thời gian:** 8h
- **DoD:** Văn bản xác minh có số liệu; nếu **không** khớp split gốc → phải ghi rõ trong báo cáo là "không so sánh trực tiếp được".
- **Đầu ra:** Dataset sẵn sàng + văn bản xác minh (trả lời Q6).

### EXP-02 · Sinh 3 split và kiểm tra thống kê
- **Mục tiêu:** Có tập validation độc lập.
- **Việc cần làm:** Chạy `scripts/make_splits.py` (CODE-13). Kiểm tra: không giao nhau, cân bằng lớp, seed cố định. Vẽ biểu đồ phân bố cho báo cáo.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 2h
- **DoD:** 3 file split commit vào git; biểu đồ phân bố sinh xong.
- **Đầu ra:** Split files + 1 hình cho mục 4.2.

### EXP-03 · Trích xuất đặc trưng appearance toàn bộ dataset
- **Mục tiêu:** Có `train/val/test_features.pkl` — đầu vào cho mọi thí nghiệm sau.
- **Việc cần làm:** Chạy `python main.py extract-features --split all`. Ước lượng 3–6h CPU → **chạy qua đêm**. Ghi lại thời gian thực tế (dùng cho mục 4.1).
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 3h thao tác + ~5h máy
- **DoD:** 3 file `.pkl` tồn tại, shape đúng `(N, 1280)`; `skipped_videos.csv` sinh ra.
- **Đầu ra:** Feature files + số liệu thời gian.

### EXP-04 · Train + evaluate baseline SVM/RF — **BỘ SỐ ĐẦU TIÊN**
- **Mục tiêu:** **Cột mốc quan trọng nhất của toàn dự án.** Có con số thật đầu tiên.
- **Việc cần làm:** `python main.py train` rồi `evaluate`. Ghi nhận Accuracy/P/R/F1/ROC-AUC cho cả SVM và RF, trên cả validation và test. Sinh confusion matrix và classification report.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** `results/metrics/model_comparison.csv` có số thật; báo cáo ngay cho cả nhóm trong daily standup.
- **Đầu ra:** Bộ số baseline. **Đây là điều kiện tiên quyết để bắt đầu viết Chương 4.**

### EXP-05 · Chạy 4 baseline đơn giản
- **Mục tiêu:** Có mốc dưới cho bảng so sánh.
- **Việc cần làm:** Chạy random, majority, HOG+SVM, motion-magnitude+SVM (CODE-31). So sánh với baseline chính.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 6h
- **DoD:** 4 dòng đầu Bảng 4.1.
- **Đầu ra:** Baseline rows.

### EXP-06 · Ablation số frame lấy mẫu (8/16/32/64)
- **Mục tiêu:** Trả lời Q9 bằng dữ liệu thay vì phỏng đoán.
- **Việc cần làm:** Chạy lại extract-features + train cho 4 cấu hình. Ghi cả accuracy lẫn thời gian trích xuất.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h
- **DoD:** Bảng 4.2 đầy đủ 4 dòng, có cột thời gian.
- **Đầu ra:** Bảng 4.2 + biểu đồ cột cho slide 14.

### EXP-07 · Ablation chiến lược tổng hợp
- **Mục tiêu:** Bằng chứng định lượng cho luận điểm "mean-pooling là nút thắt" — nền tảng câu trả lời Q11.
- **Việc cần làm:** Chạy 5 chiến lược: mean / max / mean+std / mean+std+Δ / VLAD.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h
- **DoD:** Bảng 4.3 đầy đủ; xác định được chiến lược tốt nhất và mức chênh so với mean.
- **Đầu ra:** Bảng 4.3 — **kết quả quan trọng nhất về mặt học thuật của đề tài.**

### EXP-08 · Ablation backbone (MobileNetV2 vs ResNet50)
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h
- **DoD:** Bảng 4.4 có cả accuracy, model size và latency cho 2 backbone.
- **Đầu ra:** Bảng 4.4, trả lời Q13.

### EXP-09 · Ablation augmentation
- **Việc cần làm:** 3 cấu hình: không augment / spatial / spatial+temporal. Thêm biến thể resize stretch vs shortest-side-crop.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 6h
- **DoD:** Bảng 4.5; kết luận rõ augmentation có giúp hay không.
- **Đầu ra:** Bảng 4.5.

### EXP-10 · Grid search siêu tham số
- **Việc cần làm:** Chạy `main.py tune` trên validation. Chốt best params, lưu `configs/best_params.yaml`.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h (phần lớn là thời gian máy)
- **DoD:** Có best params; chạy lại baseline với params tối ưu, ghi mức cải thiện.
- **Đầu ra:** Bảng siêu tham số, trả lời Q16.

### EXP-11 · Chạy two-stream với frame-difference
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 6h
- **DoD:** 1 dòng Bảng 4.1; ghi rõ mức tăng so với appearance-only.
- **Đầu ra:** Kết quả two-stream v1.

### EXP-12 · Chạy two-stream với optical flow
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h (flow tính chậm, cần cache)
- **DoD:** 1 dòng Bảng 4.1 + số đo chi phí ms/cặp frame.
- **Đầu ra:** Kết quả two-stream v2 — **đóng góp chính của đề tài.**

### EXP-13 · Chạy temporal head (BiLSTM / TCN)
- **Ưu tiên:** 🟢 **P3** · **Thời gian:** 6h
- **DoD:** 2 dòng Bảng 4.1; đường cong loss/accuracy theo epoch.
- **Đầu ra:** Kết quả temporal head.

### EXP-14 · Fine-tune X3D-S / R(2+1)D-18 trên Colab
- **Ưu tiên:** 🟢 **P3** · **Thời gian:** 8h thao tác + ~2h GPU
- **DoD:** Accuracy trên test set; latency đo trên cùng CPU để so sánh công bằng; notebook có output.
- **Đầu ra:** Dòng cận SOTA trong Bảng 4.1.
- **Rủi ro:** Colab free có thể hết quota GPU → dự phòng: chạy R(2+1)D-18 với ít epoch hơn hoặc dùng Kaggle Notebook (30h GPU/tuần).

### EXP-15 · Chạy 5 seed và kiểm định McNemar
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 6h
- **DoD:** Mọi số chính có dạng `mean ± std`; bảng p-value cho 2 mô hình tốt nhất.
- **Đầu ra:** Số liệu có độ tin cậy thống kê, trả lời Q21.

### EXP-16 · Đánh giá cross-dataset (RWF-2000 → RLVS)
- **Ưu tiên:** 🟢 **P3** · **Thời gian:** 10h (bao gồm tải và chuẩn hóa RLVS)
- **DoD:** Bảng 4.6; ghi rõ mức sụt giảm và phân tích nguyên nhân.
- **Đầu ra:** Bảng cross-dataset — **điểm khác biệt lớn nhất so với các đồ án cùng loại.**

### EXP-17 · Đo chi phí tính toán cho toàn bộ mô hình
- **Việc cần làm:** Chạy `main.py profile` cho mọi mô hình trong Bảng 4.1. Ghi rõ cấu hình phần cứng. Chạy 3 lần lấy trung bình.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** `profiling.csv` đầy đủ; tính được số luồng camera/server.
- **Đầu ra:** Biểu đồ Accuracy–FPS, trả lời Q23, Q24.

### EXP-18 · Sinh ROC, PR, AP và phân tích ngưỡng
- **Việc cần làm:** Chạy các hàm ở CODE-14. Chọn ngưỡng tối ưu theo hướng ưu tiên Recall lớp Violence, quy đổi ra "số báo động giả mỗi ca 8 tiếng".
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 3h
- **DoD:** 2 hình + 1 bảng ngưỡng + 1 khuyến nghị ngưỡng vận hành.
- **Đầu ra:** Hình + khuyến nghị, trả lời Q20.

### EXP-19 · Sinh bộ hình Grad-CAM
- **Việc cần làm:** Chọn 4 ca đúng và 4 ca sai đại diện, sinh heatmap, ghi chú diễn giải cho từng hình.
- **Ưu tiên:** 🟢 **P3** · **Thời gian:** 4h
- **DoD:** 8 hình có chú thích diễn giải; xác định được mô hình có học shortcut hay không.
- **Đầu ra:** 8 hình + kết luận định tính, trả lời Q26.

### EXP-20 · Phân tích lỗi và tuyển chọn fail case
- **Việc cần làm:** Bóc tách confusion matrix. Phân loại FN theo nhóm (bạo lực ngắn <1s, bị che khuất, đám đông, thiếu sáng, camera xa) và FP theo nhóm (thể thao, đùa giỡn, ôm nhau, chạy nhảy, đám đông). Đếm số lượng mỗi nhóm. Chọn 6 fail case tiêu biểu, trích 4 frame mỗi ca kèm xác suất dự đoán.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 10h
- **DoD:** Bảng phân loại lỗi có số lượng; 6 fail case có hình và diễn giải.
- **Đầu ra:** Nội dung cốt lõi mục 4.4, trả lời Q25.

### EXP-21 · Slice analysis
- **Việc cần làm:** Tính accuracy theo lát cắt: độ phân giải video, số người ước lượng trong khung hình, điều kiện sáng (ước lượng bằng độ sáng trung bình).
- **Ưu tiên:** 🟢 **P3** · **Thời gian:** 5h
- **DoD:** ≥ 2 bảng lát cắt; chỉ ra được mô hình gãy ở đâu.
- **Đầu ra:** Phân tích chiều sâu cho mục 4.4.

### EXP-22 · Đo metric trên tập train để chẩn đoán overfitting
- **Việc cần làm:** Sau CODE-10, ghi nhận Train/Val/Test accuracy cho mọi mô hình, tính khoảng cách.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 2h
- **DoD:** Bảng 3 cột Train/Val/Test; có nhận định về overfitting.
- **Đầu ra:** Bảng chẩn đoán, trả lời Q22.

**Tổng nhóm THỰC NGHIỆM: 22 task · ≈ 135 giờ**

---

## NHÓM 4 — SLIDE

### SLD-01 · Dựng khung 18 slide
- **Mục tiêu:** Chốt cấu trúc sớm để không phải làm vội tuần cuối.
- **Việc cần làm:** Dựng file theo đúng cấu trúc 18 slide đã thống nhất (bìa → bài toán → thách thức → related work → mục tiêu → dataset → pipeline → sampling → CNN feature → motion stream → classifier → setup → kết quả → ablation → phân tích lỗi → chi phí → demo → kết luận). Đặt placeholder cho hình và số.
- **File cần sửa:** `docs/slides/ThiGiacMayTinh_Nhom6.pptx` (mới)
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 5h
- **DoD:** 18 slide có tiêu đề và placeholder; template thống nhất, font ≥ 24pt.
- **Đầu ra:** Khung slide.

### SLD-02 · Slide 7 — Sơ đồ pipeline tổng thể
- **Mục tiêu:** Slide quan trọng nhất của bài trình bày.
- **Việc cần làm:** Dùng sơ đồ từ RPT-11, phóng full-width, thêm animation xuất hiện từng khối để dẫn dắt người nghe.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h
- **DoD:** Trình bày được sơ đồ trong 90 giây mà người nghe hiểu toàn bộ luồng.
- **Đầu ra:** 1 slide + kịch bản nói.

### SLD-03 · Slide 4 — Related Work
- **Việc cần làm:** Bảng 6 dòng cô đọng (phương pháp / accuracy trên RWF-2000). Dòng cuối in đậm: "khoảng trống nghiên cứu".
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 2h
- **DoD:** ≤ 6 dòng; mỗi dòng ≤ 8 từ.
- **Đầu ra:** 1 slide.

### SLD-04 · Slide 13 — Kết quả chính
- **Việc cần làm:** Bảng chính, tô đậm dòng tốt nhất, có dòng tham chiếu 87,25%. Animation xuất hiện từng dòng.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h
- **DoD:** Người nghe nắm được kết quả trong 30 giây đầu.
- **Đầu ra:** 1 slide + kịch bản 2 phút.

### SLD-05 · Slide 14 — Ablation
- **Việc cần làm:** 2 biểu đồ cột (số frame, aggregation). Không dùng bảng.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 2h · **DoD:** Đọc được từ cuối phòng.
- **Đầu ra:** 1 slide.

### SLD-06 · Slide 15 — Phân tích lỗi + Grad-CAM
- **Việc cần làm:** Confusion matrix + 4 ảnh fail case + 2 heatmap.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h · **DoD:** Có ít nhất 1 insight nêu thành câu.
- **Đầu ra:** 1 slide.

### SLD-07 · Slide 16 — Chi phí và khả năng triển khai
- **Việc cần làm:** Scatter Accuracy vs FPS, chú thích số luồng camera/server.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 2h · **DoD:** Kết luận triển khai nêu thành 1 câu.
- **Đầu ra:** 1 slide.

### SLD-08 · Slide 10 — Nhánh chuyển động (slide "wow")
- **Việc cần làm:** Ảnh optical flow trực quan cạnh frame gốc, kèm con số cải thiện.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h
- **DoD:** Đây phải là slide gây ấn tượng mạnh nhất.
- **Đầu ra:** 1 slide.

### SLD-09 · 10 slide backup
- **Việc cần làm:** Công thức SVM đầy đủ; kiến trúc MobileNetV2; bảng siêu tham số chi tiết; bảng kết quả đầy đủ mọi cấu hình; kết quả kiểm định thống kê; cross-dataset; skipped videos; cấu hình phần cứng; sơ đồ split; danh sách tài liệu tham khảo chính.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 5h
- **DoD:** Mỗi câu trong bộ 32 câu hỏi đều có slide backup tương ứng hoặc câu trả lời miệng đã luyện.
- **Đầu ra:** 10 slide backup — **vũ khí quan trọng nhất khi bị chất vấn.**

### SLD-10 · Rà soát mật độ chữ và bấm giờ
- **Việc cần làm:** Kiểm tra ≤ 6 dòng chữ/slide, font ≥ 24pt, mỗi slide có ≥ 1 yếu tố hình ảnh, không copy đoạn văn từ báo cáo. Bấm giờ thử: mục tiêu 18 phút.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h
- **DoD:** Trình bày thử đạt 17–19 phút; không slide nào quá 6 dòng.
- **Đầu ra:** Slide final.

**Tổng nhóm SLIDE: 10 task · ≈ 31 giờ**

---

## NHÓM 5 — DEMO

### DEMO-01 · Ứng dụng Streamlit
- **Mục tiêu:** Hiện không có UI nào; CLI thì không chạy được.
- **Việc cần làm:** `app/streamlit_app.py` (~120 dòng): upload video → thanh tiến trình → nhãn + confidence → biểu đồ xác suất theo thời gian → 4 frame kèm Grad-CAM → nút chọn mô hình (SVM / RF / two-stream). Hiển thị cả thời gian xử lý thực tế.
- **File cần sửa:** `app/streamlit_app.py` (mới), `requirements.txt`
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 14h
- **DoD:** Chạy `streamlit run app/streamlit_app.py` → upload video bất kỳ → có kết quả trong < 10 giây.
- **Đầu ra:** Demo app chạy được.

### DEMO-02 · Video demo 90 giây
- **Mục tiêu:** **Tuyệt đối không demo live khi bảo vệ.**
- **Việc cần làm:** Quay màn hình: 1 ca Violence đúng, 1 ca Non-Violence đúng, **1 ca fail kèm giải thích tại sao**. Thêm phụ đề tiếng Việt. Xuất MP4 1080p. Nhúng vào slide 17 dạng file cục bộ (không dùng link online).
- **File cần sửa:** `docs/demo/demo_90s.mp4` (mới)
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 6h
- **DoD:** Video ≤ 100 giây, chạy được offline trên laptop trình bày.
- **Đầu ra:** Video demo. **Việc dám chiếu ca fail sẽ gây ấn tượng tốt với hội đồng.**

### DEMO-03 · Bảng yêu cầu triển khai
- **Việc cần làm:** Từ số liệu profiling, lập bảng: FPS/luồng, RAM/luồng, số camera tối đa mỗi server, cấu hình tối thiểu, ước tính chi phí hạ tầng.
- **File cần sửa:** Báo cáo Word mục 4.4(6); slide 16
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h
- **DoD:** Bảng có số cụ thể, không phát biểu định tính.
- **Đầu ra:** Bảng triển khai, trả lời Q23, Q28.

### DEMO-04 · Chạy lại toàn bộ notebook để có output
- **Mục tiêu:** Cả 6 notebook hiện `execution_count: null` — bằng chứng rõ nhất cho thấy chưa từng chạy.
- **Việc cần làm:** Chạy tuần tự 01→06 với dữ liệu thật, giữ nguyên output, commit. Bổ sung markdown diễn giải kết quả sau mỗi cell.
- **File cần sửa:** `notebooks/01..06.ipynb`
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 6h
- **DoD:** 100% cell có `execution_count` và output; mở notebook trên GitHub thấy được kết quả.
- **Đầu ra:** 6 notebook có output — **bằng chứng trực quan nhất rằng pipeline đã chạy thật.**

### DEMO-05 · Dockerfile và REST API *(tùy chọn)*
- **Việc cần làm:** `Dockerfile` (python:3.12-slim) + FastAPI endpoint `POST /predict` nhận file video.
- **Ưu tiên:** 🟢 **P3** · **Thời gian:** 8h
- **DoD:** `docker build` và `docker run` thành công; `curl` gọi được API.
- **Đầu ra:** Container — chỉ làm nếu đã xong toàn bộ P1 và P2.

**Tổng nhóm DEMO: 5 task · ≈ 37 giờ**

---

## NHÓM 6 — PAPER

### PAP-01 · Đọc survey nền tảng *(làm đầu tiên)*
- **Việc cần làm:** Đọc kỹ [An Overview of Violence Detection Techniques (arXiv:2209.11680)](https://arxiv.org/pdf/2209.11680). Ghi chú theo khung: các dòng phương pháp, các dataset chuẩn, các benchmark. **Survey này cung cấp sẵn khung Related Work.**
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 6h
- **DoD:** Bản ghi chú 3 trang + sơ đồ phân loại phương pháp.
- **Đầu ra:** Khung cho RPT-05.

### PAP-02 · Đọc và trích dẫn paper gốc của dataset *(bắt buộc tuyệt đối)*
- **Việc cần làm:** Đọc [RWF-2000 (arXiv:1911.05913)](https://arxiv.org/abs/1911.05913), Cheng et al., ICPR 2020. Nắm: cách xây dataset, giao thức split, kiến trúc Flow Gated Network, kết quả 87,25%, các baseline họ so sánh. **Không trích dẫn paper của chính dataset đang dùng là lỗi không thể bào chữa.**
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Trích dẫn xuất hiện ở ≥ 4 vị trí trong báo cáo (mục tiêu, dataset, so sánh, kết luận).
- **Đầu ra:** Citation + bảng so sánh có mốc 87,25%.

### PAP-03 · Đọc nhóm paper dataset
- **Việc cần làm:** Hockey Fight (Nievas 2011), Violent Flows (Hassner 2012), RLVS (Soliman 2019), UCF-Crime (Sultani, CVPR 2018), XD-Violence (Wu, ECCV 2020). Đọc ở mức abstract + phần dataset.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 5h
- **DoD:** 5 citation + bảng so sánh dataset trong Chương 4 mục 4.2.
- **Đầu ra:** Bảng dataset.

### PAP-04 · Đọc nhóm kiến trúc video
- **Việc cần làm:** Two-Stream (Simonyan 2014), C3D (Tran 2015), I3D (Carreira 2017), R(2+1)D (Tran 2018), SlowFast (Feichtenhofer 2019), X3D (2020), TimeSformer (2021), Video Swin (2022), VideoMAE (2022). Đọc abstract + hình kiến trúc; đọc kỹ X3D và R(2+1)D vì sẽ triển khai.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h
- **DoD:** 9 citation; nội dung cho mục 2.3 và Related Work.
- **Đầu ra:** Nền lý thuyết cho RPT-07.

### PAP-05 · Đọc nhóm SOTA violence detection 3–5 năm gần đây
- **Việc cần làm:** SepConvLSTM (Islam, IJCNN 2021, ~89,8%), [CUE-Net (CVPRW 2024)](https://arxiv.org/pdf/2404.18952), [Two-stream Multi-dimensional (arXiv:2211.04255)](https://arxiv.org/pdf/2211.04255), [Streamlining Video Analysis (arXiv:2412.02127)](https://arxiv.org/html/2412.02127v1), [subgroup analysis 2025 (87,2%)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11821796/), VadCLIP/LAVAD (2024).
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 8h
- **DoD:** 6 citation; **≥ 60% tài liệu tham khảo nằm trong 5 năm gần đây** — chỉ tiêu này do nhóm paper quyết định.
- **Đầu ra:** Phần "SOTA hiện nay" trong Related Work + slide 4.

### PAP-06 · Dựng thư viện Zotero và xuất bibliography
- **Việc cần làm:** Tạo thư mục nhóm trên Zotero, chia sẻ cho cả 6 người. Nhập ≥ 22 tài liệu với metadata đầy đủ. Cài plugin Word. Xuất chuẩn IEEE.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Thư viện chia sẻ hoạt động; chèn citation trong Word bằng 2 cú nhấp.
- **Đầu ra:** Thư viện Zotero dùng chung.

### PAP-07 · Lập bảng so sánh công trình
- **Việc cần làm:** Bảng 10 dòng: Công trình / Năm / Phương pháp / Dataset / Accuracy / Ưu / Nhược. Dùng chung cho Related Work (RPT-05) và slide 4 (SLD-03).
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Bảng đầy đủ, mọi số đều có nguồn.
- **Đầu ra:** 1 bảng dùng ở 2 nơi.

**Tổng nhóm PAPER: 7 task · ≈ 39 giờ**

---

## NHÓM 7 — HỘI ĐỒNG

### DEF-01 · Chuẩn bị nhóm câu hỏi A — Đóng góp & Phạm vi (Q1–Q4)
- **Mục tiêu:** Trả lời được "đóng góp khoa học là gì" mà không lúng túng.
- **Việc cần làm:** Soạn câu trả lời cho Q1 (đóng góp), Q2 (vì sao SVM/RF trong môn Nâng cao), Q3 (bỏ chương 2 thì còn gì), Q4 (tính mới). **Nguyên tắc: nếu chưa làm được cải tiến thì trả lời trung thực, không bịa.** Luyện nói mỗi câu ≤ 60 giây.
- **Người phụ trách:** TV-F (Research Lead) trả lời chính, cả nhóm nắm được
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 3h
- **DoD:** 4 câu trả lời viết ra giấy, luyện nói trôi chảy, có slide backup tương ứng.
- **Đầu ra:** Kịch bản trả lời nhóm A.

### DEF-02 · Nhóm B — Dataset (Q5–Q10)
- **Việc cần làm:** Q5 (vì sao RWF-2000), Q6 (split & leakage — **phải trả lời chính xác**), Q7 (mất cân bằng và hạn chế tính đại diện), Q8 (bias), Q9 (vì sao 16 frame — **phải có số từ EXP-06**), Q10 (uniform sampling bỏ sót?).
- **Người phụ trách:** TV-C (Data Engineer)
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Mọi câu đều dẫn được số liệu hoặc file cụ thể.
- **Đầu ra:** Kịch bản nhóm B.

### DEF-03 · Nhóm C — Phương pháp (Q11–Q18)
- **Mục tiêu:** **Q11 (mean-pooling làm mất thông tin thời gian) là câu hỏi chí mạng — chắc chắn sẽ bị hỏi.**
- **Việc cần làm:** Soạn kỹ Q11 theo hướng "chúng em cố tình để baseline như vậy để đo lường cái giá của việc bỏ thông tin thời gian; kết quả là Bảng 4.3". Q12 (vì sao không 3D-CNN ngay), Q13 (vì sao MobileNetV2), Q14 (domain gap ImageNet), Q15 (optical flow — thuật toán & chi phí), Q16 (siêu tham số), Q17 (**vì sao không mAP/IoU** — vì dataset chỉ có nhãn cấp clip, không có annotation không gian/thời gian), Q18 (nguyền rủa số chiều).
- **Người phụ trách:** TV-B (Pipeline Lead)
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 6h
- **DoD:** Q11 luyện tới mức phản xạ; Q17 trả lời được chính xác về mặt kỹ thuật.
- **Đầu ra:** Kịch bản nhóm C — **quan trọng nhất trong 6 nhóm.**

### DEF-04 · Nhóm D — Thực nghiệm & Kết quả (Q19–Q24)
- **Việc cần làm:** Q19 (accuracy & so với 87,25% — **nói thật con số, kể cả khi thấp hơn**), Q20 (Recall lớp Violence & đánh đổi FN/FP), Q21 (độ ổn định, số seed), Q22 (overfitting), Q23 (thời gian xử lý, real-time?), Q24 (model size, chạy được trên edge?).
- **Người phụ trách:** TV-D (Experiments Lead)
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Thuộc lòng 6 con số quan trọng nhất (Acc, Recall Violence, ROC-AUC, latency, FPS, model size).
- **Đầu ra:** Kịch bản nhóm D.

### DEF-05 · Nhóm E — Phân tích & Hạn chế (Q25–Q29)
- **Việc cần làm:** Q25 (fail case cụ thể), Q26 (Grad-CAM cho thấy gì), Q27 (**hạn chế lớn nhất — trả lời thật, đừng nói "không có hạn chế đáng kể"**), Q28 (rào cản triển khai, gồm cả pháp lý), Q29 (nếu có thêm 6 tháng).
- **Người phụ trách:** TV-A + TV-F
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 4h
- **DoD:** Nêu được ≥ 3 hạn chế cụ thể mà không phòng thủ.
- **Đầu ra:** Kịch bản nhóm E.

### DEF-06 · Nhóm F — Kỹ thuật & Tái lập (Q30–Q32)
- **Mục tiêu:** **Q30 "cho tôi xem code chạy ngay bây giờ" là câu hỏi nguy hiểm nhất.**
- **Việc cần làm:** Chuẩn bị sẵn laptop đã cài môi trường, dữ liệu mẫu nhỏ, để chạy được `pytest` và `main.py predict` trong < 60 giây. Q31 (tái lập — dẫn seed, version pinned, split file công bố, checksum). Q32 (phân công 6 người — **mọi thành viên phải nắm toàn bộ pipeline, không chỉ phần của mình**).
- **Người phụ trách:** TV-A + TV-E
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Demo chạy code trực tiếp trong 60 giây, đã thử nghiệm ≥ 3 lần trên đúng laptop sẽ dùng.
- **Đầu ra:** Kịch bản + môi trường sẵn sàng.

### DEF-07 · Diễn tập lần 1 — bấm giờ
- **Việc cần làm:** Trình bày đủ 18 slide, bấm giờ, cả nhóm ngồi nghe và ghi lỗi (nói lan man, slide quá chữ, chuyển ý gượng, số liệu nói sai).
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Đạt 17–19 phút; danh sách ≥ 10 điểm cần sửa.
- **Đầu ra:** Biên bản diễn tập 1.

### DEF-08 · Diễn tập lần 2 — chất vấn chéo
- **Việc cần làm:** Sau khi sửa theo biên bản 1, trình bày lại. Sau đó **mỗi thành viên phải trả lời 6 câu ngẫu nhiên** trong bộ 32 câu, do các thành viên khác hỏi. Ai không trả lời được, ghi lại và luyện thêm.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 4h
- **DoD:** Mỗi thành viên trả lời được ≥ 5/6 câu; không câu nào trong bộ 32 bị bỏ trống.
- **Đầu ra:** Biên bản diễn tập 2 + danh sách câu còn yếu.

### DEF-09 · Chuẩn bị phương án dự phòng
- **Việc cần làm:** Laptop dự phòng đã cài đủ; slide xuất PDF (phòng lỗi font); video demo copy vào USB; báo cáo in sẵn 3 bản cho hội đồng; adapter HDMI/USB-C; slide backup in ra giấy để tra nhanh.
- **Ưu tiên:** 🟠 **P2** · **Thời gian:** 3h
- **DoD:** Checklist vật tư ký xác nhận trước ngày bảo vệ 24h.
- **Đầu ra:** Bộ vật tư sẵn sàng.

### DEF-10 · Luyện chuyên sâu 2 câu chí mạng
- **Việc cần làm:** Luyện riêng **Q11** (mean-pooling) và **Q30** (chạy code tại chỗ) tới mức phản xạ. Mỗi người trong nhóm phải trả lời được Q11.
- **Ưu tiên:** 🔴 **P1** · **Thời gian:** 2h
- **DoD:** 6/6 thành viên trả lời được Q11 trong ≤ 60 giây; demo code chạy thành công 3/3 lần thử.
- **Đầu ra:** Sự tự tin — thứ quyết định điểm số ở phần vấn đáp.

**Tổng nhóm HỘI ĐỒNG: 10 task · ≈ 38 giờ**

---

## 3. ROADMAP

### 🔴 TUẦN 1 · 31/07 – 06/08 · "CỨU SỐNG PROJECT"

**Mục tiêu chốt tuần: `pytest` xanh 6/6 + có bộ số baseline đầu tiên.**

#### Priority 1 (bắt buộc hoàn thành trong tuần)
| Task | Người | Giờ | Hạn |
|---|---|---|---|
| CODE-27 · Xóa `setup.md` | TV-E | 0,5 | **31/07** |
| CODE-28 · Sửa README (môn học) | TV-E | 3 | 01/08 |
| CODE-01 · `src/data/dataset.py` | TV-A | 4 | **02/08** |
| CODE-02 · `src/data/video_loader.py` | TV-A | 2 | **02/08** |
| CODE-03 · `src/models/svm_model.py` + `random_forest_model.py` | TV-A | 3 | **02/08** |
| CODE-04 · Sửa train/inference mismatch | TV-B | 3 | 03/08 |
| CODE-05 · `pytest` xanh 6/6 + sửa HOW_TO_RUN | TV-B | 4 | **03/08** |
| EXP-01 · Tải RWF-2000 + xác minh split | TV-C | 8 | 03/08 |
| CODE-13 · Split train/val/test | TV-C | 5 | 04/08 |
| EXP-02 · Sinh 3 split + kiểm tra | TV-C | 2 | 04/08 |
| EXP-03 · Extract features toàn dataset | TV-C | 3 (+5h máy) | 05/08 |
| EXP-04 · **Train + evaluate → BỘ SỐ ĐẦU TIÊN** | TV-D | 4 | **06/08** |
| CODE-14 · ROC/PR/AP/threshold | TV-D | 6 | 06/08 |
| CODE-15 · Module profiling | TV-D | 6 | 06/08 |
| PAP-01 · Đọc survey nền tảng | TV-F | 6 | 03/08 |
| PAP-02 · Đọc paper RWF-2000 | TV-F | 4 | 04/08 |
| PAP-06 · Dựng Zotero | TV-F | 4 | 05/08 |
| PAP-07 · Bảng so sánh công trình | TV-F | 4 | 06/08 |
| **Tổng P1** | | **71,5h** | |

#### Priority 2
| Task | Người | Giờ |
|---|---|---|
| CODE-25 · Pin `requirements.txt` | TV-E | 3 |
| CODE-24 · Seed toàn cục | TV-A | 3 |
| RPT-06 · Viết lại mục tiêu 1.2, 1.3 | TV-F | 4 |
| CODE-10 · Dọn dead code + metric train | TV-B | 3 |
| **Tổng P2** | | **13h** |

#### Priority 3
| CODE-26 · Xóa script rác (TV-E, 1h) · CODE-08 · Sửa dedup index (TV-B, 1h) | **2h** |

**Cột mốc T1:** ✅ `pytest` 6/6 xanh · ✅ Dataset xác minh + 3 split · ✅ `model_comparison.csv` có số thật · ✅ Zotero 22 tài liệu

---

### 🟠 TUẦN 2 · 07/08 – 13/08 · "TẠO ĐÓNG GÓP NGHIÊN CỨU"

**Mục tiêu chốt tuần: Bảng 4.1 có ≥ 6 dòng, 3 bảng ablation xong, Chương 3 bản nháp.**

#### Priority 1
| Task | Người | Giờ |
|---|---|---|
| RPT-05 · Viết Related Work + bảng 10 công trình | TV-F | 12 |
| RPT-01 · Viết Chương 3 (Phương pháp) | TV-F | 16 |
| RPT-11 · Vẽ lại 2 sơ đồ phương pháp | TV-A | 6 |
| EXP-17 · Đo chi phí toàn bộ mô hình | TV-D | 4 |
| EXP-18 · Sinh ROC/PR/AP + phân tích ngưỡng | TV-D | 3 |
| RPT-21 · Viết mục 4.2 (dataset & giao thức) | TV-C | 5 |
| **Tổng P1** | | **46h** |

#### Priority 2
| Task | Người | Giờ |
|---|---|---|
| CODE-17 · Motion stream frame-difference | TV-B | 6 |
| CODE-18 · Motion stream optical flow | TV-B | 10 |
| CODE-19 · Late fusion + aggregation strategies | TV-B | 8 |
| EXP-11 · Chạy two-stream frame-diff | TV-B | 6 |
| EXP-12 · Chạy two-stream optical flow | TV-D | 8 |
| CODE-16 · Module augmentation | TV-C | 10 |
| CODE-06 · Tối ưu seek trong `sample_frames` | TV-C | 4 |
| CODE-07 · Thống kê video lỗi | TV-C | 3 |
| CODE-09 · Resize giữ tỉ lệ | TV-C | 3 |
| CODE-11 · Grid search | TV-D | 6 |
| EXP-10 · Chạy grid search | TV-D | 8 |
| EXP-06 · Ablation số frame | TV-A | 8 |
| EXP-07 · Ablation aggregation | TV-A | 8 |
| CODE-31 · Baseline đơn giản | TV-E | 6 |
| EXP-05 · Chạy 4 baseline | TV-E | 6 |
| CODE-12 · Cách ly FakeModel | TV-E | 2 |
| PAP-03 · Đọc nhóm paper dataset | TV-F | 5 |
| **Tổng P2** | | **107h** |

#### Priority 3
| EXP-22 · Metric train (TV-D, 2h) · RPT-08 · Viết 2.2.3 Decision Tree (TV-F, 3h) | **5h** |

**Cột mốc T2:** ✅ Bảng 4.1 ≥ 6 dòng · ✅ Bảng 4.2, 4.3, 4.4 xong · ✅ Chương 3 nháp · ✅ Related Work xong

---

### 🟡 TUẦN 3 · 14/08 – 20/08 · "NÂNG TẦM + VIẾT"

**Mục tiêu chốt tuần: Báo cáo đủ 5 chương, demo chạy được, toàn bộ hình/bảng xong.**

#### Priority 1
| Task | Người | Giờ |
|---|---|---|
| RPT-02 · Viết Chương 4 (Thực nghiệm) | TV-F + TV-D | 18 |
| RPT-22 · Viết mục 4.4 (phân tích 6 lớp) | TV-F | 10 |
| RPT-03 · Viết Chương 5 (Kết luận) | TV-F | 6 |
| EXP-20 · Phân tích lỗi + 6 fail case | TV-B + TV-C | 10 |
| RPT-13 · Chèn toàn bộ hình kết quả | TV-D | 6 |
| RPT-12 · Chuẩn hóa toàn bộ hình | TV-E | 5 |
| RPT-04 · Xây dựng Tài liệu tham khảo | TV-F | 10 |
| DEMO-04 · Chạy lại 6 notebook có output | TV-A | 6 |
| **Tổng P1** | | **71h** |

#### Priority 2
| Task | Người | Giờ |
|---|---|---|
| DEMO-01 · Streamlit app | TV-D + TV-E | 14 |
| CODE-29 · Multi-seed + McNemar | TV-D | 6 |
| EXP-15 · Chạy 5 seed + kiểm định | TV-D | 6 |
| EXP-09 · Ablation augmentation | TV-C | 6 |
| EXP-08 · Ablation backbone | TV-C | 8 |
| RPT-07 · Viết mục 2.3 (Deep Learning) | TV-F | 10 |
| RPT-14 · Mục Đạo đức & Quyền riêng tư | TV-A | 4 |
| RPT-09 · Rút gọn mục 2.1 | TV-F | 3 |
| RPT-10 · Rút gọn + công thức 2.2.1, 2.2.2 | TV-F | 5 |
| PAP-04 · Đọc nhóm kiến trúc video | TV-A | 8 |
| PAP-05 · Đọc nhóm SOTA gần đây | TV-F | 8 |
| CODE-30 · Dọn repo + tag release | TV-A | 6 |
| DEMO-03 · Bảng yêu cầu triển khai | TV-E | 3 |
| SLD-01 · Dựng khung 18 slide | TV-E | 5 |
| **Tổng P2** | | **92h** |

#### Priority 3
| Task | Người | Giờ |
|---|---|---|
| CODE-21 + EXP-14 · Fine-tune X3D-S trên Colab | TV-A | 22 |
| CODE-22 + EXP-19 · Grad-CAM | TV-B | 12 |
| CODE-20 + EXP-13 · Temporal head BiLSTM | TV-B | 16 |
| CODE-23 + EXP-16 · Cross-dataset RWF→RLVS | TV-C | 20 |
| EXP-21 · Slice analysis | TV-C | 5 |
| **Tổng P3** | | **75h** |

**Cột mốc T3:** ✅ Báo cáo đủ 5 chương + TLTK · ✅ Demo app chạy · ✅ 6 notebook có output · ✅ Toàn bộ hình/bảng

⚠️ **Tuần 3 là tuần nặng nhất (238h).** Nếu thiếu người, **cắt toàn bộ P3** (giữ lại Grad-CAM nếu có thể vì nó rẻ và ăn điểm cao) và chấp nhận trần điểm ~8,0.

---

### 🟢 TUẦN 4 · 21/08 – 27/08 · "ĐÓNG GÓI + DIỄN TẬP"

**Mục tiêu chốt tuần: Mọi deliverable final, 2 buổi diễn tập xong.**

#### Priority 1
| Task | Người | Giờ |
|---|---|---|
| RPT-20 · Rà soát chéo mọi con số | TV-B + TV-D | 6 |
| RPT-17 · Sửa chính tả, đánh số, bìa | Cả nhóm | 4 |
| SLD-02..SLD-08 · Hoàn thiện 7 slide trọng điểm | TV-E + TV-C | 18 |
| SLD-09 · 10 slide backup | TV-D | 5 |
| SLD-10 · Rà soát mật độ chữ + bấm giờ | TV-E | 3 |
| DEMO-02 · Quay video demo 90 giây | TV-D | 6 |
| DEF-01..DEF-06 · Soạn 32 câu trả lời | Cả nhóm | 25 |
| DEF-07 · **Diễn tập lần 1** | Cả nhóm | 4 |
| DEF-08 · **Diễn tập lần 2 (chất vấn chéo)** | Cả nhóm | 4 |
| DEF-10 · Luyện Q11 + Q30 | Cả nhóm | 2 |
| **Tổng P1** | | **77h** |

#### Priority 2
| Task | Người | Giờ |
|---|---|---|
| RPT-15 · Bảng phân công 6 thành viên | TV-E | 2 |
| RPT-19 · Cập nhật HOW_TO_RUN.md | TV-A | 3 |
| DEF-09 · Chuẩn bị phương án dự phòng | TV-E | 3 |
| **Tổng P2** | | **8h** |

#### Priority 3
| RPT-16 · Danh mục hình/bảng/viết tắt (TV-E, 2h) · RPT-18 · Đổi tên file (TV-E, 0,5h) · DEMO-05 · Docker + API (TV-A, 8h) | **10,5h** |

**Cột mốc T4:** ✅ Báo cáo final · ✅ Slide 18 + 10 backup · ✅ Video demo · ✅ 2 buổi diễn tập · ✅ Repo tag `v1.0-defense`

---

## 4. BACKLOG

**Chú giải:** Priority: P1/P2/P3 · Difficulty & Impact: 1–5 · Status: `TODO` (mặc định) · Dependency: task phải xong trước.

### 4.1 CODE

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| CODE-27 | Xóa `setup.md` khỏi repo | P1 | 1 | 5 | 0,5 | TODO | — |
| CODE-01 | Khôi phục `src/data/dataset.py` | P1 | 2 | 5 | 4 | TODO | — |
| CODE-02 | Khôi phục `src/data/video_loader.py` | P1 | 1 | 4 | 2 | TODO | — |
| CODE-03 | Khôi phục `src/models/*` (SVM, RF) | P1 | 2 | 5 | 3 | TODO | — |
| CODE-04 | Sửa train/inference mismatch | P1 | 3 | 5 | 3 | TODO | CODE-03 |
| CODE-05 | `pytest` xanh 6/6 + sửa tuyên bố sai | P1 | 2 | 5 | 4 | TODO | CODE-01,02,03,04 |
| CODE-13 | Split train/val/test + `make_splits.py` | P1 | 3 | 5 | 5 | TODO | CODE-01 |
| CODE-14 | ROC / PR / AP / threshold analysis | P1 | 2 | 5 | 6 | TODO | CODE-03 |
| CODE-15 | Module profiling (latency/FPS/size/RAM) | P1 | 3 | 5 | 6 | TODO | CODE-03 |
| CODE-28 | Sửa README (môn học, tuyên bố sai) | P1 | 1 | 4 | 3 | TODO | — |
| CODE-06 | Tối ưu `sample_frames` bằng seek | P2 | 3 | 3 | 4 | TODO | CODE-05 |
| CODE-07 | Thống kê và log video lỗi | P2 | 2 | 3 | 3 | TODO | CODE-05 |
| CODE-09 | Resize giữ tỉ lệ + center crop | P2 | 2 | 3 | 3 | TODO | CODE-05 |
| CODE-10 | Dọn dead code + metric trên tập train | P2 | 2 | 3 | 3 | TODO | CODE-05 |
| CODE-11 | Grid search + cross-validation | P2 | 3 | 4 | 6 | TODO | CODE-13 |
| CODE-12 | Cách ly `FakeModel` khỏi production | P2 | 1 | 3 | 2 | TODO | CODE-05 |
| CODE-16 | Module augmentation (spatial+temporal) | P2 | 4 | 4 | 10 | TODO | CODE-09 |
| CODE-17 | Motion stream — frame difference | P2 | 3 | 5 | 6 | TODO | CODE-05 |
| CODE-18 | Motion stream — Farnebäck optical flow | P2 | 4 | 5 | 10 | TODO | CODE-17 |
| CODE-19 | Late fusion + 5 chiến lược aggregation | P2 | 3 | 5 | 8 | TODO | CODE-17 |
| CODE-24 | Seed toàn cục + manifest checksum | P2 | 2 | 4 | 3 | TODO | CODE-05 |
| CODE-25 | Pin version `requirements.txt` | P2 | 1 | 4 | 3 | TODO | CODE-05 |
| CODE-29 | Multi-seed runner + McNemar test | P2 | 3 | 4 | 6 | TODO | CODE-24 |
| CODE-30 | Dọn repo, notebook có output, tag release | P2 | 2 | 4 | 6 | TODO | DEMO-04 |
| CODE-31 | 4 baseline đơn giản | P2 | 2 | 4 | 6 | TODO | CODE-13 |
| CODE-08 | Sửa dedup index khi video ngắn | P3 | 1 | 2 | 1 | TODO | CODE-05 |
| CODE-20 | Temporal head BiLSTM / TCN | P3 | 4 | 5 | 10 | TODO | CODE-19 |
| CODE-21 | Fine-tune X3D-S / R(2+1)D-18 | P3 | 5 | 5 | 14 | TODO | CODE-13 |
| CODE-22 | Module Grad-CAM | P3 | 3 | 5 | 8 | TODO | CODE-05 |
| CODE-23 | Script đánh giá cross-dataset | P3 | 3 | 4 | 10 | TODO | CODE-19 |
| CODE-26 | Xóa 4 script rác | P3 | 1 | 2 | 1 | TODO | CODE-28 |

### 4.2 BÁO CÁO

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| RPT-06 | Viết lại mục tiêu 1.2, 1.3 (SMART) | P1 | 2 | 5 | 4 | TODO | — |
| RPT-05 | Related Work + bảng 10 công trình | P1 | 4 | 5 | 12 | TODO | PAP-01,07 |
| RPT-01 | Viết Chương 3 (Phương pháp) | P1 | 4 | 5 | 16 | TODO | CODE-19, RPT-11 |
| RPT-11 | Vẽ lại 2 sơ đồ phương pháp | P1 | 3 | 5 | 6 | TODO | CODE-19 |
| RPT-21 | Viết mục 4.2 (dataset & giao thức) | P1 | 3 | 5 | 5 | TODO | EXP-01,02 |
| RPT-02 | Viết Chương 4 (Thực nghiệm) | P1 | 5 | 5 | 18 | TODO | EXP-04..EXP-18 |
| RPT-22 | Viết mục 4.4 (phân tích 6 lớp) | P1 | 5 | 5 | 10 | TODO | EXP-19,20,21 |
| RPT-03 | Viết Chương 5 (Kết luận) | P1 | 2 | 4 | 6 | TODO | RPT-02 |
| RPT-04 | Tài liệu tham khảo ≥ 22 mục (IEEE) | P1 | 3 | 5 | 10 | TODO | PAP-06 |
| RPT-12 | Chuẩn hóa toàn bộ hình (số/caption/nguồn) | P1 | 2 | 5 | 5 | TODO | RPT-11,13 |
| RPT-13 | Chèn toàn bộ hình kết quả | P1 | 2 | 5 | 6 | TODO | EXP-18,19,20 |
| RPT-20 | Rà soát chéo mọi con số | P1 | 3 | 5 | 6 | TODO | RPT-02 |
| RPT-07 | Viết mục 2.3 (Deep Learning cho video) | P2 | 4 | 4 | 10 | TODO | PAP-04 |
| RPT-08 | Viết mục 2.2.3 (Decision Tree) | P2 | 2 | 3 | 3 | TODO | — |
| RPT-09 | Rút gọn mục 2.1 | P2 | 1 | 3 | 3 | TODO | — |
| RPT-10 | Rút gọn + công thức 2.2.1, 2.2.2 | P2 | 3 | 3 | 5 | TODO | PAP-06 |
| RPT-14 | Mục Đạo đức, Bias & Quyền riêng tư | P2 | 2 | 4 | 4 | TODO | — |
| RPT-15 | Bảng phân công 6 thành viên | P2 | 1 | 3 | 2 | TODO | — |
| RPT-17 | Sửa chính tả, đánh số mục, bìa | P2 | 1 | 4 | 4 | TODO | RPT-02,03 |
| RPT-19 | Cập nhật `HOW_TO_RUN.md` | P2 | 1 | 3 | 3 | TODO | CODE-13 |
| RPT-16 | Danh mục hình/bảng/viết tắt | P3 | 1 | 2 | 2 | TODO | RPT-12 |
| RPT-18 | Đổi tên file báo cáo | P3 | 1 | 3 | 0,5 | TODO | — |

### 4.3 THỰC NGHIỆM

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| EXP-01 | Tải RWF-2000 + xác minh split | P1 | 2 | 5 | 8 | TODO | — |
| EXP-02 | Sinh 3 split + kiểm tra thống kê | P1 | 2 | 5 | 2 | TODO | CODE-13, EXP-01 |
| EXP-03 | Extract features toàn dataset | P1 | 2 | 5 | 3 | TODO | EXP-02, CODE-05 |
| EXP-04 | **Train + evaluate → bộ số đầu tiên** | P1 | 2 | 5 | 4 | TODO | EXP-03 |
| EXP-17 | Đo chi phí toàn bộ mô hình | P1 | 2 | 5 | 4 | TODO | CODE-15 |
| EXP-18 | ROC / PR / AP + phân tích ngưỡng | P1 | 2 | 5 | 3 | TODO | CODE-14, EXP-04 |
| EXP-20 | Phân tích lỗi + 6 fail case | P1 | 4 | 5 | 10 | TODO | EXP-04 |
| EXP-05 | Chạy 4 baseline đơn giản | P2 | 2 | 4 | 6 | TODO | CODE-31 |
| EXP-06 | Ablation số frame (8/16/32/64) | P2 | 2 | 4 | 8 | TODO | EXP-04 |
| EXP-07 | Ablation chiến lược tổng hợp | P2 | 3 | 5 | 8 | TODO | CODE-19 |
| EXP-08 | Ablation backbone | P2 | 2 | 3 | 8 | TODO | EXP-04 |
| EXP-09 | Ablation augmentation | P2 | 2 | 3 | 6 | TODO | CODE-16 |
| EXP-10 | Chạy grid search siêu tham số | P2 | 2 | 4 | 8 | TODO | CODE-11 |
| EXP-11 | Chạy two-stream frame-difference | P2 | 3 | 5 | 6 | TODO | CODE-17,19 |
| EXP-12 | Chạy two-stream optical flow | P2 | 4 | 5 | 8 | TODO | CODE-18,19 |
| EXP-15 | 5 seed + McNemar test | P2 | 3 | 4 | 6 | TODO | CODE-29 |
| EXP-22 | Metric trên tập train (overfitting) | P2 | 1 | 3 | 2 | TODO | CODE-10 |
| EXP-13 | Chạy temporal head BiLSTM/TCN | P3 | 4 | 5 | 6 | TODO | CODE-20 |
| EXP-14 | Fine-tune X3D-S trên Colab | P3 | 5 | 5 | 8 | TODO | CODE-21 |
| EXP-16 | Cross-dataset RWF-2000 → RLVS | P3 | 4 | 5 | 10 | TODO | CODE-23 |
| EXP-19 | Sinh 8 hình Grad-CAM | P3 | 3 | 5 | 4 | TODO | CODE-22 |
| EXP-21 | Slice analysis | P3 | 3 | 3 | 5 | TODO | EXP-20 |

### 4.4 SLIDE

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| SLD-01 | Dựng khung 18 slide | P2 | 2 | 4 | 5 | TODO | — |
| SLD-02 | Slide 7 — Sơ đồ pipeline | P2 | 3 | 5 | 3 | TODO | RPT-11 |
| SLD-03 | Slide 4 — Related Work | P2 | 2 | 4 | 2 | TODO | PAP-07 |
| SLD-04 | Slide 13 — Kết quả chính | P2 | 2 | 5 | 3 | TODO | RPT-02 |
| SLD-05 | Slide 14 — Ablation | P2 | 2 | 4 | 2 | TODO | EXP-06,07 |
| SLD-06 | Slide 15 — Phân tích lỗi + Grad-CAM | P2 | 2 | 5 | 3 | TODO | EXP-19,20 |
| SLD-07 | Slide 16 — Accuracy vs FPS | P2 | 2 | 4 | 2 | TODO | EXP-17 |
| SLD-08 | Slide 10 — Nhánh chuyển động | P2 | 2 | 5 | 3 | TODO | EXP-12 |
| SLD-09 | 10 slide backup | P2 | 2 | 5 | 5 | TODO | RPT-02 |
| SLD-10 | Rà soát mật độ chữ + bấm giờ | P2 | 1 | 4 | 3 | TODO | SLD-01..09 |

### 4.5 DEMO

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| DEMO-04 | Chạy lại 6 notebook có output | P1 | 2 | 5 | 6 | TODO | EXP-04 |
| DEMO-01 | Streamlit app | P2 | 3 | 5 | 14 | TODO | CODE-04, EXP-04 |
| DEMO-02 | Video demo 90 giây | P2 | 2 | 5 | 6 | TODO | DEMO-01 |
| DEMO-03 | Bảng yêu cầu triển khai | P2 | 2 | 4 | 3 | TODO | EXP-17 |
| DEMO-05 | Dockerfile + FastAPI | P3 | 3 | 2 | 8 | TODO | DEMO-01 |

### 4.6 PAPER

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| PAP-01 | Đọc survey arXiv:2209.11680 | P1 | 2 | 5 | 6 | TODO | — |
| PAP-02 | Đọc paper RWF-2000 (bắt buộc) | P1 | 2 | 5 | 4 | TODO | — |
| PAP-06 | Dựng Zotero + xuất IEEE | P1 | 1 | 5 | 4 | TODO | — |
| PAP-07 | Bảng so sánh 10 công trình | P1 | 3 | 5 | 4 | TODO | PAP-01,02 |
| PAP-03 | Đọc nhóm paper dataset (5 paper) | P2 | 2 | 3 | 5 | TODO | — |
| PAP-04 | Đọc nhóm kiến trúc video (9 paper) | P2 | 3 | 4 | 8 | TODO | — |
| PAP-05 | Đọc nhóm SOTA 3–5 năm gần đây (6 paper) | P2 | 3 | 5 | 8 | TODO | — |

### 4.7 HỘI ĐỒNG

| ID | Task | Prio | Diff | Imp | Hrs | Status | Dependency |
|---|---|---|---|---|---|---|---|
| DEF-03 | Nhóm C — Phương pháp (Q11–Q18) | P1 | 3 | 5 | 6 | TODO | RPT-01, EXP-07 |
| DEF-04 | Nhóm D — Thực nghiệm (Q19–Q24) | P1 | 2 | 5 | 4 | TODO | RPT-02 |
| DEF-02 | Nhóm B — Dataset (Q5–Q10) | P1 | 2 | 5 | 4 | TODO | RPT-21, EXP-06 |
| DEF-01 | Nhóm A — Đóng góp (Q1–Q4) | P1 | 3 | 5 | 3 | TODO | RPT-05,06 |
| DEF-06 | Nhóm F — Kỹ thuật & Tái lập (Q30–Q32) | P1 | 2 | 5 | 4 | TODO | CODE-05,24,25 |
| DEF-10 | Luyện chuyên sâu Q11 + Q30 | P1 | 2 | 5 | 2 | TODO | DEF-03,06 |
| DEF-07 | Diễn tập lần 1 (bấm giờ) | P1 | 2 | 5 | 4 | TODO | SLD-10 |
| DEF-08 | Diễn tập lần 2 (chất vấn chéo) | P1 | 3 | 5 | 4 | TODO | DEF-07, DEF-01..06 |
| DEF-05 | Nhóm E — Phân tích & Hạn chế (Q25–Q29) | P2 | 2 | 4 | 4 | TODO | RPT-03,22 |
| DEF-09 | Phương án dự phòng (vật tư, PDF, USB) | P2 | 1 | 4 | 3 | TODO | SLD-10, DEMO-02 |

### 4.8 Tổng hợp backlog

| Nhóm | Số task | P1 | P2 | P3 | Tổng giờ |
|---|---|---|---|---|---|
| CODE | 31 | 10 | 15 | 6 | 152 |
| BÁO CÁO | 22 | 12 | 8 | 2 | 140 |
| THỰC NGHIỆM | 22 | 7 | 10 | 5 | 135 |
| SLIDE | 10 | 0 | 10 | 0 | 31 |
| DEMO | 5 | 1 | 3 | 1 | 37 |
| PAPER | 7 | 4 | 3 | 0 | 39 |
| HỘI ĐỒNG | 10 | 8 | 2 | 0 | 38 |
| **TỔNG** | **107** | **42** | **51** | **14** | **572** |

> **Lưu ý:** Con số 572h là tổng giờ **task-level**, có phần chồng lấn giữa CODE (cài đặt) và EXP (chạy + phân tích) khi cùng một người làm liền mạch. **Giờ công thực tế ước tính ≈ 395h** sau khi trừ chồng lấn. Dùng cột giờ để xếp ưu tiên, không dùng để cam kết tuyệt đối.

---

## 5. CHECKLIST HOÀN THIỆN

### □ CODE
- [ ] `src/data/dataset.py` và `video_loader.py` tồn tại và hoạt động
- [ ] `src/models/svm_model.py` và `random_forest_model.py` tồn tại, `probability=True`
- [ ] `python main.py explore` chạy không lỗi
- [ ] `python main.py extract-features --split all` chạy hết dataset
- [ ] `python main.py train` sinh 2 file `.joblib`
- [ ] `python main.py evaluate` sinh đủ metric, hình, báo cáo
- [ ] `python main.py predict --video X` trả kết quả ổn định
- [ ] `python main.py tune` / `profile` / `explain` hoạt động
- [ ] `python -m pytest -q` → **0 failed, 0 errors**
- [ ] Train và inference dùng **cùng một** biểu diễn đặc trưng
- [ ] Có tập validation độc lập; test set chỉ dùng 1 lần
- [ ] Seed toàn cục; chạy 2 lần cùng seed cho kết quả giống hệt
- [ ] `requirements.txt` đã pin version; ghi rõ Python 3.12
- [ ] `setup.md` đã bị xóa khỏi repo
- [ ] Không còn `np.random.rand` trong `src/`
- [ ] Nhánh chuyển động (frame-diff và/hoặc optical flow) hoạt động
- [ ] Module profiling đo được latency/FPS/size/RAM

### □ REPORT
- [ ] Chương 1 đã sửa mục tiêu theo 6 mục SMART
- [ ] Chương 2 có mục 2.2.3, 2.3, và mục Related Work
- [ ] Chương 3 hoàn chỉnh (≥ 12 trang, ≥ 4 hình tự vẽ, ≥ 5 công thức)
- [ ] Chương 4 hoàn chỉnh (≥ 15 trang, ≥ 6 bảng, ≥ 8 hình)
- [ ] Mục 4.4 đủ 6 lớp phân tích
- [ ] Chương 5 hoàn chỉnh, mục Hạn chế viết thành thật
- [ ] Tài liệu tham khảo ≥ 22 mục, chuẩn IEEE, ≥ 60% trong 5 năm
- [ ] Mọi phát biểu cần dẫn nguồn đều có citation
- [ ] 100% hình có số, caption, và nguồn
- [ ] 2 sơ đồ phương pháp cũ đã bị thay bằng sơ đồ tự vẽ đúng
- [ ] Không còn hình hỏng (`image9.png` 70 byte)
- [ ] Mục Đạo đức, Bias & Quyền riêng tư đã có
- [ ] Bảng phân công 6 thành viên đã có
- [ ] Danh mục hình / bảng / từ viết tắt đã có
- [ ] Lỗi chính tả đã sửa ("hát hiện", "Non-Violenc", MSHV vỡ dòng, đánh số mục)
- [ ] Tên file đã đổi thành `Nhom6_PhatHienBaoLucTrongVideo.docx`
- [ ] `number_audit.csv` xác nhận 100% số liệu truy vết được

### □ EXPERIMENT
- [ ] Dataset đã tải và **xác minh** khớp split gốc 1600/400
- [ ] 3 file split đã commit vào git
- [ ] Bảng 4.1 (kết quả chính) ≥ 6 dòng, có dòng tham chiếu 87,25%
- [ ] Bảng 4.2 — ablation số frame
- [ ] Bảng 4.3 — ablation chiến lược tổng hợp
- [ ] Bảng 4.4 — ablation backbone
- [ ] Bảng 4.5 — ablation augmentation
- [ ] Bảng 4.6 — cross-dataset *(P3)*
- [ ] Confusion matrix cho mọi mô hình
- [ ] ROC curve và PR curve (chồng nhiều mô hình)
- [ ] Average Precision + bảng phân tích ngưỡng
- [ ] Latency / FPS / model size / peak RAM / training time
- [ ] Kết quả dạng `mean ± std` qua 5 seed
- [ ] Kiểm định McNemar cho 2 mô hình tốt nhất
- [ ] Metric trên tập train (chẩn đoán overfitting)
- [ ] ≥ 8 hình Grad-CAM *(P3)*
- [ ] Bảng phân loại lỗi FN/FP theo nhóm nguyên nhân
- [ ] 6 fail case có frame minh họa và diễn giải
- [ ] `skipped_videos.csv` — số video bị loại đã báo cáo

### □ SLIDE
- [ ] 18 slide chính hoàn chỉnh
- [ ] 10 slide backup hoàn chỉnh
- [ ] Mọi slide ≤ 6 dòng chữ, font ≥ 24pt
- [ ] Mọi slide có ≥ 1 yếu tố hình ảnh
- [ ] Sơ đồ pipeline full-width có animation
- [ ] Slide kết quả tô đậm dòng tốt nhất
- [ ] Slide Accuracy–FPS có kết luận triển khai
- [ ] Không copy đoạn văn từ báo cáo
- [ ] Bấm giờ đạt 17–19 phút
- [ ] Đã xuất bản PDF dự phòng

### □ DEMO
- [ ] Streamlit app chạy được, xử lý video < 10 giây
- [ ] Video demo 90 giây đã quay, có ca fail
- [ ] Video chạy được **offline** trên laptop trình bày
- [ ] Bảng yêu cầu triển khai có số cụ thể
- [ ] 6 notebook đã chạy và có đầy đủ output
- [ ] *(P3)* Dockerfile build và run được

### □ GITHUB
- [ ] README mô tả đúng môn học và đúng hiện trạng repo
- [ ] `HOW_TO_RUN.md` không còn tuyên bố sai
- [ ] `setup.md` đã xóa
- [ ] 4 script rác đã xóa hoặc viết lại
- [ ] `.gitignore` cho phép commit `results/metrics/` và `results/figures/`
- [ ] `results/` có đầy đủ metric và hình
- [ ] Notebook commit kèm output
- [ ] `CONTRIBUTORS.md` liệt kê 6 thành viên
- [ ] `git shortlog -sn` cho thấy ≥ 4 tác giả
- [ ] Tag `v1.0-defense` đã tạo
- [ ] `docs/` chứa báo cáo PDF và slide PDF
- [ ] Clone mới về chạy được theo README

### □ VIDEO
- [ ] Độ dài ≤ 100 giây
- [ ] Có 1 ca Violence đúng
- [ ] Có 1 ca Non-Violence đúng
- [ ] **Có 1 ca fail kèm giải thích**
- [ ] Có phụ đề tiếng Việt
- [ ] MP4 1080p, chạy offline
- [ ] Đã nhúng vào slide 17 dạng file cục bộ
- [ ] Đã copy sang USB dự phòng

### □ REFERENCES
- [ ] ≥ 22 tài liệu
- [ ] ≥ 60% trong 5 năm gần đây
- [ ] Chuẩn IEEE nhất quán
- [ ] **Cheng et al. ICPR 2020 (RWF-2000) đã trích dẫn ≥ 4 lần**
- [ ] Survey arXiv:2209.11680 đã trích dẫn
- [ ] Vapnik (SVM) và Breiman 2001 (RF) đã trích dẫn
- [ ] Mọi con số benchmark đều có nguồn
- [ ] Mọi hình lấy từ nguồn khác đều ghi "Nguồn: [x]"
- [ ] Mọi mục trong danh sách đều được trích dẫn ≥ 1 lần trong thân bài
- [ ] Thư viện Zotero chia sẻ cho cả 6 người

### □ DEFENSE
- [ ] 32 câu trả lời đã soạn thành văn bản
- [ ] Mỗi câu có slide backup hoặc số liệu hỗ trợ
- [ ] **6/6 thành viên trả lời được Q11 (mean-pooling) trong ≤ 60 giây**
- [ ] **Demo chạy code trực tiếp thành công 3/3 lần thử (Q30)**
- [ ] Mỗi thành viên nắm được **toàn bộ** pipeline, không chỉ phần mình làm
- [ ] Thuộc 6 con số quan trọng nhất
- [ ] Diễn tập lần 1 xong, có biên bản
- [ ] Diễn tập lần 2 (chất vấn chéo) xong, không câu nào bỏ trống
- [ ] Laptop dự phòng đã cài đủ môi trường
- [ ] Slide PDF, video, báo cáo PDF đã copy USB
- [ ] Báo cáo in 3 bản cho hội đồng
- [ ] Adapter HDMI/USB-C đã chuẩn bị

---

## 6. DELIVERABLES

### 6.1 Sản phẩm bàn giao cuối cùng

| # | Deliverable | Định dạng | Hạn | Chủ trì |
|---|---|---|---|---|
| D1 | Báo cáo hoàn chỉnh 5 chương + TLTK | `.docx` + `.pdf` | 26/08 | TV-F |
| D2 | Slide trình bày 18 + 10 backup | `.pptx` + `.pdf` | 25/08 | TV-E |
| D3 | Video demo 90 giây | `.mp4` 1080p | 24/08 | TV-D |
| D4 | Repository GitHub tag `v1.0-defense` | Git | 25/08 | TV-A |
| D5 | Ứng dụng Streamlit | Source + hướng dẫn chạy | 20/08 | TV-D, TV-E |
| D6 | 6 notebook có output đầy đủ | `.ipynb` | 18/08 | TV-A |
| D7 | Bộ kết quả thực nghiệm | `results/metrics/*.csv`, `results/figures/*.png` | 20/08 | TV-D |
| D8 | 3 file split công bố | `data/splits/*.txt` | 04/08 | TV-C |
| D9 | Thư viện tài liệu tham khảo | Zotero group + `.bib` | 18/08 | TV-F |
| D10 | Bộ 32 câu hỏi & trả lời | `.docx` | 25/08 | Cả nhóm |
| D11 | Bảng audit số liệu | `docs/number_audit.csv` | 26/08 | TV-B, TV-D |
| D12 | Văn bản xác minh dataset | `docs/dataset_verification.md` | 03/08 | TV-C |
| D13 | Bằng chứng `pytest` xanh | `docs/evidence/pytest_pass.png` | 03/08 | TV-B |
| D14 | Bảng phân công + `CONTRIBUTORS.md` | Trong báo cáo + repo | 25/08 | TV-E |

### 6.2 Sản phẩm trung gian bắt buộc (kiểm tra tại cột mốc tuần)

| Tuần | Sản phẩm phải có |
|---|---|
| **T1** | `pytest` xanh · 3 file split · `model_comparison.csv` có số thật · Zotero 22 tài liệu |
| **T2** | Bảng 4.1 ≥ 6 dòng · Bảng 4.2/4.3/4.4 · Chương 3 nháp · Related Work |
| **T3** | Báo cáo đủ 5 chương + TLTK · Streamlit app · 6 notebook có output · toàn bộ hình |
| **T4** | Báo cáo final · Slide 18+10 · Video demo · 2 biên bản diễn tập · repo tag |

---

## 7. DEFENSE READINESS

### 7.1 Đánh giá theo 3 kịch bản hoàn thành

| Kịch bản | Task hoàn thành | Giờ | Mức hoàn thiện | Điểm dự kiến | Xác suất đạt A (≥8,5) |
|---|---|---|---|---|---|
| **Hiện tại (31/07)** | 0/107 | 0 | **20–25%** | 2,5 – 4,0 | ~0% |
| **Core (P1 only)** | 42/107 | ~195h | **70%** | **6,5 – 7,2** | ~5% |
| **Standard (P1+P2)** | 93/107 | ~310h | **88%** | **7,6 – 8,4** | **~30%** |
| **Full (P1+P2+P3)** | 107/107 | ~395h | **97%** | **8,7 – 9,3** | **~62%** |

### 7.2 Diễn giải

**Core path (P1)** — đủ để **không trượt**. Có code chạy, có số thật, có 5 chương, có tài liệu tham khảo. Nhưng thiếu ablation đầy đủ, thiếu two-stream, thiếu Grad-CAM → hội đồng sẽ hỏi "đóng góp là gì" và nhóm sẽ khó trả lời.

**Standard path (P1+P2)** — **mục tiêu thực tế nhất và là khuyến nghị chính**. Có nhánh chuyển động (đóng góp thật), 4 bảng ablation, grid search, multi-seed + kiểm định thống kê, demo Streamlit, slide đầy đủ. Đủ để trả lời trọn vẹn 32 câu hỏi.

**Full path (P1+P2+P3)** — thêm X3D fine-tuned, temporal head, Grad-CAM, cross-dataset. Đây là mức đưa đề tài lên chuẩn có thể gửi hội thảo trong nước.

### 7.3 Điều kiện cần để đạt A

Nhóm chỉ đạt được A khi **đồng thời** thỏa 6 điều kiện:

1. ✅ Code chạy được tại chỗ, `pytest` xanh — **điều kiện tiên quyết tuyệt đối**
2. ✅ Bảng kết quả có ≥ 8 dòng, có dòng tham chiếu 87,25%, có `mean ± std`
3. ✅ Có ít nhất **1 đóng góp định lượng được** (khuyến nghị: nhánh chuyển động → Bảng 4.3)
4. ✅ Có phân tích lỗi + Grad-CAM + ≥ 6 fail case (không chỉ đưa bảng số)
5. ✅ Tài liệu tham khảo ≥ 22, ≥ 60% trong 5 năm, citation rải khắp báo cáo
6. ✅ Cả 6 thành viên trả lời được Q11 và Q30

Thiếu **bất kỳ 1 trong 6** điều kiện trên → trần điểm tụt xuống ~8,0.

### 7.4 Rủi ro còn lại sau khi hoàn thành roadmap

| # | Rủi ro | Xác suất | Tác động | Biện pháp giảm thiểu |
|---|---|---|---|---|
| **RR1** | **Accuracy thấp hơn 87,25% đáng kể (dự kiến 70–82%)** | **Cao** | Trung bình | Đây là kết quả hợp lý cho phương pháp frozen-feature. **Không giấu, không làm đẹp số.** Trình bày như một phát hiện: định lượng khoảng cách giữa appearance-only và full spatio-temporal. Hội đồng đánh giá cao sự trung thực có phân tích hơn số đẹp không giải thích được. |
| **RR2** | Trượt cột mốc 02/08 (khôi phục module) | Trung bình | **Rất cao** | Giao cho 2 người (TV-A chính, TV-B backup). Nếu 01/08 chưa xong → họp khẩn, huy động thêm người. |
| **RR3** | Trích xuất đặc trưng chậm hơn dự kiến (2.000 video) | Trung bình | Cao | Chạy qua đêm; ưu tiên CODE-06 (seek) sớm; nếu cần, giảm tạm xuống 8 frame để có số trước, chạy lại 16 frame sau. |
| **RR4** | Colab hết quota GPU khi fine-tune X3D | Trung bình | Thấp (P3) | Dự phòng Kaggle Notebook (30h GPU/tuần); hoặc bỏ X3D, giữ two-stream làm mô hình tốt nhất. |
| **RR5** | Mirror Kaggle không khớp split gốc | Thấp–TB | Cao | Xác minh ngay ở EXP-01. Nếu không khớp → tự tạo split và **ghi rõ trong báo cáo là không so sánh trực tiếp được với 87,25%** (trung thực vẫn tốt hơn so sánh sai). |
| **RR6** | Không đủ 6 người thực sự tham gia | **Cao** | **Rất cao** | Chốt phân công bằng văn bản ngay tuần 1; daily standup 21:00; nếu tuần 2 thấy hụt người → **cắt toàn bộ P3, chuyển sang Standard path**. |
| **RR7** | Grad-CAM cho thấy mô hình học shortcut theo bối cảnh | Trung bình | Thấp | **Đây thực ra là cơ hội, không phải rủi ro.** Biến thành phát hiện chính của mục 4.4 và luận cứ cho Hướng phát triển. |
| **RR8** | Hội đồng hỏi về `setup.md` (nếu ai đó đã thấy lịch sử git) | Thấp | Cao | Sau khi xóa file, cân nhắc `git filter-repo` để xóa khỏi history. Nếu bị hỏi: trả lời thẳng thắn rằng đã dùng công cụ hỗ trợ ở giai đoạn dựng khung, sau đó nhóm tự viết lại và tự chạy toàn bộ thực nghiệm — **và chứng minh bằng notebook có output cùng git history đa tác giả**. |
| **RR9** | Two-stream không cải thiện như kỳ vọng | Thấp | Trung bình | Vẫn là kết quả có giá trị. Phân tích nguyên nhân (chất lượng flow, cách fusion) và đưa vào mục Hạn chế. Kết quả âm tính được trình bày tốt vẫn ghi điểm. |
| **RR10** | Thời gian tuần 3 quá tải (238h) | **Cao** | Trung bình | Đã có sẵn phương án cắt P3. Ưu tiên bất di bất dịch: **Chương 4 > Chương 3 > Grad-CAM > mọi thứ khác.** |

### 7.5 Ba chỉ báo sớm cần theo dõi

| Ngày | Chỉ báo | Nếu KHÔNG đạt |
|---|---|---|
| **02/08** | `pytest` xanh 6/6 | 🚨 Họp khẩn ngay. Toàn bộ kế hoạch phụ thuộc mốc này. |
| **06/08** | `model_comparison.csv` có số thật | 🚨 Chuyển sang chế độ khẩn cấp: mọi người dừng việc khác, tập trung vào pipeline. |
| **18/08** | Chương 3 + Chương 4 xong bản nháp | ⚠️ Cắt toàn bộ P3, dồn lực viết. Chấp nhận trần điểm ~7,5. |

---

## 8. HÀNH ĐỘNG NGAY HÔM NAY (31/07)

| # | Việc | Người | Thời gian |
|---|---|---|---|
| 1 | Họp nhóm 60 phút — phổ biến kế hoạch, ánh xạ 6 tên vào TV-A..TV-F | Cả nhóm | 1h |
| 2 | `git rm setup.md` + commit (CODE-27) | TV-E | 15 phút |
| 3 | Tạo venv Python 3.12, cài `requirements.txt` | Cả nhóm | 30 phút |
| 4 | Bắt đầu tải RWF-2000 (chạy nền, mất vài giờ) | TV-C | 15 phút thao tác |
| 5 | Bắt đầu viết `src/data/dataset.py` | TV-A | phần còn lại |
| 6 | Bắt đầu đọc survey arXiv:2209.11680 | TV-F | phần còn lại |
| 7 | Đặt lịch cứng: 2 buổi diễn tập ngày 25/08 và 26/08 | TV-E | 5 phút |
| 8 | Tạo bảng theo dõi backlog (Google Sheets/Notion) từ mục 4 | TV-B | 1h |

---

*Kế hoạch này chuyển đổi trực tiếp từ biên bản phản biện nội bộ ngày 30/07/2026. Mọi task đều truy ngược được về một nhận xét cụ thể trong biên bản đó. Cập nhật trạng thái backlog hàng ngày; rà soát lại kế hoạch vào cuối mỗi tuần tại cột mốc.*
