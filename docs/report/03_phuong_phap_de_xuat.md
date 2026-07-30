# CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT

## 3.1. Kiến trúc tổng thể hệ thống

Toàn bộ sơ đồ dưới đây phản ánh **đúng** mã nguồn thực tế trong repository (không phải minh họa
khái niệm), có thể đối chiếu trực tiếp: đường dẫn module ghi kèm mỗi khối.

```mermaid
flowchart TB
    subgraph INPUT["Đầu vào"]
        V["Video clip<br/>(RWF-2000: 5s @ 30fps)"]
    end

    subgraph PRE["Tiền xử lý — src/preprocessing/"]
        V --> FE["FrameExtractor.sample_frames()<br/>Uniform sampling N frame<br/>(frame_extractor.py)"]
        FE --> RS["Resize-shortest-side<br/>+ center-crop 224×224<br/>(giữ tỉ lệ khung hình)"]
        RS --> AUG{"Split = train?"}
        AUG -->|có| CA["ClipAugmentor<br/>flip/crop/jitter NHẤT QUÁN<br/>trên cả clip (augmentation.py)"]
        AUG -->|không| SKIP["Giữ nguyên"]
    end

    subgraph FEAT["Trích xuất đặc trưng — src/features/"]
        CA --> APP["Dòng Appearance<br/>CNNFeatureExtractor<br/>(MobileNetV2/ResNet50, đóng băng)"]
        SKIP --> APP
        CA --> MOT["Dòng Motion<br/>MotionFeatureExtractor<br/>(frame-diff / optical flow)"]
        SKIP --> MOT
        APP --> APPVEC["Appearance vector<br/>mean-pool: (T,1280) → (1280,)"]
        MOT --> MOTVEC["Motion vector<br/>mean-pool: (T-1,1280) → (1280,)"]
    end

    subgraph FUSE["Kết hợp — src/features/motion_extractor.py"]
        APPVEC --> CONCAT["concat_features()<br/>Late fusion → vector 2560-d"]
        MOTVEC --> CONCAT
    end

    subgraph CLS["Phân loại — src/models/, src/pipeline/train.py"]
        CONCAT --> SVM["SVM<br/>(StandardScaler + SVC,<br/>probability=True)"]
        CONCAT --> RF["Random Forest"]
        APPSEQ["Chuỗi appearance (T,1280)<br/>KHÔNG mean-pool<br/>(sequence_features.py)"] --> BILSTM["BiLSTM temporal head<br/>(temporal_head.py)"]
    end

    subgraph OUT["Đầu ra"]
        SVM --> RESULT["Violence / Non-Violence<br/>+ Confidence score"]
        RF --> RESULT
        BILSTM --> RESULT
    end
```

Ba nhánh phân loại (SVM, Random Forest, BiLSTM) không chạy song song trong một lần suy luận — mỗi
nhánh là **một cấu hình thực nghiệm riêng** được so sánh trong Chương 4 (Bảng 4.1). Pipeline suy
luận thực tế cho một video (mục 3.5.5) chỉ dùng một mô hình được chọn.

## 3.2. Thu thập và tổ chức dữ liệu

Dataset chính: **RWF-2000** [1], cấu trúc thư mục `train/{Fight,NonFight}`,
`val/{Fight,NonFight}` (1600/400 clip, cân bằng lớp 1:1). `DatasetScanner`
(`src/data/dataset.py`) quét đệ quy theo cấu trúc này, trả về danh sách `(video_path, label)` cho
từng split; thư mục không tồn tại được coi là split rỗng (không raise lỗi) để CLI vẫn chạy được
khi chưa tải dataset.

Để tránh rò rỉ thông tin test vào quá trình chọn mô hình/siêu tham số, `split_train_val()`
(cùng module) tách tiếp 20% của tập `train` (stratified theo nhãn, ở cấp **video** — không phải
cấp frame) làm tập validation nội bộ; 400 clip `val` gốc của RWF-2000 chỉ được dùng **một lần**, ở
bước báo cáo kết quả cuối cùng.

## 3.3. Tiền xử lý video

`FrameExtractor.sample_frames()` (`src/preprocessing/frame_extractor.py`):

1. Đọc `frame_count` bằng OpenCV; nếu bằng 0 (video hỏng), bỏ qua và ghi log — không làm crash
   toàn bộ pipeline.
2. Lấy mẫu đều `N` chỉ số frame: `indices = linspace(0, frame_count-1, N)`, loại trùng lặp cho
   video ngắn hơn `N` frame.
3. Với mỗi chỉ số, **seek trực tiếp** bằng `cap.set(CAP_PROP_POS_FRAMES, idx)` thay vì giải mã
   tuần tự toàn bộ video — giảm khoảng 9 lần khối lượng giải mã thừa khi lấy 16/150 frame.
4. Chuyển `BGR → RGB`, resize-shortest-side rồi center-crop về `image_size × image_size` (giữ tỉ
   lệ khung hình, tránh méo hình học gây bias giả giữa các video có độ phân giải khác nhau —
   `resize_and_center_crop()`).

`ClipAugmentor` (`src/preprocessing/augmentation.py`), chỉ áp dụng cho split `train`: chọn **một
lần duy nhất cho cả clip** — không phải độc lập từng frame — các phép biến đổi: horizontal flip
(p=0.5), random crop (scale 0.8–1.0), brightness/contrast jitter, grayscale ngẫu nhiên (p=0.1, mô
phỏng camera hồng ngoại ban đêm). Áp dụng độc lập theo frame sẽ phá vỡ tín hiệu chuyển động dùng
cho dòng motion (mục 3.4.2) — đây là lý do thiết kế "quyết định một lần, áp dụng cho cả clip".

## 3.4. Trích xuất đặc trưng

### 3.4.1. Dòng Appearance

`CNNFeatureExtractor` (`src/features/cnn_extractor.py`) nạp MobileNetV2 hoặc ResNet50
(`weights='imagenet', include_top=False, pooling='avg'`), trả về vector `D`-chiều (1280 với
MobileNetV2) cho mỗi frame qua Global Average Pooling. Vector đặc trưng cấp-video:

```
v_appearance = (1/T) · Σ_{t=1}^{T} CNN(frame_t)
```

Đây là baseline gốc của đề tài (và của mã nguồn cũ trước khi sửa) — **bất biến với thứ tự frame**,
là giới hạn lý thuyết cốt lõi được định lượng ở Chương 4.

### 3.4.2. Dòng Motion

`MotionFeatureExtractor` (`src/features/motion_extractor.py`) cung cấp hai chế độ:

- **Frame-difference:** `diff_t = |frame_t − frame_{t-1}|` cho `T-1` cặp frame liên tiếp
  (`compute_frame_differences`). Rẻ nhất về chi phí tính toán.
- **Optical flow (Farnebäck):** `flow_t = calcOpticalFlowFarneback(frame_{t-1}, frame_t)`, mã hóa
  lại thành ảnh RGB giả (Hue = hướng chuyển động, Value = độ lớn chuyển động chuẩn hóa,
  `compute_optical_flow_frames`) để có thể đưa qua **cùng backbone CNN** với dòng appearance —
  không cần huấn luyện CNN riêng cho luồng motion (khác two-stream gốc [4], vốn cần 2 CNN riêng).

Vector đặc trưng chuyển động cấp-video, cùng công thức mean-pool:

```
v_motion = (1/(T-1)) · Σ_{t=2}^{T} CNN(motion_frame_t)
```

### 3.4.3. Kết hợp (Late Fusion)

`concat_features()` nối hai vector: `v = [v_appearance ; v_motion] ∈ R^{2D}` (2560 chiều với
MobileNetV2). `TwoStreamFeatureExtractionPipeline` (`src/pipeline/two_stream.py`) thực hiện toàn
bộ quy trình này cho một split và lưu ra `FeatureDataset` — cùng định dạng với baseline
appearance-only, nên có thể dùng lại nguyên vẹn `train_models_from_features` /
`evaluate_models_from_features` (mục 3.5.2) mà không cần sửa code huấn luyện.

### 3.4.4. Chuỗi đặc trưng (không mean-pool) cho ablation tổng hợp

`SequenceFeatureExtractionPipeline` (`src/pipeline/sequence_features.py`) lưu toàn bộ chuỗi
`(T, D)` thay vì mean-pool, phục vụ hai mục đích:

1. **Ablation chiến lược tổng hợp** (Chương 4, Bảng 4.3): so sánh `pool_mean`, `pool_max`,
   `pool_mean_std` (nối mean và độ lệch chuẩn theo từng chiều — một proxy rẻ cho "mức độ biến
   thiên", tức chuyển động, mà mean đơn thuần bỏ qua hoàn toàn).
2. **Huấn luyện temporal head có học** (mục 3.5.3).

## 3.5. Mô hình phân loại

### 3.5.1. SVM và Random Forest

`build_svm_pipeline()` (`src/models/svm_model.py`): `Pipeline([StandardScaler(), SVC(
probability=True)])` — đóng gói cả bước chuẩn hóa vào cùng một đối tượng, lưu bằng `joblib`, để
suy luận không bao giờ bị lệch scaler so với lúc huấn luyện. `build_random_forest_pipeline()`
(`src/models/random_forest_model.py`): `RandomForestClassifier`. Siêu tham số mặc định được tinh
chỉnh bằng `grid_search_svm` / `grid_search_random_forest` (`src/pipeline/train.py`) trên tập
validation nội bộ (mục 3.2), **không** trên tập test.

### 3.5.2. Huấn luyện và đánh giá train-vs-test

`train_models_from_features()` fit cả hai mô hình trên vector đặc trưng cấp-video của tập train.
`evaluate_models_from_features()` đánh giá **trên cả train và test** (không chỉ test) — khoảng
cách Accuracy giữa hai split là cơ sở chẩn đoán overfitting (Chương 4, mục 4.5), điều mã nguồn gốc
của đề tài trước khi sửa không thực hiện.

### 3.5.3. Temporal Head (BiLSTM)

`build_bilstm_head()` (`src/models/temporal_head.py`): nhận trực tiếp chuỗi `(T, D)` (không
mean-pool), một lớp `Bidirectional(LSTM(64))` + `Dropout` + `Dense` + sigmoid. Vì backbone CNN vẫn
đóng băng, phần học được chỉ là temporal head — rất ít tham số, huấn luyện được trong vài phút
trên CPU. Đây là "trần trên" (upper bound thực nghiệm, trong phạm vi không fine-tune CNN) cho
mức độ mean-pooling đơn giản có thể cải thiện bằng cách học cách tổng hợp thời gian thay vì tổng
hợp cố định.

### 3.5.4. Mô hình đối chứng: fine-tune kiến trúc video hiện đại

Ngoài các nhánh CNN-đóng-băng ở trên, đề tài fine-tune một mô hình video hiện đại (X3D-S hoặc
R(2+1)D-18, pretrained Kinetics-400 [10], [20]) trực tiếp trên RWF-2000 làm điểm neo cận SOTA, đặt
cạnh 87,25% của Flow Gated Network — script tương ứng: `src/pipeline/finetune_video_model.py`
(xem `docs/EXPERIMENTS_RUNBOOK.md` để chạy trên Colab/GPU).

### 3.5.5. Suy luận cấp video (Video-level Prediction)

`VideoPredictor.predict()` (`src/pipeline/predict.py`) — điểm sửa lỗi quan trọng nhất về mặt
phương pháp luận so với mã nguồn gốc của đề tài: mô hình được **huấn luyện** trên vector cấp-video
(mean-pool cả `T` frame thành 1 vector/video), nên lúc **suy luận** cũng phải dùng đúng loại vector
đó, không phải vector từng frame riêng lẻ. Cụ thể:

```
video_feature = mean(frame_features, axis=0)     # khớp đúng cách huấn luyện
video_probability = model.predict_proba(video_feature)[1]
predicted_label = "Violence" nếu video_probability ≥ 0.5, ngược lại "Non-Violence"
```

Xác suất theo từng frame (`frame_probabilities`) vẫn được tính và trả về để hiển thị trực quan
(biểu đồ "điểm bạo lực theo thời gian" trong demo, `app/streamlit_app.py`), nhưng được ghi chú rõ
là **chỉ mang tính định tính** — mô hình chưa từng được huấn luyện trên vector từng frame riêng lẻ
nên xác suất ở mức đó không được hiệu chỉnh (calibrated) và không dùng để ra quyết định cuối cùng.

## 3.6. Pseudocode toàn bộ pipeline

```text
# ==== Huấn luyện (appearance + motion, two-stream) ====
Input: train_videos, val_videos, test_videos (đã split theo video, không rò rỉ)
Input: config (num_frames=16, image_size=224, backbone='MobileNetV2', motion_mode='optical_flow')

for split in {train, val, test}:
    features_split = []
    labels_split = []
    for (video_path, label) in split:
        frames = FrameExtractor.sample_frames(video_path, num_frames)      # (T, H, W, 3)
        if split == train:
            frames = ClipAugmentor(frames)                                  # nhất quán cả clip
        appearance_vec = mean( CNN(frames) )                                # (D,)
        motion_frames  = OpticalFlow(frames)                                # (T-1, H, W, 3)
        motion_vec     = mean( CNN(motion_frames) )                         # (D,)
        feature_vec    = concat(appearance_vec, motion_vec)                 # (2D,)
        features_split.append(feature_vec); labels_split.append(label)
    save(features_split, labels_split, f"{split}_features_twostream.pkl")

X_train, y_train = load(train_features_twostream)
X_val,   y_val   = load(val_features_twostream)

best_svm_params = GridSearchCV(SVM_pipeline, param_grid, cv=5, scoring='f1')
                    .fit(X_train, y_train).best_params_          # chọn trên VAL, không TEST
svm_model = SVM_pipeline(**best_svm_params).fit(X_train, y_train)
rf_model  = RandomForest(**best_rf_params).fit(X_train, y_train)

save(svm_model, "models/svm_pipeline_twostream.joblib")
save(rf_model,  "models/random_forest_twostream.joblib")

# ==== Đánh giá (một lần duy nhất trên TEST) ====
X_test, y_test = load(test_features_twostream)
for model in {svm_model, rf_model}:
    metrics = evaluate(model, X_test, y_test)     # Accuracy, Precision, Recall, F1, ROC-AUC, AP
    save_confusion_matrix(model, X_test, y_test)
    save_roc_pr_curves(model, X_test, y_test)

# ==== Suy luận một video mới ====
function predict_video(video_path, model):
    frames = FrameExtractor.sample_frames(video_path, num_frames)
    appearance_frame_features = CNN(frames)                    # (T, D)
    motion_frames  = OpticalFlow(frames)
    motion_frame_features = CNN(motion_frames)                 # (T-1, D)

    video_appearance = mean(appearance_frame_features, axis=0)
    video_motion     = mean(motion_frame_features, axis=0)
    video_feature    = concat(video_appearance, video_motion)  # KHỚP cách huấn luyện

    p_violence = model.predict_proba(video_feature)[1]
    label = "Violence" if p_violence >= 0.5 else "Non-Violence"
    confidence = p_violence if label == "Violence" else 1 - p_violence
    return label, confidence
```
