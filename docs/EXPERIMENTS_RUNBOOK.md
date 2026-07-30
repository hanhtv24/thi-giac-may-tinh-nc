# Experiments Runbook

Sổ tay ánh xạ **mỗi bảng/hình trong `docs/report/04_thuc_nghiem.md`** tới **đúng lệnh** cần chạy
để sinh ra nó, theo đúng thứ tự. Chạy trên máy có dataset RWF-2000 thật, Python 3.12, đã
`pip install -r requirements.txt` (bao gồm TensorFlow).

## 0. Xác minh môi trường

```bash
python -m pytest -q          # phải ra 35/35 pass (fake backend, không cần TensorFlow)
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices())"
```

## 1. Xác minh dataset (bắt buộc trước khi chạy bất kỳ thực nghiệm nào)

1. Tải RWF-2000 từ [repo chính thống](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
   hoặc mirror Kaggle đã chọn.
2. Đối chiếu số lượng file: `train/Fight` (500), `train/NonFight` (1100 → thực ra 800/800 tuỳ
   phiên bản mirror — **kiểm tra đúng con số của mirror đang dùng, không giả định**),
   `val/Fight` (200), `val/NonField` (200). Tổng train=1600, val=400.
3. Đặt vào `data/raw/train/` và `data/raw/test/` (= `val/` gốc, xem `configs/config.yaml`).
4. Ghi kết quả xác minh vào `docs/dataset_verification.md` (tạo mới, không có trong repo mẫu vì
   phụ thuộc dataset thật đang dùng).

```bash
python main.py explore   # -> điền vào Bảng 4.0
```

## 2. Tách validation nội bộ

```bash
python scripts/make_val_split.py --config configs/config.yaml --val-ratio 0.2
# -> data/splits/{train,val,test}_manifest.csv
# KHÔNG chạm vào test_manifest.csv / data/raw/test cho đến bước 8.
```

## 3. Baseline appearance-only (Bảng 4.1, dòng 1–2)

```bash
python main.py extract-features --split all
python main.py train
python main.py evaluate
# -> results/metrics/model_comparison.csv (dòng SVM/RF, split=train và split=test)
# -> results/metrics/roc_curve.png, pr_curve.png
```

## 4. Two-stream: frame-diff và optical flow (Bảng 4.1, dòng 3–4)

```python
from src.config import load_config
from src.pipeline.two_stream import build_two_stream_pipeline, extract_two_stream_for_splits
from src.pipeline.train import train_models_from_features, evaluate_models_from_features

cfg = load_config("configs/config.yaml")

for mode in ["frame_diff", "optical_flow"]:
    pipeline = build_two_stream_pipeline(cfg, motion_mode=mode, output_dir=f"data/features/{mode}")
    extract_two_stream_for_splits(pipeline, split="all")
    train_models_from_features(
        f"data/features/{mode}/train_features_twostream.pkl",
        f"data/features/{mode}/test_features_twostream.pkl",
        model_dir=f"models/{mode}",
    )
    evaluate_models_from_features(
        f"data/features/{mode}/train_features_twostream.pkl",
        f"data/features/{mode}/test_features_twostream.pkl",
        model_dir=f"models/{mode}",
        results_dir=f"results/metrics/{mode}",
    )
```

## 5. Sequence features + BiLSTM temporal head (Bảng 4.1 dòng 5, Bảng 4.3)

```python
from src.config import load_config
from src.pipeline.sequence_features import build_sequence_pipeline, extract_sequences_for_splits

cfg = load_config("configs/config.yaml")
pipeline = build_sequence_pipeline(cfg)
extract_sequences_for_splits(pipeline, split="all")
```

```bash
python scripts/run_ablation.py --study pooling --feature-dir data/features
# -> results/metrics/ablation_pooling.csv (Bảng 4.3, mean/max/mean_std)
```

BiLSTM (dòng cuối Bảng 4.3, dòng 5 Bảng 4.1) — dùng `src/models/temporal_head.py`:
`build_bilstm_head` + `train_temporal_head` trên `SequenceFeatureDataset` đã sinh ở trên; sau khi
train, dùng `predict_temporal_head` để lấy xác suất, đưa vào
`src.evaluation.metrics.evaluate_binary_classifier`-style tính toán thủ công (model không phải
sklearn Estimator nên không gọi trực tiếp `evaluate_binary_classifier`, cần bọc bằng một adapter
nhỏ có `.predict()`/`.predict_proba()` gọi `predict_temporal_head`).

## 6. Fine-tune mô hình đối chứng (Bảng 4.1, dòng "X3D-S / R(2+1)D-18")

Yêu cầu GPU (khuyến nghị Colab T4 free). Cài PyTorch riêng (không có trong `requirements.txt`
chính vì đây là dependency cô lập, chỉ dùng cho bước này):

```bash
pip install torch torchvision
```

```python
from src.config import load_config
from src.pipeline.finetune_video_model import run_finetuning

cfg = load_config("configs/config.yaml")
run_finetuning(cfg, epochs=10, batch_size=8, output_path="models/r2plus1d_finetuned.pt")
```

Đánh giá trên test set bằng `evaluate_video_model` (cùng module) + `DataLoader` dựng từ
`build_video_clip_dataset(test_items, frame_extractor)`.

## 7. Grid search siêu tham số (trên VALIDATION, không phải test)

```python
from src.pipeline.extract_features import FeatureDataset
from src.pipeline.train import encode_labels, grid_search_svm, grid_search_random_forest, save_grid_search_results

train_ds = FeatureDataset.load("data/features/train_features.pkl")
# lọc theo data/splits/val_manifest.csv để lấy đúng tập validation nội bộ, KHÔNG dùng toàn bộ train
# (xem scripts/make_val_split.py để biết video nào thuộc val)

svm_search = grid_search_svm(train_ds.features, encode_labels(train_ds.labels))
save_grid_search_results(svm_search, "results/metrics/svm_grid_search.csv")

rf_search = grid_search_random_forest(train_ds.features, encode_labels(train_ds.labels))
save_grid_search_results(rf_search, "results/metrics/rf_grid_search.csv")
```

## 8. Ablation: số frame và backbone (Bảng 4.2, 4.4)

```bash
python scripts/run_ablation.py --study num_frames    # Bảng 4.2
python scripts/run_ablation.py --study backbone       # Bảng 4.4
```

## 9. Ablation: augmentation (Bảng 4.5)

Chạy bước 3 (extract-features) hai lần: một lần với `ClipAugmentor` tắt (mặc định hiện tại của
`FeatureExtractionPipeline`, augmentation chưa được nối dây tự động vào `main.py extract-features`
— cần gọi thủ công `ClipAugmentor()(frames)` trước khi đưa vào CNN, hoặc bật qua tham số khi mở
rộng CLI), một lần bật, so sánh Accuracy train vs test.

## 10. Benchmark chi phí tính toán (Bảng 4.7, mục 4.7)

```bash
python scripts/benchmark_latency.py --model-dir models --model svm --num-videos 30
# -> results/metrics/latency_benchmark.csv + _summary.json
```
Lặp lại cho từng cấu hình mô hình muốn đưa vào Bảng 4.7 (đổi `--model-dir`).

## 11. Phân tích lỗi + CAM (mục 4.6)

```bash
python scripts/error_analysis.py --feature-file data/features/test_features.pkl --model svm
python scripts/class_activation_map.py --video "<đường dẫn 1 video ví dụ>"
```

## 12. Cross-dataset (Bảng 4.6)

```bash
python scripts/cross_dataset_eval.py --target-dir data/external/RLVS --model-dir models --model svm
```

## 13. Kiểm định thống kê (mục 4.5)

```python
from src.evaluation.metrics import mcnemar_test
# y_true, y_pred_baseline, y_pred_twostream lấy từ bước 3 và bước 4
statistic, p_value = mcnemar_test(y_true, y_pred_baseline, y_pred_twostream)
print(statistic, p_value)
```

## 14. Điền số liệu vào báo cáo

Sau khi có toàn bộ CSV/JSON/PNG ở trên, mở `docs/report/04_thuc_nghiem.md`, thay từng
`[CHỜ CHẠY THẬT]` bằng số thật, và viết phần Thảo luận (mục 4.5) dựa trên số liệu vừa có — không
copy nguyên văn khung phân tích, phải diễn giải cụ thể theo con số thực tế thu được.
