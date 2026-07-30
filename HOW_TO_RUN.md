# Hướng Dẫn Chạy Project

Tài liệu này mô tả cách chạy project `Violence Detection in Videos Using CNN-based Feature
Extraction and Machine Learning` từ đầu đến cuối trên Windows + VS Code.

## 1. Chuẩn Bị Môi Trường

Project được thiết kế để chạy với virtual environment `.venv`, **Python 3.12** (TensorFlow chưa
hỗ trợ Python 3.14 - nếu `python --version` trên máy bạn ra 3.13/3.14, hãy trỏ tường minh đến một
bản Python 3.12 khi tạo venv).

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Nếu máy có nhiều bản Python cài song song:

```powershell
py -3.12 -m venv .venv
```

### Kiểm tra interpreter

Trong VS Code, chọn Python interpreter là `.venv\Scripts\python.exe`.

## 2. Cài Dependencies

```powershell
pip install -r requirements.txt
```

Ghi chú:
- `requirements.txt` đã pin phiên bản cụ thể, được xác nhận bằng cách thực sự chạy `pytest`
  trong môi trường phát triển (xem mục 7).
- `tensorflow` cần cho trích xuất CNN thật (MobileNetV2/ResNet50) và cho BiLSTM temporal head.
  Bộ test hiện tại dùng fake backend nên **`pytest` vẫn pass mà không cần TensorFlow**.
- `streamlit`, `fastapi`, `uvicorn` chỉ cần nếu bạn muốn chạy demo UI / API (mục 9).

## 3. Đặt Dataset

Project hỗ trợ dataset local theo cấu trúc:

```text
data/
├── raw/
│   ├── train/
│   │   ├── Fight/
│   │   └── NonFight/
│   └── test/           # <- trỏ vào thư mục val/ gốc của RWF-2000
│       ├── Fight/
│       └── NonFight/
├── processed/
├── frames/
├── features/
└── splits/              # sinh ra bởi scripts/make_val_split.py
```

### Việc cần làm

1. Tải RWF-2000 từ [repo chính thống](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
   hoặc mirror đã xác minh (xem `docs/EXPERIMENTS_RUNBOOK.md` mục "Xác minh dataset").
2. Giải nén vào `data/raw/` (`train/` và `test/` = `val/` gốc).
3. Đảm bảo video nằm trong đúng class folder `Fight` / `NonFight`.
4. Nếu tên folder khác, sửa lại `configs/config.yaml`.
5. Chạy `python scripts/make_val_split.py` để tách 20% tập train làm validation nội bộ (không
   đụng vào `test/` cho đến bước báo cáo cuối cùng).

## 4. Kiểm Tra Dataset

```powershell
python main.py explore
```

Lệnh này quét `data/raw/train`, `data/raw/test`, in số video theo từng class. Nếu dataset chưa
có, lệnh vẫn chạy nhưng báo 0 video.

## 5. Chạy Pipeline Baseline (appearance-only)

```powershell
python main.py extract-frames --split train
python main.py extract-features --split all
python main.py train
python main.py evaluate
python main.py predict --video data\raw\test\Fight\sample.mp4
```

Kết quả lưu vào `data/features/`, `models/`, `results/metrics/` (bao gồm `roc_curve.png`,
`pr_curve.png`, và `model_comparison.csv` với cả dòng train lẫn test để chẩn đoán overfitting).

## 6. Chạy Pipeline Two-Stream (đóng góp chính)

Chưa có subcommand CLI riêng cho two-stream (dùng trực tiếp Python API - xem README.md mục
"Run Pipeline (two-stream)"):

```powershell
python -c "from src.config import load_config; from src.pipeline.two_stream import build_two_stream_pipeline, extract_two_stream_for_splits; cfg = load_config('configs/config.yaml'); p = build_two_stream_pipeline(cfg, motion_mode='optical_flow'); print(extract_two_stream_for_splits(p, split='all'))"
```

Sau đó train/evaluate trên `data/features/{train,test}_features_twostream.pkl` bằng
`train_models_from_features` / `evaluate_models_from_features` (đổi `model_dir` để không ghi đè
model baseline).

## 7. Chạy Ablation / Benchmark / Phân tích lỗi / CAM / Cross-dataset

```powershell
python scripts/run_ablation.py --study num_frames
python scripts/run_ablation.py --study backbone
python scripts/run_ablation.py --study pooling --feature-dir data/features
python scripts/benchmark_latency.py --num-videos 30
python scripts/error_analysis.py --feature-file data/features/test_features.pkl
python scripts/class_activation_map.py --video data\raw\test\Fight\sample.mp4
python scripts/cross_dataset_eval.py --target-dir data\external\RLVS
```

Mỗi script tương ứng với đúng một bảng/hình trong `docs/report/04_thuc_nghiem.md` - xem
`docs/EXPERIMENTS_RUNBOOK.md` để biết ánh xạ đầy đủ.

## 8. Chạy Notebook

Notebook nằm trong `notebooks/`, chạy tuần tự 01 → 06, kernel chọn `.venv`.

## 9. Chạy Demo

Streamlit:

```powershell
streamlit run app\streamlit_app.py
```

FastAPI:

```powershell
uvicorn src.api.app:app --reload
```

Docker (build 1 lần, chạy cả 2 chế độ):

```powershell
docker build -t violence-detection .
docker run -p 8501:8501 -v ${PWD}/models:/app/models violence-detection demo
docker run -p 8000:8000 -v ${PWD}/models:/app/models violence-detection api
```

## 10. Chạy Test

```powershell
python -m pytest -q
```

**Kết quả đã xác nhận bằng cách thực sự chạy trong môi trường phát triển (Python 3.12, venv
`.venv`, không cài TensorFlow): 35/35 test pass.** Toàn bộ test dùng fake CNN/classifier backend
nên không phụ thuộc TensorFlow, GPU, hay dataset RWF-2000 thật. Bộ test bao phủ: dataset
scanning, video metadata, frame sampling (kể cả resize giữ tỉ lệ), augmentation nhất quán theo
clip, motion feature extraction (frame-diff + optical flow), sequence-feature pooling (mean/max/
mean+std), two-stream feature extraction, train/evaluate + overfitting check, hyperparameter grid
search, extended metrics (ROC/PR curve, threshold analysis, McNemar test), và endpoint FastAPI
`/predict`.

> Khi cài thêm TensorFlow và chạy trên máy có RWF-2000 thật, cập nhật lại số liệu trong mục này
> nếu số lượng test thay đổi (ví dụ sau khi thêm test cho `class_activation_map.py` chạy bằng
> backend TensorFlow thật).

## 11. Cấu Hình Quan Trọng

File cấu hình chính: `configs/config.yaml` (đã có comment giải thích từng key, đặc biệt lưu ý
`dataset.test_dir` phải trỏ vào thư mục `val/` gốc của RWF-2000).

## 12. Output Mong Đợi

```text
models/
├── svm_pipeline.joblib
└── random_forest.joblib

data/features/
├── train_features.pkl
├── test_features.pkl
├── train_features_twostream.pkl
└── test_features_twostream.pkl

data/splits/
├── train_manifest.csv
├── val_manifest.csv
└── test_manifest.csv

results/metrics/
├── model_comparison.csv          (train + test rows)
├── roc_curve.png / pr_curve.png
├── svm_classification_report.txt
├── random_forest_classification_report.txt
├── *_confusion_matrix.png
├── ablation_num_frames.csv / ablation_backbone.csv / ablation_pooling.csv
└── latency_benchmark.csv / latency_benchmark_summary.json

results/figures/
├── cam/            (Class Activation Map overlays)
└── fail_cases/      (FN/FP contact sheets)
```

## 13. Quy Trình MVP Nhanh Nhất

```powershell
python main.py explore
python main.py extract-features --split all
python main.py train
python main.py evaluate
python main.py predict --video path\to\video.mp4
```

## 14. Lỗi Thường Gặp

### 1. `ModuleNotFoundError: cv2`
- Cài lại dependencies trong `.venv`. Đảm bảo VS Code đang dùng đúng interpreter.

### 2. `TensorFlow is required for default CNN feature extraction`
- Cài TensorFlow trong Python 3.12. Nếu chỉ chạy test logic, không cần TensorFlow (fake backend).

### 3. Không có video trong dataset
- Kiểm tra cấu trúc `data/raw/train` và `data/raw/test`. Chạy `python main.py explore`.

### 4. Thiếu model khi predict/evaluate
- Chạy `python main.py train` trước.

### 5. `_tkinter.TclError` khi vẽ biểu đồ
- `src/evaluation/metrics.py` đã ép matplotlib dùng backend `Agg` (headless) nên lỗi này không
  còn xảy ra trong pipeline; nếu vẫn gặp, kiểm tra có code khác import `matplotlib.pyplot` trước
  khi `matplotlib.use("Agg")` được gọi hay không.

### 6. Grid search / ablation chạy chậm
- Đây là các bước tốn CPU thật sự (trích feature CNN cho nhiều cấu hình). Chạy qua đêm hoặc giảm
  `--num-videos` / kích thước dataset thử nghiệm trước.

## 15. Gợi Ý Trình Bày Báo Cáo

1. Dataset & split (train/val/test, xác minh với bản gốc)
2. Frame sampling & augmentation
3. Appearance stream (CNN feature extraction)
4. Motion stream (frame-diff / optical flow) - đóng góp chính
5. Classifier (SVM / Random Forest / BiLSTM) + hyperparameter search
6. Evaluation (Accuracy/Precision/Recall/F1/ROC-AUC/AP, ROC/PR curve, confusion matrix)
7. Ablation (num_frames, backbone, pooling)
8. Phân tích lỗi (FN/FP, CAM) + so sánh SOTA
9. Chi phí triển khai (FPS/latency/model size) + demo

## 16. Tóm Tắt Nhanh

- Dùng `.venv` (Python 3.12)
- Đặt dataset vào `data/raw/`, tách val bằng `scripts/make_val_split.py`
- Baseline: `extract-features` → `train` → `evaluate` → `predict`
- Đóng góp: two-stream pipeline, ablation, benchmark, CAM, cross-dataset
- Demo: `streamlit run app/streamlit_app.py` hoặc `uvicorn src.api.app:app`
- Test: `python -m pytest -q` → 35/35 pass (đã xác nhận thật)
