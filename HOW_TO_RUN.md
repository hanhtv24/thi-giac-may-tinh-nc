# Hướng Dẫn Chạy Project

Tài liệu này mô tả cách chạy project `Violence Detection in Videos Using CNN-based Feature Extraction and Machine Learning` từ đầu đến cuối trên Windows + VS Code.

## 1. Chuẩn Bị Môi Trường

Project đã được thiết kế để chạy với virtual environment `.venv` trong workspace.

### Cách kích hoạt môi trường

```powershell
.\.venv\Scripts\activate
```

Nếu bạn muốn tạo lại môi trường từ đầu:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Kiểm tra interpreter

Trong VS Code, chọn Python interpreter là:

```text
.venv\Scripts\python.exe
```

Đây là môi trường đã được dùng để kiểm tra project.

## 2. Cài Dependencies

Nếu chưa cài, chạy:

```powershell
pip install -r requirements.txt
```

Lưu ý:
- `opencv-python`, `pytest`, `scikit-learn`, `joblib`, `pandas` đã được dùng trong project.
- `tensorflow` cần Python 3.11 hoặc 3.12 nếu bạn muốn trích xuất CNN thật bằng MobileNetV2/ResNet50.

## 3. Đặt Dataset

Project hỗ trợ dataset local theo cấu trúc:

```text
data/
├── raw/
│   ├── train/
│   │   ├── Fight/
│   │   └── NonFight/
│   └── test/
│       ├── Fight/
│       └── NonFight/
├── processed/
├── frames/
└── features/
```

### Việc cần làm

1. Tải dataset RWF-2000 hoặc dataset tương đương.
2. Giải nén vào `data/raw/`.
3. Đảm bảo video nằm trong đúng class folder.
4. Nếu tên folder khác, sửa lại `configs/config.yaml`.

## 4. Kiểm Tra Dataset

Chạy:

```powershell
python main.py explore
```

Lệnh này sẽ:
- quét `data/raw/train`
- quét `data/raw/test`
- in số video theo từng class

Nếu dataset chưa có, lệnh vẫn chạy nhưng sẽ báo 0 video.

## 5. Chạy Pipeline Theo Từng Bước

### Bước 1: Trích xuất frame

```powershell
python main.py extract-frames --split train
```

Bạn có thể đổi sang `test` nếu muốn:

```powershell
python main.py extract-frames --split test
```

Kết quả sẽ được lưu vào `data/frames/`.

### Bước 2: Trích xuất CNN feature

```powershell
python main.py extract-features --split all
```

Kết quả lưu vào `data/features/`:
- `train_features.pkl`
- `test_features.pkl`

### Bước 3: Train model

```powershell
python main.py train
```

Kết quả lưu vào `models/`:
- `svm_pipeline.joblib`
- `random_forest.joblib`

### Bước 4: Evaluate model

```powershell
python main.py evaluate
```

Kết quả lưu vào `results/metrics/`:
- `model_comparison.csv`
- classification report
- confusion matrix

### Bước 5: Predict video mới

```powershell
python main.py predict --video path\to\video.mp4
```

Ví dụ:

```powershell
python main.py predict --video data\raw\test\Fight\sample.mp4
```

## 6. Chạy Notebook

Notebook nằm trong `notebooks/`.

Thứ tự khuyến nghị:

1. `notebooks/01_data_exploration.ipynb`
2. `notebooks/02_video_preprocessing.ipynb`
3. `notebooks/03_feature_extraction.ipynb`
4. `notebooks/04_model_training.ipynb`
5. `notebooks/05_evaluation_and_demo.ipynb`
6. `notebooks/06_continue_workflow.ipynb`

### Cách mở trong VS Code

1. Mở file `.ipynb`.
2. Chọn kernel là `.venv`.
3. Chạy lần lượt từng cell từ trên xuống dưới.

## 7. Chạy Test

Chạy toàn bộ test:

```powershell
python -m pytest -q
```

Kết quả hiện tại của project là:
- 9 tests pass
- test có dùng fake backend để không phụ thuộc TensorFlow trong môi trường hiện tại

## 8. Cấu Hình Quan Trọng

File cấu hình chính:

```text
configs/config.yaml
```

Các tham số có thể chỉnh:
- `dataset.train_dir`
- `dataset.test_dir`
- `preprocessing.num_frames`
- `preprocessing.image_size`
- `cnn.model_name`
- `cnn.weights`
- `cnn.input_size`
- `feature_extraction.output_dir`
- `model.random_state`

## 9. Output Mong Đợi

Sau khi chạy đầy đủ pipeline, bạn sẽ có:

```text
models/
├── svm_pipeline.joblib
└── random_forest.joblib

data/features/
├── train_features.pkl
└── test_features.pkl

results/metrics/
├── model_comparison.csv
├── svm_classification_report.txt
├── random_forest_classification_report.txt
└── confusion matrix files

results/predictions/
└── sample_prediction.json
```

## 10. Quy Trình MVP Nhanh Nhất

Nếu bạn chỉ muốn demo nhanh nhất, hãy chạy theo thứ tự này:

```powershell
python main.py explore
python main.py extract-features --split all
python main.py train
python main.py evaluate
python main.py predict --video path\to\video.mp4
```

## 11. Lỗi Thường Gặp

### 1. `ModuleNotFoundError: cv2`
- Cài lại dependencies trong `.venv`.
- Đảm bảo VS Code đang dùng đúng interpreter của `.venv`.

### 2. `TensorFlow is required for default CNN feature extraction`
- Cài TensorFlow bằng Python 3.11 hoặc 3.12.
- Nếu chỉ test logic, bạn có thể chạy test hiện tại vì test dùng fake backend.

### 3. Không có video trong dataset
- Kiểm tra lại cấu trúc `data/raw/train` và `data/raw/test`.
- Chạy `python main.py explore` để xác nhận số lượng video.

### 4. Thiếu model khi predict/evaluate
- Chạy `python main.py train` trước.

## 12. Gợi Ý Trình Bày Báo Cáo

Khi thuyết trình, bạn có thể đi theo luồng:

1. Dataset
2. Frame sampling
3. CNN feature extraction
4. SVM / Random Forest
5. Evaluation
6. Video-level prediction

## 13. Tóm Tắt Nhanh

- Dùng `.venv`
- Đặt dataset vào `data/raw/`
- Chạy `explore`
- Chạy `extract-features`
- Chạy `train`
- Chạy `evaluate`
- Chạy `predict`

