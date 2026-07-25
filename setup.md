Bạn là Senior Python Developer, Data Mining Engineer và Computer Vision Engineer.

Tôi đang thực hiện một đề tài nhỏ kết thúc môn Data Mining với thời gian khoảng 5 ngày.

Hãy xây dựng hoàn chỉnh một project Python chạy được bằng VS Code với đề tài:

"Phát hiện cảnh bạo lực trong video sử dụng kỹ thuật học máy và trích xuất đặc trưng từ mạng CNN"

Tên tiếng Anh:
"Violence Detection in Videos Using CNN-based Feature Extraction and Machine Learning"

==================================================
1. MỤC TIÊU PROJECT
==================================================

Xây dựng một pipeline hoàn chỉnh để phân loại video thành 2 lớp:

- Violence: Có cảnh bạo lực
- Non-Violence: Không có cảnh bạo lực

Pipeline chính:

Video Dataset
    ↓
Video Preprocessing
    ↓
Frame Sampling
    ↓
CNN Pretrained Feature Extraction
    ↓
Feature Vector
    ↓
Machine Learning Classification
    ↓
Violence / Non-Violence
    ↓
Model Evaluation
    ↓
Demo dự đoán video mới

Project phải ưu tiên tính ổn định, dễ chạy, dễ hiểu và phù hợp để trình bày trong môn Data Mining.

Không xây dựng hệ thống realtime CCTV hoặc web application trong phiên bản MVP.

==================================================
2. DATASET
==================================================

Sử dụng dataset RWF-2000 hoặc dataset tương đương về Violence / Non-Violence Video Classification.

Project phải hỗ trợ dataset local theo cấu trúc:

data/
├── raw/
│   ├── train/
│   │   ├── Fight/
│   │   └── NonFight/
│   └── test/
│       ├── Fight/
│       └── NonFight/

Nếu cấu trúc dataset thực tế khác, hãy xây dựng một lớp/configuration để dễ dàng thay đổi đường dẫn.

Không hard-code đường dẫn tuyệt đối của máy cá nhân.

Cung cấp hướng dẫn rõ ràng trong README.md về:

1. Dataset lấy từ đâu.
2. Cách download.
3. Cách đặt dataset vào project.
4. Cách kiểm tra dataset.
5. Cách chạy pipeline.

Không tự động download dataset lớn nếu điều đó làm project khó chạy hoặc phụ thuộc vào API/token.

==================================================
3. CÔNG NGHỆ
==================================================

Sử dụng:

- Python 3.11 hoặc 3.12
- VS Code
- Jupyter Notebook
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow/Keras
- tqdm
- joblib
- PyYAML nếu cần

CNN Feature Extractor:

Ưu tiên MobileNetV2 pretrained ImageNet để project có thể chạy trên máy không có GPU.

Thiết kế architecture để có thể chuyển sang ResNet50 dễ dàng thông qua configuration.

Machine Learning Models:

1. SVM
2. Random Forest

Mục tiêu là so sánh hiệu quả hai mô hình.

Không train CNN từ đầu.

Sử dụng Transfer Learning / Pretrained CNN chỉ để trích xuất đặc trưng.

==================================================
4. KIẾN TRÚC PROJECT
==================================================

Tạo project theo cấu trúc:

violence-detection/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── frames/
│   └── features/
│
├── models/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_video_preprocessing.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_evaluation_and_demo.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── config.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   └── video_loader.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── frame_extractor.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── cnn_extractor.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── svm_model.py
│   │   └── random_forest_model.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py
│   │
│   └── pipeline/
│       ├── __init__.py
│       ├── extract_features.py
│       ├── train.py
│       └── predict.py
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── extract_frames.py
│   ├── extract_features.py
│   ├── train_models.py
│   └── predict_video.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_frame_extractor.py
│   ├── test_feature_extractor.py
│   └── test_models.py
│
├── configs/
│   └── config.yaml
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
│
├── requirements.txt
├── .gitignore
├── README.md
└── main.py

Có thể điều chỉnh cấu trúc nếu có lý do kỹ thuật rõ ràng, nhưng phải giữ project đơn giản và dễ hiểu.

==================================================
5. DATA PREPROCESSING
==================================================

Xây dựng module xử lý video bằng OpenCV.

Yêu cầu:

- Đọc video.
- Kiểm tra video có hợp lệ không.
- Lấy thông tin:
  - FPS
  - Width
  - Height
  - Frame count
  - Duration.
- Sampling frame theo chiến lược uniform sampling.
- Cho phép cấu hình số frame lấy từ mỗi video.
- Mặc định lấy 16 frames/video.
- Resize frame về 224x224.
- Chuyển BGR sang RGB.
- Chuẩn hóa input phù hợp với MobileNetV2.
- Có progress bar bằng tqdm.
- Xử lý exception khi video lỗi.
- Không làm crash toàn bộ pipeline nếu một video bị lỗi.

Có thể lưu frame vào:

data/frames/

Nhưng cần thiết kế configuration để có thể:
- lưu frame ra disk
- hoặc xử lý trực tiếp trong memory.

Ưu tiên cách đơn giản, dễ hiểu.

==================================================
6. CNN FEATURE EXTRACTION
==================================================

Xây dựng class:

CNNFeatureExtractor

Sử dụng MobileNetV2:

- weights="imagenet"
- include_top=False
- pooling="avg"

Model phải được load một lần và tái sử dụng.

Input:

224x224x3

Output:

Feature Vector.

Thiết kế code để có thể dễ dàng thay đổi:

MobileNetV2
ResNet50

thông qua config.yaml.

Ví dụ:

cnn:
  model_name: MobileNetV2
  weights: imagenet
  input_size: 224

Không train CNN.

CNN chỉ được sử dụng để extract feature.

Lưu feature vào:

data/features/

Có thể sử dụng:

.npy

hoặc

.pkl

Yêu cầu lưu:

- X features
- y labels
- video_ids hoặc video_paths

Quan trọng:

Phải tránh DATA LEAKAGE.

Nếu cùng một video có nhiều frame thì các frame của cùng một video không được ngẫu nhiên chia vào cả train và test.

Việc split train/test phải thực hiện ở cấp độ VIDEO trước khi extract feature hoặc đảm bảo tất cả frame của một video thuộc cùng một tập.

==================================================
7. MACHINE LEARNING
==================================================

Xây dựng hai model:

1. SVM
2. Random Forest

SVM:

- StandardScaler
- SVC
- probability=True

Random Forest:

- RandomForestClassifier
- random_state=42

Train model trên CNN feature vectors.

Lưu model vào:

models/

Ví dụ:

models/
├── svm_pipeline.joblib
└── random_forest.joblib

Nếu sử dụng StandardScaler với SVM, hãy lưu toàn bộ Pipeline bằng joblib để khi inference không bị sai preprocessing.

==================================================
8. EVALUATION
==================================================

Đánh giá bằng:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC nếu phù hợp.

Đặc biệt phân tích:

- Recall của class Violence.
- Precision của class Violence.
- False Positive.
- False Negative.

Tạo:

1. Classification Report.
2. Confusion Matrix.
3. So sánh SVM và Random Forest.

Lưu kết quả vào:

results/metrics/

Lưu biểu đồ vào:

results/figures/

Tạo bảng so sánh:

Model | Accuracy | Precision | Recall | F1-score

Có thể xuất CSV:

results/metrics/model_comparison.csv

==================================================
9. VIDEO-LEVEL PREDICTION
==================================================

Đây là điểm rất quan trọng.

Một video có nhiều frame.

Không được đơn giản dự đoán từng frame rồi coi mỗi frame là một video.

Hãy xây dựng cơ chế:

Video
    ↓
Sample N frames
    ↓
CNN feature cho từng frame
    ↓
ML prediction cho từng frame
    ↓
Aggregate prediction
    ↓
Final Video Prediction

Có thể sử dụng:

- Majority Voting
- Mean probability

Ưu tiên Mean Probability nếu model hỗ trợ predict_proba.

Ví dụ:

Frame predictions:
0.82
0.76
0.91
0.88

Final:
Violence
Confidence:
84.25%

Hiển thị rõ:

Video:
example.mp4

Prediction:
VIOLENCE

Confidence:
84.25%

==================================================
10. CLI
==================================================

Tạo CLI đơn giản.

Các command:

1. Explore dataset

python main.py explore

2. Extract frames

python main.py extract-frames

3. Extract CNN features

python main.py extract-features

4. Train models

python main.py train

5. Evaluate models

python main.py evaluate

6. Predict video

python main.py predict --video path/to/video.mp4

Nếu dùng argparse hoặc Typer thì ưu tiên argparse để giảm dependency.

==================================================
11. NOTEBOOKS
==================================================

Tạo notebook có nội dung rõ ràng, có Markdown giải thích.

Notebook 1:
01_data_exploration.ipynb

Nội dung:

- Load dataset.
- Thống kê số video.
- Phân bố class.
- Kiểm tra class imbalance.
- Hiển thị một số frame mẫu.
- Biểu đồ dataset distribution.

Notebook 2:
02_video_preprocessing.ipynb

Nội dung:

- Load video.
- Hiển thị metadata.
- Extract frames.
- Visualize frames.
- Kiểm tra preprocessing.

Notebook 3:
03_feature_extraction.ipynb

Nội dung:

- Load MobileNetV2.
- Extract features.
- Kiểm tra shape.
- Lưu features.

Notebook 4:
04_model_training.ipynb

Nội dung:

- Load features.
- Train/test split theo VIDEO.
- Train SVM.
- Train Random Forest.
- Lưu model.

Notebook 5:
05_evaluation_and_demo.ipynb

Nội dung:

- Load trained models.
- Evaluation.
- Confusion Matrix.
- Classification Report.
- Compare models.
- Predict một video mới.
- Hiển thị kết quả.

Các notebook phải gọi lại các module trong src/, không copy toàn bộ logic vào notebook.

==================================================
12. TEST
==================================================

Viết unit tests cơ bản bằng pytest.

Test:

- Dataset loader.
- Video loader.
- Frame sampling.
- Frame resize.
- CNN feature extractor output shape.
- Model training.
- Prediction output.

Không cần test quá phức tạp.

Mục tiêu:

pytest

phải chạy được.

==================================================
13. CONFIGURATION
==================================================

Tạo:

configs/config.yaml

Ví dụ:

dataset:
  train_dir: data/raw/train
  test_dir: data/raw/test

preprocessing:
  num_frames: 16
  image_size: 224

cnn:
  model_name: MobileNetV2
  weights: imagenet

model:
  test_size: 0.2
  random_state: 42

Có thể cấu hình:

- Dataset path.
- Number of frames.
- Image size.
- CNN model.
- Random state.

Không hard-code các thông số này trong code.

==================================================
14. REQUIREMENTS.TXT
==================================================

Tạo requirements.txt đầy đủ.

Ưu tiên các thư viện:

numpy
pandas
opencv-python
matplotlib
seaborn
scikit-learn
tensorflow
tqdm
joblib
pyyaml
jupyter
notebook
pytest

Nếu thêm dependency khác, giải thích lý do.

==================================================
15. README.MD
==================================================

README phải hướng dẫn từ đầu đến cuối:

1. Giới thiệu đề tài.
2. Problem Statement.
3. Architecture.
4. Dataset.
5. Folder Structure.
6. Requirements.
7. Installation.
8. Dataset Preparation.
9. Configuration.
10. Run Pipeline.
11. Train.
12. Evaluate.
13. Predict Video.
14. Run Jupyter Notebook.
15. Run Tests.
16. Expected Output.
17. Limitations.
18. Future Work.

README phải có sơ đồ pipeline dạng Mermaid:

Video
→ Frame Sampling
→ CNN Feature Extraction
→ Feature Vector
→ SVM / Random Forest
→ Violence / Non-Violence

==================================================
16. CODE QUALITY
==================================================

Yêu cầu:

- Code Python sạch.
- Type hints.
- Docstring.
- Tên biến rõ ràng.
- Không viết code quá phức tạp.
- Không over-engineering.
- Có logging.
- Có exception handling.
- Có seed để đảm bảo reproducibility.
- Tương thích Windows + VS Code.
- Không hard-code đường dẫn.
- Dùng pathlib thay vì nối path bằng string nếu phù hợp.

Đặc biệt:

Project phải chạy được trên CPU.

Nếu TensorFlow phát hiện GPU thì có thể sử dụng GPU tự động.

==================================================
17. PHẠM VI 5 NGÀY
==================================================

Ưu tiên theo thứ tự:

PHASE 1:
Project skeleton
→ Environment
→ Dataset loader
→ Video preprocessing

PHASE 2:
Frame extraction
→ CNN feature extraction

PHASE 3:
SVM
→ Random Forest
→ Evaluation

PHASE 4:
Video-level prediction

PHASE 5:
Notebook
→ Tests
→ README
→ Demo

Không triển khai:

- Real-time CCTV.
- Web API.
- Angular frontend.
- Docker.
- Cloud deployment.
- Object detection.
- YOLO.
- CNN-LSTM.
- Custom CNN training.

Những phần này chỉ ghi trong Future Work.

==================================================
18. QUAN TRỌNG: CÁCH THỰC HIỆN
==================================================

Hãy thực hiện project theo từng phase và kiểm tra từng phase trước khi sang phase tiếp theo.

Bắt đầu bằng:

PHASE 1:
- Tạo folder structure.
- Tạo virtual environment instructions.
- Tạo requirements.txt.
- Tạo config.yaml.
- Tạo dataset loader.
- Tạo video loader.
- Tạo frame extractor.
- Tạo README cơ bản.
- Tạo unit tests cơ bản.

Sau khi hoàn thành PHASE 1, hãy kiểm tra rằng code import được và các test cơ bản chạy được.

Tiếp tục PHASE 2:
- CNN Feature Extractor.
- Feature extraction pipeline.
- Lưu features.

Tiếp tục PHASE 3:
- SVM.
- Random Forest.
- Evaluation.
- Model comparison.

Tiếp tục PHASE 4:
- Video prediction.
- Majority voting hoặc mean probability.
- CLI.

Tiếp tục PHASE 5:
- Hoàn thiện notebooks.
- Hoàn thiện README.
- Hoàn thiện tests.
- Tạo sample output.

==================================================
19. OUTPUT MONG MUỐN
==================================================

Hãy tạo toàn bộ source code cần thiết.

Mỗi file phải được tạo với nội dung hoàn chỉnh, có thể chạy được.

Không tạo pseudocode.

Không viết:

TODO
pass
"implement later"

trong các phần chức năng chính.

Nếu có vấn đề do dataset chưa được download, hãy tạo sample/mock data nhỏ để kiểm tra pipeline kỹ thuật.

Cuối cùng cung cấp:

1. Cây thư mục hoàn chỉnh.
2. Nội dung tất cả file Python chính.
3. requirements.txt.
4. config.yaml.
5. README.md.
6. Unit tests.
7. Hướng dẫn chạy từ đầu đến cuối.
8. Các lệnh VS Code Terminal cần chạy.
9. Quy trình chạy MVP nhanh nhất.
10. Các lỗi thường gặp và cách xử lý.

Hãy ưu tiên tạo project MVP chạy được trước, sau đó mới bổ sung các phần nâng cao.

Mục tiêu cuối cùng:

Tôi có thể mở project bằng VS Code, tạo virtual environment, cài requirements, đặt dataset vào data/raw/, chạy pipeline, train model, đánh giá model và dùng một video mới để nhận kết quả:

VIOLENCE hoặc NON-VIOLENCE

với Confidence Score.

Hãy bắt đầu triển khai PHASE 1 ngay.