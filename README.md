# Violence Detection in Videos Using CNN-based Feature Extraction and Machine Learning

Project MVP for a Data Mining course topic: detect violence in videos using pretrained CNN feature extraction and classic machine learning.

This repository is designed to be simple to run in VS Code on CPU, easy to present, and easy to extend.

## Problem Statement

Classify a video into two classes:

- Violence
- Non-Violence

Workflow:

```mermaid
flowchart LR
		A[Video] --> B[Frame Sampling]
		B --> C[CNN Feature Extraction]
		C --> D[Feature Vector]
		D --> E[SVM / Random Forest]
		E --> F[Violence / Non-Violence]
```

## Architecture

The project is split into small modules:

- `src/data/` for dataset scanning and video metadata
- `src/preprocessing/` for frame sampling and resizing
- `src/features/` for pretrained CNN feature extraction
- `src/models/` for SVM and Random Forest builders
- `src/evaluation/` for metrics and model comparison
- `src/pipeline/` for feature extraction, training, and prediction
- `main.py` for the CLI entry point
- `notebooks/` for step-by-step exploration and demo

## Dataset

Recommended dataset: RWF-2000 or a similar violence/non-violence video dataset.

Expected local structure:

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

If your dataset folders differ, update `configs/config.yaml` instead of hard-coding paths.

## Folder Structure

```text
violence-detection/
├── data/
├── models/
├── notebooks/
├── results/
├── scripts/
├── src/
├── tests/
├── configs/
├── main.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11 or 3.12 recommended for TensorFlow/Keras
- VS Code
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow/Keras
- tqdm
- joblib
- PyYAML
- Jupyter
- pytest

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you want real CNN feature extraction, install TensorFlow in Python 3.11 or 3.12. The current test suite uses a fake backend so the repo still validates even when TensorFlow is missing.

## Dataset Preparation

1. Download RWF-2000 or a comparable dataset.
2. Place videos into `data/raw/train/` and `data/raw/test/`.
3. Keep class folders like `Fight` and `NonFight`.
4. Run dataset exploration to verify the structure.

## Configuration

Edit `configs/config.yaml` to control paths and preprocessing:

```yaml
dataset:
	train_dir: data/raw/train
	test_dir: data/raw/test

preprocessing:
	num_frames: 16
	image_size: 224

cnn:
	model_name: MobileNetV2
	weights: imagenet
	input_size: 224

feature_extraction:
	output_dir: data/features
	save_format: pkl
	split: all

model:
	test_size: 0.2
	random_state: 42
```

## Run Pipeline

### 1. Explore dataset

```bash
python main.py explore
```

### 2. Extract frames

```bash
python main.py extract-frames --split train
```

### 3. Extract CNN features

```bash
python main.py extract-features --split all
```

### 4. Train models

```bash
python main.py train
```

### 5. Evaluate models

```bash
python main.py evaluate
```

### 6. Predict a video

```bash
python main.py predict --video path/to/video.mp4
```

## CLI Commands

- `explore` prints the number of videos in each split
- `extract-frames` samples frames from videos
- `extract-features` saves CNN features to `data/features/`
- `train` saves `svm_pipeline.joblib` and `random_forest.joblib`
- `evaluate` writes metrics and comparison outputs
- `predict` returns the final video label and confidence score

## Notebooks

- `notebooks/01_data_exploration.ipynb`
- `notebooks/02_video_preprocessing.ipynb`
- `notebooks/03_feature_extraction.ipynb`
- `notebooks/04_model_training.ipynb`
- `notebooks/05_evaluation_and_demo.ipynb`
- `notebooks/06_continue_workflow.ipynb`

The notebooks call modules from `src/` and are meant to be run step by step.

## Scripts

- `scripts/prepare_dataset.py`
- `scripts/extract_frames.py`
- `scripts/extract_features.py`
- `scripts/train_models.py`
- `scripts/predict_video.py`

These are thin wrappers around the main CLI so you can use whichever entry point is more convenient.

## Tests

Run the test suite with:

```bash
python -m pytest -q
```

Current tests cover:

- dataset scanning
- video metadata reading
- frame sampling
- CNN feature extraction with a fake backend
- model training and evaluation
- video-level prediction

## Expected Outputs

After a successful run, you should see:

- `data/frames/` containing sampled frames if frame extraction is enabled
- `data/features/train_features.pkl` and `data/features/test_features.pkl`
- `models/svm_pipeline.joblib`
- `models/random_forest.joblib`
- `results/metrics/model_comparison.csv`
- `results/metrics/*_classification_report.txt`
- `results/metrics/*_confusion_matrix.*`
- `results/predictions/sample_prediction.json`

Example prediction format:

```json
{
	"video_path": "examples/sample_video.mp4",
	"predicted_label": "Violence",
	"confidence": 0.8425,
	"frame_probabilities": [0.82, 0.76, 0.91, 0.88],
	"model_name": "svm"
}
```

## Quick MVP Path

If you want the fastest path to a working demo:

1. Put a small dataset into `data/raw/train/` and `data/raw/test/`.
2. Run `python main.py explore`.
3. Run `python main.py extract-features --split all`.
4. Run `python main.py train`.
5. Run `python main.py evaluate`.
6. Run `python main.py predict --video path/to/video.mp4`.

## Limitations

- Real CNN extraction requires TensorFlow/Keras.
- The current MVP uses pretrained CNNs only for feature extraction.
- This repository does not include real-time CCTV, web API, Docker, or YOLO.
- Dataset quality and split balance will strongly affect the final score.

## Future Work

- Add ResNet50 as a selectable CNN backbone in the CLI.
- Add more evaluation plots and ROC curves.
- Add stronger video aggregation strategies.
- Add a simple UI or API only if needed for future presentation.

## Common Issues

- If `cv2` is missing, reinstall dependencies in `.venv`.
- If TensorFlow is missing, use Python 3.11 or 3.12 and reinstall requirements.
- If dataset folders are empty, `explore` will still run but show zero videos.
- If model files are missing, run `train` before `evaluate` or `predict`.
