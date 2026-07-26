import argparse
from pathlib import Path
import logging

from src.config import load_config
from src.data.dataset import DatasetScanner
from src.preprocessing.frame_extractor import FrameExtractor
from src.pipeline.extract_features import build_default_feature_pipeline, extract_features_for_splits
from src.pipeline.train import train_models_from_features, evaluate_models_from_features
from src.pipeline.predict import predict_video_from_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def cmd_explore(args):
    cfg = load_config(args.config)
    ds = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"]) 
    scans = ds.scan()
    for split in ["train", "test"]:
        items = scans.get(split, [])
        logger.info("%s: %d videos", split, len(items))
        counts = {}
        for _, label in items:
            counts[label] = counts.get(label, 0) + 1
        for label, c in counts.items():
            logger.info("  %s: %d", label, c)


def cmd_extract_frames(args):
    cfg = load_config(args.config)
    ff = FrameExtractor(num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224), save_dir=args.out_dir)
    ds = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"]) 
    scans = ds.scan()
    # default extracts from train only
    items = scans.get(args.split, [])
    out_base = Path(args.out_dir) if args.out_dir else Path("data/frames")
    out_base.mkdir(parents=True, exist_ok=True)
    for video_path, label in items:
        label_dir = out_base / label
        label_dir.mkdir(parents=True, exist_ok=True)
        try:
            fe = FrameExtractor(num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224), save_dir=label_dir)
            fe.sample_frames(video_path)
        except Exception as e:
            logger.exception("Error processing %s: %s", video_path, e)


def cmd_extract_features(args):
    cfg = load_config(args.config)
    pipeline = build_default_feature_pipeline(cfg, output_dir=args.output_dir, use_fake_backend=False)
    try:
        outputs = extract_features_for_splits(pipeline, split=args.split)
    except RuntimeError as exc:
        logger.error("Feature extraction requires TensorFlow: %s", exc)
        raise SystemExit(1) from exc
    for output in outputs:
        logger.info("Saved features: %s", output)


def cmd_train(args):
    cfg = load_config(args.config)
    feature_dir = Path(args.feature_dir or cfg.feature_extraction.get("output_dir", "data/features"))
    train_features = feature_dir / args.train_file
    test_features = feature_dir / args.test_file
    output_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_models_from_features(train_features=train_features, test_features=test_features, model_dir=output_dir)


def cmd_evaluate(args):
    cfg = load_config(args.config)
    feature_dir = Path(args.feature_dir or cfg.feature_extraction.get("output_dir", "data/features"))
    train_features = feature_dir / args.train_file
    test_features = feature_dir / args.test_file
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    evaluate_models_from_features(
        train_features=train_features,
        test_features=test_features,
        model_dir=model_dir,
        results_dir=results_dir,
    )


def cmd_predict(args):
    cfg = load_config(args.config)
    result = predict_video_from_config(
        cfg=cfg,
        video_path=args.video,
        model_name=args.model,
        model_dir=args.model_dir,
    )
    logger.info("Video: %s", result.video_path)
    logger.info("Prediction: %s", result.predicted_label)
    logger.info("Confidence: %.2f%%", result.confidence * 100.0)


def build_parser():
    p = argparse.ArgumentParser(description="Violence detection CLI (phase1)")
    p.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    sub = p.add_subparsers(dest="cmd")
    sub.required = True

    sub.add_parser("explore", help="Explore dataset")

    ext = sub.add_parser("extract-frames", help="Extract frames from videos")
    ext.add_argument("--out-dir", default="data/frames", help="Output folder for frames")
    ext.add_argument("--split", default="train", choices=["train","test"], help="Which split to process")

    feat = sub.add_parser("extract-features", help="Extract CNN features from videos")
    feat.add_argument("--split", default="all", choices=["train", "test", "all"], help="Which split to process")
    feat.add_argument("--output-dir", default="data/features", help="Output directory for feature files")

    train = sub.add_parser("train", help="Train SVM and Random Forest models")
    train.add_argument("--feature-dir", default="data/features", help="Directory containing feature files")
    train.add_argument("--train-file", default="train_features.pkl", help="Training feature file")
    train.add_argument("--test-file", default="test_features.pkl", help="Test feature file")
    train.add_argument("--model-dir", default="models", help="Directory to save trained models")

    evaluate = sub.add_parser("evaluate", help="Evaluate trained models")
    evaluate.add_argument("--feature-dir", default="data/features", help="Directory containing feature files")
    evaluate.add_argument("--train-file", default="train_features.pkl", help="Training feature file")
    evaluate.add_argument("--test-file", default="test_features.pkl", help="Test feature file")
    evaluate.add_argument("--model-dir", default="models", help="Directory containing trained models")
    evaluate.add_argument("--results-dir", default="results/metrics", help="Directory to save evaluation outputs")

    predict = sub.add_parser("predict", help="Predict violence for a single video")
    predict.add_argument("--video", required=True, help="Path to the input video")
    predict.add_argument("--model", default="svm", choices=["svm", "random_forest"], help="Which trained model to use")
    predict.add_argument("--model-dir", default="models", help="Directory containing trained models")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "explore":
        cmd_explore(args)
    elif args.cmd == "extract-frames":
        cmd_extract_frames(args)
    elif args.cmd == "extract-features":
        cmd_extract_features(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)
    elif args.cmd == "predict":
        cmd_predict(args)


if __name__ == "__main__":
    main()
