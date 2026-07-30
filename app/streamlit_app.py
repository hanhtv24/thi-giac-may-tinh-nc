"""Streamlit demo UI for the Violence Detection pipeline.

Run:
    streamlit run app/streamlit_app.py

Upload a video, get: predicted label, confidence, a per-frame "violence
score" chart (qualitative-only, see docstring in src/pipeline/predict.py),
and a strip of the sampled frames.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.config import load_config
from src.pipeline.predict import predict_video_from_config
from src.preprocessing.frame_extractor import FrameExtractor

st.set_page_config(page_title="Violence Detection Demo", page_icon="🎬", layout="centered")

st.title("🎬 Violence Detection Demo")
st.caption(
    "Upload a short video clip. The model samples frames, extracts CNN features, "
    "and predicts Violence / Non-Violence with a confidence score."
)

with st.sidebar:
    st.header("Settings")
    config_path = st.text_input("Config file", value="configs/config.yaml")
    model_name = st.selectbox("Model", options=["svm", "random_forest"], index=0)
    model_dir = st.text_input("Model directory", value="models")
    st.markdown("---")
    st.markdown(
        "**Note:** frame-level scores in the chart below are shown for "
        "qualitative inspection only. The final label/confidence come from "
        "the video-level (mean-pooled) prediction, matching how the model "
        "was trained - see `src/pipeline/predict.py`."
    )

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
        tmp.write(uploaded_file.read())
        video_path = tmp.name

    st.video(uploaded_file)

    try:
        with st.spinner("Sampling frames and running the model..."):
            cfg = load_config(config_path)
            result = predict_video_from_config(cfg, video_path, model_name=model_name, model_dir=model_dir)

        label_color = "red" if result.predicted_label == "Violence" else "green"
        st.markdown(f"## Prediction: :{label_color}[{result.predicted_label.upper()}]")
        st.metric("Confidence", f"{result.confidence * 100:.2f}%")
        st.metric("Model", result.model_name)

        st.subheader("Frame-level violence score (qualitative)")
        st.line_chart(result.frame_probabilities)

        st.subheader("Sampled frames")
        frame_extractor = FrameExtractor(
            num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224)
        )
        frames = frame_extractor.sample_frames(video_path)
        cols = st.columns(min(8, len(frames)))
        for i, frame in enumerate(frames[:8]):
            cols[i % len(cols)].image(frame, use_container_width=True)

    except FileNotFoundError as exc:
        st.error(
            f"Could not find trained models in `{model_dir}`. "
            f"Run `python main.py train` first. Details: {exc}"
        )
    except RuntimeError as exc:
        st.error(
            "TensorFlow is required for CNN feature extraction. "
            f"Install it (`pip install tensorflow`) in Python 3.11/3.12. Details: {exc}"
        )
    except Exception as exc:  # noqa: BLE001 - surface any other error to the demo UI
        st.error(f"Prediction failed: {exc}")
    finally:
        Path(video_path).unlink(missing_ok=True)
else:
    st.info("Upload a video to get a prediction.")
