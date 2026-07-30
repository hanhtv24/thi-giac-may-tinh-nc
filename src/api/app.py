"""FastAPI wrapper around the video prediction pipeline.

Run:
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000

Example:
    curl -F "file=@sample.mp4" http://localhost:8000/predict?model=svm
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from src.config import load_config
from src.pipeline.predict import predict_video_from_config

app = FastAPI(
    title="Violence Detection API",
    description="Upload a video clip, get a Violence / Non-Violence prediction with confidence.",
    version="1.0.0",
)

CONFIG_PATH = "configs/config.yaml"
MODEL_DIR = "models"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Query(default="svm", pattern="^(svm|random_forest)$"),
) -> JSONResponse:
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        video_path = tmp.name

    try:
        cfg = load_config(CONFIG_PATH)
        result = predict_video_from_config(cfg, video_path, model_name=model, model_dir=MODEL_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Trained models not found: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"CNN backend unavailable: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not process video: {exc}") from exc
    finally:
        Path(video_path).unlink(missing_ok=True)

    return JSONResponse(
        {
            "video_filename": file.filename,
            "predicted_label": result.predicted_label,
            "confidence": result.confidence,
            "video_probability": result.video_probability,
            "frame_probabilities": result.frame_probabilities,
            "model_name": result.model_name,
        }
    )
