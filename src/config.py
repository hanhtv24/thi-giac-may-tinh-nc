from pathlib import Path
import yaml
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class Config:
    dataset: Dict[str, Any]
    preprocessing: Dict[str, Any]
    cnn: Dict[str, Any]
    feature_extraction: Dict[str, Any]
    model: Dict[str, Any]


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf8") as f:
        data = yaml.safe_load(f)
    return Config(
        dataset=data.get("dataset", {}),
        preprocessing=data.get("preprocessing", {}),
        cnn=data.get("cnn", {}),
        feature_extraction=data.get("feature_extraction", {}),
        model=data.get("model", {}),
    )


__all__ = ["Config", "load_config"]
