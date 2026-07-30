"""Fine-tune a modern 3D-CNN video architecture (R(2+1)D-18 or R3D-18,
pretrained on Kinetics-400) directly on RWF-2000, end-to-end - unlike the
rest of this project's pipeline, which keeps a 2D-CNN backbone frozen.

This is the "cận SOTA" reference model in Chapter 4 / Bảng 4.1, placed next
to the 87.25% Flow Gated Network baseline. Uses PyTorch + torchvision
because pretrained Kinetics-400 video weights ship there, not in
TensorFlow/Keras (which is used for the rest of this project's CNN feature
extraction path). PyTorch is therefore an OPTIONAL, isolated dependency
only needed to run this specific script - never required to run the rest
of the pipeline or the test suite (see ``_import_torch`` below and how it
mirrors ``src/models/temporal_head.py``'s TensorFlow guard).

Usage (see docs/EXPERIMENTS_RUNBOOK.md for the full recipe, e.g. on Colab):
    python -c "
    from src.config import load_config
    from src.pipeline.finetune_video_model import run_finetuning
    cfg = load_config('configs/config.yaml')
    run_finetuning(cfg, epochs=10, batch_size=8, output_path='models/r2plus1d_finetuned.pt')
    "
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from src.data.dataset import DatasetScanner
from src.preprocessing.frame_extractor import FrameExtractor


def _import_torch():
    try:
        import torch
        import torchvision
    except ImportError as exc:  # pragma: no cover - exercised only without PyTorch
        raise RuntimeError(
            "PyTorch + torchvision are required to fine-tune a video model. "
            "Install them separately from the rest of the requirements: "
            "pip install torch torchvision"
        ) from exc
    return torch, torchvision


LABEL_TO_INT = {"Fight": 1, "NonFight": 0}

# Kinetics-400 normalization stats used by torchvision's pretrained video models.
KINETICS_MEAN = [0.43216, 0.394666, 0.37645]
KINETICS_STD = [0.22803, 0.22145, 0.216989]


def build_video_clip_dataset(
    items: Iterable[tuple],
    frame_extractor: FrameExtractor,
):
    """Build a ``torch.utils.data.Dataset`` yielding ``(clip_tensor, label)``.

    ``clip_tensor`` has shape ``(C, T, H, W)`` as expected by
    ``torchvision.models.video`` architectures (channels-first, then time).
    """

    torch, _ = _import_torch()
    from torch.utils.data import Dataset

    class VideoClipDataset(Dataset):
        def __init__(self, items, frame_extractor):
            self.items = list(items)
            self.frame_extractor = frame_extractor
            self.mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
            self.std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            video_path, label = self.items[idx]
            frames = self.frame_extractor.sample_frames(video_path)
            clip = np.stack(frames).astype(np.float32) / 255.0  # (T, H, W, 3)
            clip = torch.from_numpy(clip).permute(3, 0, 1, 2)  # (3, T, H, W)
            clip = (clip - self.mean) / self.std
            return clip, LABEL_TO_INT[label]

    return VideoClipDataset(items, frame_extractor)


def build_r2plus1d_model(num_classes: int = 2, pretrained: bool = True):
    """R(2+1)D-18 pretrained on Kinetics-400, with the final FC layer
    replaced for binary Violence/Non-Violence classification."""

    torch, torchvision = _import_torch()
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def train_video_model(model, train_loader, val_loader, epochs: int = 10, lr: float = 1e-4, device: str | None = None):
    """Fine-tune the full network end-to-end with cross-entropy loss and
    Adam, tracking validation accuracy for early-stopping-style model
    selection (best checkpoint kept in memory and returned)."""

    torch, _ = _import_torch()
    import copy

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        for clips, labels in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(clips)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for clips, labels in val_loader:
                clips, labels = clips.to(device), labels.to(device)
                preds = model(clips).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / max(total, 1)
        print(f"epoch {epoch + 1}/{epochs} - val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, best_val_acc


def evaluate_video_model(model, loader, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_prob_violence)`` for downstream use with
    ``src.evaluation.metrics.evaluate_binary_classifier``-style functions."""

    torch, _ = _import_torch()
    import torch.nn.functional as F

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    all_labels, all_probs = [], []
    with torch.no_grad():
        for clips, labels in loader:
            clips = clips.to(device)
            probs = F.softmax(model(clips), dim=1)[:, 1]
            all_labels.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    return np.asarray(all_labels), np.asarray(all_probs)


def run_finetuning(
    cfg,
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-4,
    output_path: str | Path = "models/r2plus1d_finetuned.pt",
) -> Path:
    """End-to-end convenience wrapper: scan dataset, build loaders, fine-tune,
    save the best checkpoint. See module docstring for usage."""

    torch, _ = _import_torch()
    from torch.utils.data import DataLoader

    from src.data.dataset import split_train_val

    scanner = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    scans = scanner.scan()
    train_items, val_items = split_train_val(scans["train"], val_ratio=0.2, seed=42)

    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 112)
    )
    train_ds = build_video_clip_dataset(train_items, frame_extractor)
    val_ds = build_video_clip_dataset(val_items, frame_extractor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_r2plus1d_model(num_classes=2, pretrained=True)
    model, best_val_acc = train_video_model(model, train_loader, val_loader, epochs=epochs, lr=lr)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    print(f"Saved fine-tuned model to {output} (best val_acc={best_val_acc:.4f})")
    return output


__all__ = [
    "build_video_clip_dataset",
    "build_r2plus1d_model",
    "train_video_model",
    "evaluate_video_model",
    "run_finetuning",
]
