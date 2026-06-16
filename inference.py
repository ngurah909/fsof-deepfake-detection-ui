"""
Inference pipeline: video → probabilitas P_d per target (5 detektor biner).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fsof_extract import WINDOW_SIZE, build_feature_stack_from_video, make_windows
from models_config import MODELS

# Stride used when slicing the feature stack into windows.
# stride=1  → dense sliding (all possible windows, more robust P_d) — current default
# stride=68 → non-overlapping (original behavior, matches val/test regime in training)
# To revert: change the value below to WINDOW_SIZE (68).
INFERENCE_WINDOW_STRIDE: int = 1


def _check_models_exist(base_dir: str = ".") -> list[str]:
    missing = []
    for target, cfg in MODELS.items():
        path = Path(base_dir) / cfg["path"]
        if not path.exists():
            missing.append(f"{target}: {path}")
    return missing


def load_all_models(base_dir: str = ".") -> dict:
    """Load semua 5 model keras. Raise FileNotFoundError jika ada yang hilang."""
    import tensorflow as tf

    missing = _check_models_exist(base_dir)
    if missing:
        raise FileNotFoundError(
            "Model berikut tidak ditemukan:\n" + "\n".join(missing)
        )

    loaded = {}
    for target, cfg in MODELS.items():
        path = str(Path(base_dir) / cfg["path"])
        loaded[target] = tf.keras.models.load_model(path)
    return loaded


def predict_video(
    video_path: str,
    models: dict | None = None,
    fa=None,
    progress_callback=None,
    base_dir: str = ".",
) -> dict:
    """
    Jalankan 5 detektor biner pada satu video.

    Returns dict dengan struktur:
    {
        "n_frames": int,
        "n_valid": int,
        "n_windows": int,
        "predictions": {
            "Deepfakes": {"probability": float, "num_windows": int},
            ...
        },
        "error": str | None,   # "too_short" jika tidak ada window valid
    }
    """
    if models is None:
        models = load_all_models(base_dir)

    features, n_frames, n_valid, n_usable = build_feature_stack_from_video(
        video_path, fa=fa, progress_callback=progress_callback
    )

    windows = make_windows(features, stride=INFERENCE_WINDOW_STRIDE)
    n_windows = len(windows)

    if n_windows == 0:
        return {
            "n_frames": n_frames,
            "n_valid": n_valid,
            "n_usable": n_usable,
            "n_windows": 0,
            "predictions": {},
            "error": "too_short",
        }

    predictions = {}

    for target, cfg in MODELS.items():
        channels = cfg["channels"]
        model = models[target]
        window_probs = []

        for window in windows:
            # window: (68_landmarks, 68_time, 7_channels)
            # slice channels → (68, 68, C)
            w = window[:, :, channels]
            # transpose → (68_time, 68_landmarks, C) = model input shape
            w = np.transpose(w, (1, 0, 2)).astype(np.float32)
            w = w[np.newaxis, ...]  # (1, 68, 68, C)
            prob = float(model.predict(w, verbose=0)[0, 0])
            window_probs.append(prob)

        predictions[target] = {
            "probability": float(np.mean(window_probs)),
            "num_windows": n_windows,
        }

    return {
        "n_frames": n_frames,
        "n_valid": n_valid,
        "n_windows": n_windows,
        "predictions": predictions,
        "error": None,
    }
