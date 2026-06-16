import hashlib

import numpy as np
import pandas as pd

from src.schemas import TIER_2_LABELS, TIER_3_LABELS


def _stable_seed(video_metadata: dict) -> int:
    seed_text = "|".join(
        str(video_metadata.get(key, ""))
        for key in ("duration_seconds", "frame_count", "width", "height")
    )
    return int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)


def _smooth_noise(rng: np.random.Generator, size: int, scale: float) -> np.ndarray:
    noise = rng.normal(0.0, scale, size)
    window = min(size, max(3, size // 20))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return noise
    kernel = np.ones(window) / window
    return np.convolve(noise, kernel, mode="same")


def _gaussian(time_norm: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((time_norm - center) / width) ** 2)


def _softmax(logits: np.ndarray) -> np.ndarray:
    stable_logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(stable_logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def _tier1_decision(manipulated_probability: float) -> str:
    if manipulated_probability >= 0.60:
        return "MANIPULATED"
    if manipulated_probability <= 0.40:
        return "REAL"
    return "UNCERTAIN"


def generate_mock_frame_df(video_metadata: dict, threshold: float) -> pd.DataFrame:
    fps = float(video_metadata.get("fps") or 30.0)
    frame_count = int(video_metadata.get("frame_count") or 0)
    duration = float(video_metadata.get("duration_seconds") or 0.0)
    frame_stride = max(1, int(video_metadata.get("frame_stride") or 1))

    if frame_count <= 0:
        frame_count = max(1, int(round(max(duration, 1.0) * fps)))
    if duration <= 0:
        duration = frame_count / fps if fps > 0 else 1.0

    frame_indices = np.arange(0, frame_count, frame_stride, dtype=int)
    if frame_indices.size == 0:
        frame_indices = np.array([0], dtype=int)

    timestamps = frame_indices / fps
    time_norm = np.clip(timestamps / max(duration, 1e-6), 0.0, 1.0)
    rng = np.random.default_rng(_stable_seed(video_metadata))
    row_count = len(frame_indices)

    tier1_manipulated = (
        0.13
        + 0.05 * np.sin(2 * np.pi * time_norm * 1.4)
        + 0.10 * np.sin(2 * np.pi * time_norm * 3.1 + 0.6)
        + 0.50 * _gaussian(time_norm, 0.28, 0.055)
        + 0.58 * _gaussian(time_norm, 0.61, 0.070)
        + 0.43 * _gaussian(time_norm, 0.82, 0.045)
        + _smooth_noise(rng, row_count, 0.035)
    )
    tier1_manipulated = np.clip(tier1_manipulated, 0.02, 0.98)
    tier1_real = 1.0 - tier1_manipulated

    tier2_logits = np.column_stack(
        [
            1.25
            + 0.30 * np.cos(2 * np.pi * time_norm * 1.1)
            + _smooth_noise(rng, row_count, 0.05),
            0.90
            + 0.78 * _gaussian(time_norm, 0.35, 0.10)
            + 0.42 * _gaussian(time_norm, 0.74, 0.09)
            + _smooth_noise(rng, row_count, 0.06),
            0.82
            + 0.62 * _gaussian(time_norm, 0.55, 0.13)
            + 0.20 * np.sin(2 * np.pi * time_norm * 2.3)
            + _smooth_noise(rng, row_count, 0.06),
        ]
    )
    tier2_probs = _softmax(tier2_logits)
    tier2_prediction = [TIER_2_LABELS[index] for index in tier2_probs.argmax(axis=1)]

    tier3_logits = np.column_stack(
        [
            1.05
            + 0.22 * np.cos(2 * np.pi * time_norm * 1.0)
            + _smooth_noise(rng, row_count, 0.05),
            0.82
            + 0.72 * _gaussian(time_norm, 0.25, 0.075)
            + _smooth_noise(rng, row_count, 0.06),
            0.78
            + 0.60 * _gaussian(time_norm, 0.45, 0.095)
            + _smooth_noise(rng, row_count, 0.06),
            0.70
            + 0.55 * _gaussian(time_norm, 0.64, 0.070)
            + _smooth_noise(rng, row_count, 0.06),
            0.76
            + 0.48 * _gaussian(time_norm, 0.78, 0.085)
            + _smooth_noise(rng, row_count, 0.06),
            0.74
            + 0.45 * _gaussian(time_norm, 0.88, 0.055)
            + 0.16 * np.sin(2 * np.pi * time_norm * 2.0 + 1.2)
            + _smooth_noise(rng, row_count, 0.06),
        ]
    )
    tier3_probs = _softmax(tier3_logits)
    tier3_prediction = [TIER_3_LABELS[index] for index in tier3_probs.argmax(axis=1)]

    frame_df = pd.DataFrame(
        {
            "frame_index": frame_indices,
            "timestamp_seconds": timestamps,
            "tier1_real_probability": tier1_real,
            "tier1_manipulated_probability": tier1_manipulated,
            "tier1_prediction": [
                _tier1_decision(probability) for probability in tier1_manipulated
            ],
            "tier2_real_probability": tier2_probs[:, 0],
            "tier2_deep_learning_probability": tier2_probs[:, 1],
            "tier2_graphics_probability": tier2_probs[:, 2],
            "tier2_prediction": tier2_prediction,
            "tier3_original_probability": tier3_probs[:, 0],
            "tier3_deepfakes_probability": tier3_probs[:, 1],
            "tier3_face2face_probability": tier3_probs[:, 2],
            "tier3_faceshifter_probability": tier3_probs[:, 3],
            "tier3_faceswap_probability": tier3_probs[:, 4],
            "tier3_neuraltextures_probability": tier3_probs[:, 5],
            "tier3_prediction": tier3_prediction,
        }
    )
    frame_df["is_suspicious"] = (
        frame_df["tier1_manipulated_probability"] >= float(threshold)
    )
    return frame_df


def run_mock_inference(video_metadata: dict, threshold: float) -> dict:
    frame_df = generate_mock_frame_df(video_metadata, threshold)
    suspicious_index = frame_df["tier1_manipulated_probability"].idxmax()
    manipulation_confidence = float(
        frame_df.loc[suspicious_index, "tier1_manipulated_probability"]
    )

    video_summary = {
        "final_prediction": _tier1_decision(manipulation_confidence),
        "manipulation_confidence": manipulation_confidence,
        "fake_frame_ratio": float(frame_df["is_suspicious"].mean()),
        "most_suspicious_timestamp": float(
            frame_df.loc[suspicious_index, "timestamp_seconds"]
        ),
    }
    return {"video_summary": video_summary, "frame_df": frame_df}


def run_real_inference(
    video_path: str,
    model_paths: dict,
    threshold: float,
    window_size: int,
    frame_stride: int,
) -> dict:
    # Real model inference must return the same frame_df and video_summary schema used by the UI.
    raise NotImplementedError("Real model mode is disabled in this UI prototype.")
