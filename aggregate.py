"""
Logika agregasi 5 detektor biner → verdict REAL / MANIPULATED.
Sesuai handoff brief Bagian 5.
"""

from __future__ import annotations

from models_config import MODELS


def aggregate_predictions(
    inference_result: dict,
    sensitivity_buffer: float = 0.0,
) -> dict:
    """
    Terapkan logika agregasi dari 5 detektor biner.

    sensitivity_buffer (b):
      b > 0, mode ketat : MANIPULATED jika margin_d >= +b  (kurangi false positive)
      b = 0, default    : MANIPULATED jika margin_d >= 0
      b > 0, mode longgar tidak langsung didukung di sini; UI menggunakan tanda negatif
             saat memanggil fungsi ini dengan b negatif untuk mode longgar.

    Returns dict dengan:
      verdict, confidence_pct, top_manipulation_type, margins, probabilities, thresholds,
      n_windows, n_frames, n_valid, error
    """
    predictions = inference_result.get("predictions", {})

    if not predictions:
        return {
            "verdict": "UNKNOWN",
            "confidence_pct": 0.0,
            "top_manipulation_type": None,
            "margins": {},
            "probabilities": {},
            "thresholds": {t: MODELS[t]["threshold"] for t in MODELS},
            "n_windows": inference_result.get("n_windows", 0),
            "n_frames": inference_result.get("n_frames", 0),
            "n_valid": inference_result.get("n_valid", 0),
            "error": inference_result.get("error", "no_predictions"),
        }

    margins = {
        target: pred["probability"] - MODELS[target]["threshold"]
        for target, pred in predictions.items()
    }

    verdict = (
        "MANIPULATED"
        if any(m >= sensitivity_buffer for m in margins.values())
        else "REAL"
    )

    top_type = max(predictions, key=lambda t: predictions[t]["probability"])

    if verdict == "MANIPULATED":
        active_margins = [m for m in margins.values() if m >= sensitivity_buffer]
        max_margin = max(active_margins) if active_margins else 0.0
        # margin=0 → 50%, margin=1 → 100%
        confidence_pct = min(50.0 + max_margin * 50.0, 100.0)
    else:
        # Seberapa jauh semua P_d di bawah threshold
        min_gap = min(
            MODELS[t]["threshold"] - predictions[t]["probability"]
            for t in predictions
        )
        confidence_pct = min(50.0 + min_gap * 50.0, 100.0)

    return {
        "verdict": verdict,
        "confidence_pct": float(max(0.0, min(100.0, confidence_pct))),
        "top_manipulation_type": top_type,
        "margins": {t: float(m) for t, m in margins.items()},
        "probabilities": {t: float(predictions[t]["probability"]) for t in predictions},
        "thresholds": {t: float(MODELS[t]["threshold"]) for t in MODELS},
        "n_windows": inference_result.get("n_windows", 0),
        "n_frames": inference_result.get("n_frames", 0),
        "n_valid": inference_result.get("n_valid", 0),
        "error": None,
    }
