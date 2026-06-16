"""
Persistent classification result history.
- Local: saved as results_history.json next to the app.
- HF Spaces: persisted to HuggingFace Dataset repo (SPACE_ID env var present).
Recap frames saved in temp/recap_frames/ (local) or /tmp/recap_frames/ (HF Spaces).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

ON_HF_SPACE = bool(os.environ.get("SPACE_ID"))
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_DATASET_REPO = "Bagus-Sutha/fsof-detection-history"

HISTORY_FILE = Path(__file__).resolve().parent / "results_history.json"
FRAMES_DIR = (
    Path("/tmp") / "recap_frames"
    if ON_HF_SPACE
    else Path(__file__).resolve().parent / "temp" / "recap_frames"
)

# In-memory cache for current session — stores frame paths which are ephemeral on HF Spaces
_session_cache: dict = {}


# ── HF Dataset backend ────────────────────────────────────────────────────────

def _hf_load() -> dict:
    try:
        import requests
        url = (
            f"https://huggingface.co/datasets/{HF_DATASET_REPO}"
            "/resolve/main/results_history.json"
        )
        r = requests.get(
            url,
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            timeout=10,
        )
        if r.status_code == 200:
            return r.json()
        return {}
    except Exception:
        return {}


def _hf_save(history: dict) -> None:
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOKEN)
        api.upload_file(
            path_or_fileobj=json.dumps(history, indent=2, ensure_ascii=False).encode("utf-8"),
            path_in_repo="results_history.json",
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            commit_message="update detection history",
        )
    except Exception:
        pass


# ── Public API ────────────────────────────────────────────────────────────────

def load_history() -> dict:
    if ON_HF_SPACE and HF_TOKEN:
        base = _hf_load()
        # Session cache overrides persistent store (has fresh frame paths for current session)
        base.update(_session_cache)
        return base
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_to_history(video_hash: str, filename: str, sensitivity: float, agg: dict) -> None:
    history = load_history()
    entry = {
        "filename": filename,
        "classified_at": datetime.now().isoformat(timespec="seconds"),
        "sensitivity": round(float(sensitivity), 3),
        "result": agg,
        "frame_paths": [],
    }
    history[video_hash] = entry

    if ON_HF_SPACE and HF_TOKEN:
        # Keep session cache in sync (frame_paths updated separately via update_history_frames)
        _session_cache[video_hash] = dict(entry)
        # Persist to HF Dataset without frame paths (they are ephemeral on HF Spaces)
        _hf_save(history)
    else:
        HISTORY_FILE.write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def update_history_frames(video_hash: str, frame_paths: list[str]) -> None:
    if ON_HF_SPACE:
        # Only update session cache — paths are ephemeral, not worth persisting to dataset
        if video_hash in _session_cache:
            _session_cache[video_hash]["frame_paths"] = frame_paths
        return
    history = load_history()
    if video_hash in history:
        history[video_hash]["frame_paths"] = frame_paths
        HISTORY_FILE.write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def get_from_history(video_hash: str) -> dict | None:
    return load_history().get(video_hash)


def delete_from_history(video_hash: str) -> None:
    _session_cache.pop(video_hash, None)
    history = load_history()
    if video_hash not in history:
        return

    if not ON_HF_SPACE:
        for fp in history[video_hash].get("frame_paths", []):
            try:
                Path(fp).unlink(missing_ok=True)
            except Exception:
                pass

    history.pop(video_hash)

    if ON_HF_SPACE and HF_TOKEN:
        _hf_save(history)
    else:
        HISTORY_FILE.write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def save_recap_frames(video_path: str, video_hash: str, fa=None, n_samples: int = 3) -> list[str]:
    """
    Extract n_samples frames from video, draw 68 landmarks if fa is provided,
    save as JPEG to FRAMES_DIR. Returns list of saved file paths.
    """
    import cv2

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total == 0:
        cap.release()
        return []

    saved = []
    for i in range(n_samples):
        frame_idx = int(total * (i + 1) / (n_samples + 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok:
            continue

        h, w = bgr.shape[:2]
        if w > 400:
            scale = 400 / w
            bgr = cv2.resize(bgr, (400, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if fa is not None:
            try:
                preds = fa.face_detector.detect_from_image(frame_rgb)
                if preds:
                    best = max(preds, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
                    bbox = [float(x) for x in best[:4]]
                    lms = fa.get_landmarks_from_image(frame_rgb, detected_faces=[bbox])
                    if lms:
                        for x, y in lms[0].astype(int):
                            cv2.circle(frame_rgb, (x, y), 2, (0, 230, 100), -1)
                        x1, y1, x2, y2 = (int(c) for c in bbox)
                        cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 180, 255), 2)
            except Exception:
                pass

        out_path = str(FRAMES_DIR / f"{video_hash}_{i}.jpg")
        cv2.imwrite(out_path, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        saved.append(out_path)

    cap.release()
    return saved
