"""
Persistent classification result history — saved as JSON next to the app.
Recap frames (with landmark overlay) saved in temp/recap_frames/.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

HISTORY_FILE = Path(__file__).resolve().parent / "results_history.json"
FRAMES_DIR   = Path(__file__).resolve().parent / "temp" / "recap_frames"


def load_history() -> dict:
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_to_history(video_hash: str, filename: str, sensitivity: float, agg: dict) -> None:
    history = load_history()
    history[video_hash] = {
        "filename": filename,
        "classified_at": datetime.now().isoformat(timespec="seconds"),
        "sensitivity": round(float(sensitivity), 3),
        "result": agg,
        "frame_paths": [],
    }
    HISTORY_FILE.write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_recap_frames(video_path: str, video_hash: str, fa=None, n_samples: int = 3) -> list[str]:
    """
    Ekstrak n_samples frame dari video, gambar 68 landmark (jika fa diberikan),
    simpan sebagai JPEG di temp/recap_frames/.
    Returns daftar path file yang berhasil disimpan.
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

        # Resize ke max 400px lebar agar file kecil
        h, w = bgr.shape[:2]
        if w > 400:
            scale = 400 / w
            bgr = cv2.resize(bgr, (400, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Gambar landmark jika face aligner tersedia
        if fa is not None:
            try:
                preds = fa.face_detector.detect_from_image(frame_rgb)
                if preds:
                    best = max(preds, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
                    bbox = [float(x) for x in best[:4]]
                    lms = fa.get_landmarks_from_image(frame_rgb, detected_faces=[bbox])
                    if lms:
                        # Gambar 68 titik landmark
                        for x, y in lms[0].astype(int):
                            cv2.circle(frame_rgb, (x, y), 2, (0, 230, 100), -1)
                        # Gambar bounding box wajah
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


def update_history_frames(video_hash: str, frame_paths: list[str]) -> None:
    history = load_history()
    if video_hash in history:
        history[video_hash]["frame_paths"] = frame_paths
        HISTORY_FILE.write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def get_from_history(video_hash: str) -> dict | None:
    return load_history().get(video_hash)


def delete_from_history(video_hash: str) -> None:
    history = load_history()
    if video_hash in history:
        # Hapus frame files jika ada
        for fp in history[video_hash].get("frame_paths", []):
            try:
                Path(fp).unlink(missing_ok=True)
            except Exception:
                pass
        history.pop(video_hash)
        HISTORY_FILE.write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
