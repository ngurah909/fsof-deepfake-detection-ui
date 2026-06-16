import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import TEMP_DIR


def _safe_filename(filename: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    return safe_name or "uploaded_video.mp4"


def save_uploaded_video(uploaded_file) -> str:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    file_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(file_bytes).hexdigest()[:12]
    safe_name = _safe_filename(uploaded_file.name)
    video_path = TEMP_DIR / f"{digest}_{safe_name}"
    video_path.write_bytes(file_bytes)
    return str(video_path)


def get_video_metadata(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video file.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_seconds = float(frame_count / fps) if fps > 0 else 0.0
    cap.release()

    return {
        "filename": Path(video_path).name,
        "fps": fps,
        "duration_seconds": duration_seconds,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "resolution": f"{width} x {height}" if width and height else "Unknown",
        "video_path": video_path,
    }


def get_frame_at_second(video_path: str, second: float) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return _fallback_frame("Unable to open video")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_index = int(round(max(second, 0.0) * fps))
    cap.release()
    return get_frame_at_index(video_path, frame_index)


def get_frame_at_index(video_path: str, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return _fallback_frame("Unable to open video")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    frame_index = min(max(int(frame_index), 0), max(frame_count - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        return _fallback_frame("Frame unavailable")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@dataclass
class VideoFrameCache:
    frames: list[np.ndarray]
    fps: float
    frame_count: int

    def frame_at_index(self, frame_index: int) -> np.ndarray:
        if not self.frames:
            return _fallback_frame("Frame cache unavailable")

        frame_index = min(max(int(frame_index), 0), max(self.frame_count - 1, 0))
        frame_index = min(frame_index, len(self.frames) - 1)
        return self.frames[frame_index]

    def frame_at_second(self, second: float) -> np.ndarray:
        fps = self.fps if self.fps > 0 else 30.0
        return self.frame_at_index(int(round(max(float(second), 0.0) * fps)))


def load_video_frame_cache(video_path: str, max_width: int = 960) -> VideoFrameCache:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return VideoFrameCache([_fallback_frame("Unable to open video")], 30.0, 1)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    expected_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        frame = _resize_for_cache(frame, max_width)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()

    if not frames:
        return VideoFrameCache([_fallback_frame("Frame unavailable")], fps, 1)

    frame_count = expected_frame_count if expected_frame_count > 0 else len(frames)
    return VideoFrameCache(frames, fps, frame_count)


def _resize_for_cache(frame: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame

    scale = max_width / frame.shape[1]
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)


def _fallback_frame(message: str) -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        message,
        (32, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return frame
