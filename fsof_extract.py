"""
FSOF feature extraction pipeline — harus identik dengan training pipeline di notebook.
Fungsi-fungsi ini diekstrak langsung dari notebook training.
"""

import cv2
import numpy as np

CONF_THR = 0.937
STABILITY_THR = 0.12719306
WINDOW_SIZE = 68


# ==============================
# HELPER FUNCTIONS (dari notebook cell 62)
# ==============================

def minmax_scale_masked(data, feature_range=(-1, 1)):
    data_min = np.nanmin(data)
    data_max = np.nanmax(data)
    if data_max - data_min == 0:
        return np.zeros_like(data)
    norm = (data - data_min) / (data_max - data_min)
    min_r, max_r = feature_range
    return norm * (max_r - min_r) + min_r


def apply_face_scale_normalization(landmarks):
    left_eye = np.mean(landmarks[36:42], axis=0)
    right_eye = np.mean(landmarks[42:48], axis=0)
    iod = np.linalg.norm(left_eye - right_eye)
    if iod < 1e-6:
        return np.zeros_like(landmarks)
    centroid = np.mean(landmarks, axis=0)
    return (landmarks - centroid) / iod


# ==============================
# STABILITY SCORE (anchor-based, sesuai notebook)
# ==============================

def compute_stability_scores(landmarks: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Hitung stability score per frame relatif terhadap anchor frame pertama yang valid."""
    n_frames = len(landmarks)
    scores = np.full(n_frames, np.nan, dtype=np.float32)

    anchor_lm = None
    anchor_iod = None

    for i in range(n_frames):
        if valid_mask[i] == 0:
            continue

        curr = landmarks[i]

        if anchor_lm is None:
            anchor_lm = curr.copy()
            left_eye = np.mean(anchor_lm[36:42], axis=0)
            right_eye = np.mean(anchor_lm[42:48], axis=0)
            anchor_iod = float(np.linalg.norm(left_eye - right_eye))
            continue

        if anchor_iod is None or anchor_iod < 1e-6:
            continue

        dist = np.linalg.norm(anchor_lm - curr, axis=1)
        stability = 1.0 - float(np.mean(dist) / anchor_iod)

        if np.isfinite(stability):
            scores[i] = float(stability)

    return scores


# ==============================
# CORE FEATURE EXTRACTION (dari notebook cell 62)
# ==============================

def extract_features_per_video(
    raw_landmarks: np.ndarray,
    confidences: np.ndarray,
    stability_scores: np.ndarray,
    valid_mask: np.ndarray,
    stride: int = 1,
    conf_thr: float = CONF_THR,
    stability_thr: float = STABILITY_THR,
) -> np.ndarray | None:
    """Bangun feature stack (68, T-1, 7) dari array landmark per frame."""
    n_frames = len(raw_landmarks)

    if n_frames < stride + 1:
        return None

    features_stack = np.full((68, n_frames - 1, 7), np.nan, dtype=np.float32)
    prev_disp = None

    for t in range(n_frames - stride):
        t_next = t + stride

        frame_mask = (
            (valid_mask[t] > 0)
            and (valid_mask[t_next] > 0)
            and (confidences[t] >= conf_thr)
            and (confidences[t_next] >= conf_thr)
            and (stability_scores[t] >= stability_thr)
            and (stability_scores[t_next] >= stability_thr)
        )

        if not frame_mask:
            prev_disp = None
            continue

        lm_t = apply_face_scale_normalization(raw_landmarks[t])
        lm_next = apply_face_scale_normalization(raw_landmarks[t_next])

        disp = lm_next - lm_t
        U = disp[:, 0]
        V = disp[:, 1]
        mag = np.sqrt(U**2 + V**2 + 1e-8)
        angles = np.arctan2(V, U)
        O_cos = np.cos(angles)
        O_sin = np.sin(angles)

        if prev_disp is None:
            acc_U = np.zeros_like(U)
            acc_V = np.zeros_like(V)
        else:
            acc_U = disp[:, 0] - prev_disp[:, 0]
            acc_V = disp[:, 1] - prev_disp[:, 1]

        features_stack[:, t, :] = np.stack([U, V, mag, O_cos, O_sin, acc_U, acc_V], axis=-1)
        prev_disp = disp

    for c in range(7):
        channel = features_stack[:, :, c]
        if c == 2:
            features_stack[:, :, c] = minmax_scale_masked(channel, (0, 1))
        elif c in [0, 1, 5, 6]:
            features_stack[:, :, c] = minmax_scale_masked(channel, (-1, 1))
        else:
            features_stack[:, :, c] = channel

    return features_stack


# ==============================
# LANDMARK EXTRACTION DARI VIDEO
# ==============================

def _load_face_aligner(device: str = "cpu"):
    import face_alignment

    return face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        flip_input=False,
        device=device,
    )


def extract_landmarks_from_video(
    video_path: str,
    fa=None,
    progress_callback=None,
    device: str = "cpu",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Ekstrak 68 landmark per frame dari video.
    Mengembalikan (landmarks, confidences, valid_mask) atau (None, None, None).
    """
    if fa is None:
        fa = _load_face_aligner(device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Tidak bisa membuka video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    landmarks_list = []
    confidences_list = []
    valid_mask_list = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if progress_callback and total_frames > 0:
            progress_callback(frame_idx / total_frames)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            preds = fa.face_detector.detect_from_image(frame_rgb)
        except Exception:
            preds = None

        if not preds:
            landmarks_list.append(np.zeros((68, 2), dtype=np.float32))
            confidences_list.append(0.0)
            valid_mask_list.append(0)
            frame_idx += 1
            continue

        best_bbox, best_conf, max_area = None, 0.0, 0
        for pred in preds:
            x1, y1, x2, y2, score = pred
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                best_bbox = [float(x1), float(y1), float(x2), float(y2)]
                best_conf = float(score)

        if best_bbox is None or best_conf < 0.5:
            landmarks_list.append(np.zeros((68, 2), dtype=np.float32))
            confidences_list.append(best_conf or 0.0)
            valid_mask_list.append(0)
            frame_idx += 1
            continue

        try:
            lm_set = fa.get_landmarks_from_image(frame_rgb, detected_faces=[best_bbox])
        except Exception:
            lm_set = None

        if not lm_set:
            landmarks_list.append(np.zeros((68, 2), dtype=np.float32))
            confidences_list.append(best_conf)
            valid_mask_list.append(0)
            frame_idx += 1
            continue

        pts = np.array(lm_set[0], dtype=np.float32)
        landmarks_list.append(pts)
        confidences_list.append(best_conf)
        valid_mask_list.append(1)
        frame_idx += 1

    cap.release()

    if not landmarks_list:
        return None, None, None

    return (
        np.array(landmarks_list, dtype=np.float32),
        np.array(confidences_list, dtype=np.float32),
        np.array(valid_mask_list, dtype=np.uint8),
    )


# ==============================
# FULL PIPELINE: VIDEO → FEATURE STACK
# ==============================

def build_feature_stack_from_video(
    video_path: str,
    fa=None,
    progress_callback=None,
    device: str = "cpu",
) -> tuple[np.ndarray | None, int, int, int]:
    """
    Pipeline lengkap: video → feature stack (68, T-1, 7).
    Returns (features, n_frames, n_valid, n_usable).
    n_usable = time steps that passed both confidence and stability filters (no NaN).
    """
    landmarks, confidences, valid_mask = extract_landmarks_from_video(
        video_path, fa=fa, progress_callback=progress_callback, device=device
    )

    if landmarks is None:
        return None, 0, 0, 0

    n_frames = len(landmarks)
    n_valid = int(np.sum(valid_mask))

    stability_scores = compute_stability_scores(landmarks, valid_mask)
    stability_safe = np.where(np.isnan(stability_scores), 0.0, stability_scores)

    features = extract_features_per_video(landmarks, confidences, stability_safe, valid_mask)

    if features is not None:
        # Count time steps where every landmark and channel is non-NaN
        n_usable = int(np.sum(~np.isnan(features).any(axis=(0, 2))))
    else:
        n_usable = 0

    return features, n_frames, n_valid, n_usable


# ==============================
# WINDOWING
# ==============================

def make_windows(
    features: np.ndarray | None,
    window_size: int = WINDOW_SIZE,
    stride: int | None = None,
) -> list[np.ndarray]:
    """
    Slice feature stack into windows of shape (68, window_size, 7).
    stride=None → stride=window_size (non-overlapping, original behavior).
    Only windows with no NaN values are included.
    """
    if features is None:
        return []

    if stride is None:
        stride = window_size

    T = features.shape[1]
    windows = []

    for start in range(0, T - window_size + 1, stride):
        window = features[:, start : start + window_size, :]
        if not np.isnan(window).any():
            windows.append(window)

    return windows
