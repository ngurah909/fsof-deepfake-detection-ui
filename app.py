import html
import os
import warnings
from pathlib import Path

from history import (delete_from_history, get_from_history, load_history,
                     save_recap_frames, save_to_history, update_history_frames)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
warnings.filterwarnings("ignore")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from config import (
    APP_DIR,
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_FRAME_STRIDE,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SIZE,
)
from fsof_extract import WINDOW_SIZE
from models_config import MODELS
from src.mock_inference import run_mock_inference
from src.schemas import PROBABILITY_LABELS
from src.state import init_session_state, set_detection_result, set_uploaded_video
from src.ui_layout import (
    format_probability,
    inject_global_styles,
    render_metadata,
    render_summary_cards,
    render_suspicious_moment_analysis,
)
from src.video_io import (
    get_video_metadata,
    load_video_frame_cache,
    save_uploaded_video,
)
from src.visualization import plot_probability_line_chart, render_confidence_timeline

DEFAULT_TIMELINE_SOURCE_LABEL = "Manipulation confidence"
DEFAULT_TIMELINE_SOURCE_COLUMN = "tier1_manipulated_probability"

MODELS_DIR = APP_DIR / "models"


def _video_hash(video_path: str) -> str:
    return Path(video_path).stem.split("_")[0]


# ==============================
# CACHE RESOURCE
# ==============================

@st.cache_resource(show_spinner=False)
def cached_video_frame_cache(video_path: str):
    return load_video_frame_cache(video_path)


@st.cache_resource(show_spinner="Loading models (one-time)...")
def cached_load_models():
    from inference import load_all_models
    return load_all_models(base_dir=str(APP_DIR))


@st.cache_resource(show_spinner="Loading Face Alignment model...")
def cached_face_aligner():
    from fsof_extract import _load_face_aligner
    return _load_face_aligner(device="cpu")


# ==============================
# UTILS
# ==============================

def _models_available() -> bool:
    return all((MODELS_DIR / cfg["path"].split("/")[-1]).exists() for cfg in MODELS.values())


def _thresholds_configured() -> bool:
    return all(cfg["threshold"] != 0.000 for cfg in MODELS.values())


# ==============================
# REAL RESULT RENDERING
# ==============================

def _render_verdict_panel(agg: dict) -> None:
    verdict = agg["verdict"]
    confidence = agg["confidence_pct"]
    top_type = agg.get("top_manipulation_type")

    verdict_color = "#22c55e" if verdict == "REAL" else "#ef4444"
    verdict_bg = "#f0fdf4" if verdict == "REAL" else "#fef2f2"
    verdict_border = "#bbf7d0" if verdict == "REAL" else "#fecaca"

    label = "This video appears AUTHENTIC" if verdict == "REAL" else "This video appears MANIPULATED"
    sublabel = ""
    if verdict == "MANIPULATED" and top_type:
        sublabel = f"Most likely manipulation type: <strong>{html.escape(top_type)}</strong>"

    confidence_bar_color = "#22c55e" if verdict == "REAL" else "#ef4444"

    st.markdown(
        f"""
        <div style="
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            border: 2px solid {verdict_border};
            background: {verdict_bg};
            margin-bottom: 1rem;
        ">
            <div style="font-size: 2rem; font-weight: 800; color: {verdict_color}; letter-spacing: 0.04em;">
                {html.escape(verdict)}
            </div>
            <div style="font-size: 1.05rem; color: #374151; margin-top: 0.3rem;">
                {html.escape(label)}
            </div>
            {"<div style='font-size:0.95rem;color:#6b7280;margin-top:0.25rem;'>" + sublabel + "</div>" if sublabel else ""}
            <div style="margin-top: 1rem;">
                <div style="font-size: 0.82rem; color: #6b7280; margin-bottom: 0.3rem;">
                    Confidence score: {confidence:.1f}%
                </div>
                <div style="height: 14px; border-radius: 7px; background: #e5e7eb; overflow: hidden;">
                    <div style="
                        width: {confidence:.1f}%;
                        height: 100%;
                        background: {confidence_bar_color};
                        border-radius: 7px;
                        transition: width 0.4s;
                    "></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Frames extracted", f"{agg['n_frames']:,}")
    col2.metric("Valid face frames", f"{agg['n_valid']:,}")
    col3.metric("Windows analyzed", f"{agg['n_windows']:,}")


def _render_detector_chart(agg: dict) -> None:
    probs = agg["probabilities"]
    thresholds = agg["thresholds"]
    margins = agg["margins"]

    targets = sorted(probs.keys(), key=lambda t: probs[t], reverse=True)

    for t in targets:
        p = probs[t]
        tau = thresholds[t]
        above = margins[t] >= 0
        indicator = "🔴" if above else "🔵"
        margin_str = f"+{margins[t]:.3f}" if above else f"{margins[t]:.3f}"
        st.progress(
            float(p),
            text=f"{indicator} **{t}** — {p:.1%} &nbsp;&nbsp; τ = {tau:.3f} &nbsp; margin = {margin_str}",
        )


_CHANNEL_GROUP = {
    0: "Motion Vector",
    1: "Motion Vector",
    2: "Magnitude",
    3: "Orientation",
    4: "Orientation",
    5: "Acceleration",
    6: "Acceleration",
}


def _channels_to_names(indices: list[int]) -> str:
    seen = []
    for i in indices:
        g = _CHANNEL_GROUP.get(i, str(i))
        if g not in seen:
            seen.append(g)
    return ", ".join(seen)


def _render_detector_table(agg: dict) -> None:
    from models_config import MODELS as _MODELS
    import pandas as pd

    probs = agg["probabilities"]
    thresholds = agg["thresholds"]
    margins = agg["margins"]

    rows = []
    for target in sorted(probs.keys(), key=lambda t: probs[t], reverse=True):
        channels = _MODELS[target]["channels"]
        margin = margins[target]
        detected = margin >= 0
        rows.append({
            "Target": target,
            "P_d": f"{probs[target]:.4f}",
            "Threshold τ": f"{thresholds[target]:.4f}",
            "Margin (P−τ)": f"{margin:+.4f}",
            "Above threshold": "✓ Yes" if detected else "✗ No",
            "Feature components": _channels_to_names(channels),
            "Windows": agg["n_windows"],
        })

    st.dataframe(
        pd.DataFrame(rows).set_index("Target"),
        use_container_width=True,
    )


# ==============================
# RECAP DIALOG (popup)
# ==============================

@st.dialog("Classification Recap", width="large")
def _show_recap_dialog(video_hash: str) -> None:
    rec = get_from_history(video_hash)
    if rec is None:
        st.error("Record not found in history.")
        return

    res = rec["result"]
    verdict = res["verdict"]

    st.markdown(f"**File:** `{rec['filename']}`")
    st.caption(
        f"Classified at: {rec['classified_at']} · Sensitivity: {rec['sensitivity']}"
    )
    st.divider()

    _render_verdict_panel(res)

    frame_paths = [fp for fp in rec.get("frame_paths", []) if Path(fp).exists()]
    if frame_paths:
        st.markdown("**Sample frames with facial landmarks**")
        cols = st.columns(len(frame_paths))
        for col, fp in zip(cols, frame_paths):
            col.image(fp, use_column_width=True)
        st.caption("Green dots = 68 facial landmarks · Blue box = face bounding box")

    if res.get("probabilities"):
        st.markdown("**Probability per Detector**")
        _render_detector_chart(res)
        st.markdown("**Detector Details**")
        _render_detector_table(res)

    st.divider()
    if st.button("Delete this record", key="dialog_delete_btn", type="secondary"):
        delete_from_history(video_hash)
        st.rerun()


# ==============================
# MAIN
# ==============================

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    init_session_state()
    inject_global_styles()

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    st.subheader("Upload Video")
    uploaded_file = st.file_uploader(
        "Select a video file",
        type=["mp4", "avi", "mov", "mkv"],
        accept_multiple_files=False,
    )
    _handle_uploaded_file(uploaded_file)

    with st.sidebar:
        st.subheader("Settings")

        inference_mode = st.selectbox(
            "Inference mode",
            ["Mock UI mode", "Real model mode"],
            key="inference_mode_selector",
        )

        if inference_mode == "Mock UI mode":
            threshold = st.slider(
                "Threshold (mock)",
                min_value=0.10,
                max_value=0.90,
                value=DEFAULT_THRESHOLD,
                step=0.05,
                key="mock_threshold_slider",
            )
            sensitivity = 0.00
            st.caption(f"Window size: {DEFAULT_WINDOW_SIZE} frames (FSOF).")
        else:
            sensitivity = 0.00
            threshold = DEFAULT_THRESHOLD

            if not _models_available():
                st.error(
                    "Models not found in `models/` folder. "
                    "Run `python download_models.py` or copy `.keras` files manually."
                )
            elif not _thresholds_configured():
                st.warning(
                    "Thresholds in `models_config.py` are still 0.000. "
                    "Fill in the real τ values from each model's validation log before running."
                )

        real_mode_ready = (
            inference_mode == "Real model mode"
            and _models_available()
            and _thresholds_configured()
        )
        can_run = st.session_state.video_path is not None and (
            inference_mode == "Mock UI mode" or real_mode_ready
        )
        run_clicked = st.button(
            "Run Detection", type="primary", disabled=not can_run, key="run_detection_btn"
        )

        st.divider()
        if st.session_state.video_path:
            meta = st.session_state.video_metadata or {}
            st.caption(f"Frames: {meta.get('frame_count', '—'):,}")
            st.caption(f"Duration: {meta.get('duration_seconds', 0):.1f}s")
            st.caption(f"FPS: {meta.get('fps', 0):.1f}")

    if st.session_state.video_path is None:
        st.info("Upload a video to see metadata and run detection.")
        _render_history_panel()
        return

    st.video(st.session_state.video_path)
    render_metadata(st.session_state.video_metadata)

    if inference_mode == "Real model mode":
        _maybe_show_cached_banner(st.session_state.video_path)

    if run_clicked:
        if inference_mode == "Mock UI mode":
            metadata_for_run = dict(st.session_state.video_metadata)
            metadata_for_run["window_size"] = DEFAULT_WINDOW_SIZE
            metadata_for_run["frame_stride"] = DEFAULT_FRAME_STRIDE
            with st.spinner("Running mock detection..."):
                result = run_mock_inference(metadata_for_run, threshold)
            set_detection_result(result)
            st.session_state.real_result = None
        else:
            _run_real_detection(st.session_state.video_path, sensitivity)

    if inference_mode == "Real model mode" and st.session_state.real_result:
        _render_real_results(st.session_state.real_result)
    elif not st.session_state.has_result:
        st.info("Click **Run Detection** to generate predictions.")
    else:
        _render_mock_results(threshold)

    _render_history_panel()


def _run_real_detection(video_path: str, sensitivity: float) -> None:
    from aggregate import aggregate_predictions
    from inference import predict_video

    fa = cached_face_aligner()
    models = cached_load_models()

    progress_bar = st.progress(0.0, text="Extracting facial landmarks...")

    def progress_cb(ratio: float):
        progress_bar.progress(min(ratio, 1.0), text=f"Landmark extraction: {ratio*100:.0f}%")

    with st.spinner("Processing video..."):
        try:
            inference_result = predict_video(
                video_path,
                models=models,
                fa=fa,
                progress_callback=progress_cb,
                base_dir=str(APP_DIR),
            )
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Failed to process video: {exc}")
            return

    progress_bar.empty()

    if inference_result.get("error") == "too_short":
        n_frames  = inference_result["n_frames"]
        n_valid   = inference_result["n_valid"]
        n_usable  = inference_result.get("n_usable", 0)
        if n_valid > 0 and n_usable == 0:
            st.warning(
                f"**Faces detected but landmark quality too low.**  \n"
                f"Frames: {n_frames} extracted · {n_valid} with face detected · "
                f"**{n_usable} passed quality filters** (confidence ≥ 0.937 and stability ≥ 0.127).  \n"
                "Likely causes: low face-detector confidence scores, significant head movement, "
                "non-frontal face, or poor lighting. "
                "The model requires video quality similar to FaceForensics++ (clear, frontal, stable face)."
            )
        else:
            st.warning(
                f"**Not enough usable frames to build a window.**  \n"
                f"Frames: {n_frames} extracted · {n_valid} with face detected · "
                f"{n_usable} passed quality filters.  \n"
                f"Need at least {WINDOW_SIZE} consecutive usable frames. "
                "Try a longer video with a clearly visible, frontal face."
            )
        return

    agg = aggregate_predictions(inference_result, sensitivity_buffer=sensitivity)
    st.session_state.real_result = agg
    st.session_state.has_result = False

    video_hash = _video_hash(video_path)
    filename = st.session_state.video_metadata.get("filename", Path(video_path).name)
    save_to_history(video_hash, filename, sensitivity, agg)

    with st.spinner("Saving recap frames..."):
        frame_paths = save_recap_frames(video_path, video_hash, fa=fa, n_samples=3)
    if frame_paths:
        update_history_frames(video_hash, frame_paths)


def _render_real_results(agg: dict) -> None:
    st.subheader("Detection Results")
    _render_verdict_panel(agg)

    st.subheader("Probability per Detector")
    _render_detector_chart(agg)

    st.subheader("Detector Details")
    _render_detector_table(agg)


def _render_mock_results(threshold: float) -> None:
    frame_df = st.session_state.frame_df
    video_summary = st.session_state.video_summary
    probability_column = DEFAULT_TIMELINE_SOURCE_COLUMN
    frame_cache = _get_frame_cache(st.session_state.video_path)

    st.subheader("Results Summary (Mock)")
    render_summary_cards(video_summary)

    st.subheader("Suspicious Moment Analysis")
    render_suspicious_moment_analysis(frame_df, video_summary)

    st.subheader("Interactive Confidence Timeline")
    selected_frame_index, selected_second = _render_frame_slider(
        frame_df, st.session_state.video_metadata
    )
    render_confidence_timeline(frame_df, selected_second, probability_column, threshold)

    _render_selected_frame_panel(
        frame_df=frame_df,
        frame_cache=frame_cache,
        selected_frame_index=selected_frame_index,
        selected_second=selected_second,
        timeline_source_label=DEFAULT_TIMELINE_SOURCE_LABEL,
        probability_column=probability_column,
        threshold=threshold,
    )

    st.subheader("Line Chart per Frame")
    fig = plot_probability_line_chart(frame_df, probability_column, threshold)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Most Suspicious Moments")
    _render_suspicious_moments(frame_df, frame_cache)

    st.subheader("Export CSV")
    csv_bytes = frame_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download per-frame predictions (CSV)",
        data=csv_bytes,
        file_name="fsof_frame_predictions.csv",
        mime="text/csv",
    )


# ==============================
# HELPERS
# ==============================

def _maybe_show_cached_banner(video_path: str) -> None:
    if st.session_state.real_result:
        return

    video_hash = _video_hash(video_path)
    cached = get_from_history(video_hash)
    if cached is None:
        return

    rec = cached
    verdict = rec["result"]["verdict"]
    st.info(
        f"**Saved result found** for this file "
        f"(classified at: {rec['classified_at']}, sensitivity: {rec['sensitivity']})  \n"
        f"Verdict: **:{('green' if verdict == 'REAL' else 'red')}[{verdict}]** "
        f"— confidence {rec['result']['confidence_pct']:.1f}%"
    )
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Load Saved Result", key="load_cached_btn"):
            st.session_state.real_result = rec["result"]
            st.rerun()
    with col2:
        if st.button("Remove from History", key="delete_cached_btn"):
            delete_from_history(video_hash)
            st.rerun()


def _render_history_panel() -> None:
    history = load_history()
    if not history:
        return

    sorted_entries = sorted(history.items(), key=lambda x: x[1]["classified_at"], reverse=True)
    n = len(history)

    st.divider()
    st.subheader(f"Classification History ({n} video{'s' if n != 1 else ''})")

    # Column widths: File | Classified At | Verdict | Confidence | Top Type | Frames | Windows | Recap
    COL_W = [3, 2.5, 1.5, 1.2, 2, 1, 1, 1.2]

    # Header row
    hcols = st.columns(COL_W)
    for col, label in zip(hcols, ["**File**", "**Classified At**", "**Verdict**",
                                   "**Confidence**", "**Top Type**", "**Frames**",
                                   "**Windows**", "**Recap**"]):
        col.markdown(label)

    st.markdown(
        "<hr style='margin:0.3rem 0 0.6rem 0; border-color:rgba(128,128,128,0.25);'>",
        unsafe_allow_html=True,
    )

    # Data rows
    for vh, rec in sorted_entries:
        res = rec["result"]
        verdict = res["verdict"]
        badge = ":green[REAL]" if verdict == "REAL" else ":red[MANIPULATED]"
        top_type = res.get("top_manipulation_type") or "—"

        dcols = st.columns(COL_W)
        dcols[0].write(rec["filename"])
        dcols[1].write(rec["classified_at"])
        dcols[2].markdown(badge)
        dcols[3].write(f"{res['confidence_pct']:.1f}%")
        dcols[4].write(top_type)
        dcols[5].write(f"{res.get('n_frames', 0):,}")
        dcols[6].write(res.get("n_windows", 0))
        if dcols[7].button("View", key=f"recap_{vh}"):
            _show_recap_dialog(vh)

    st.divider()
    if st.button("Delete All History", key="clear_history_btn"):
        from history import FRAMES_DIR, HISTORY_FILE
        import shutil
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()
        if FRAMES_DIR.exists():
            shutil.rmtree(FRAMES_DIR)
        st.rerun()


def _handle_uploaded_file(uploaded_file) -> None:
    if uploaded_file is None:
        return

    signature = f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"
    if st.session_state._uploaded_file_signature == signature:
        return

    try:
        video_path = save_uploaded_video(uploaded_file)
        video_metadata = get_video_metadata(video_path)
        video_metadata["filename"] = uploaded_file.name
    except Exception as exc:
        st.error(f"Cannot read video: {exc}")
        return

    set_uploaded_video(
        video_path=video_path,
        video_metadata=video_metadata,
        uploaded_file_name=uploaded_file.name,
        uploaded_file_signature=signature,
    )
    st.session_state.real_result = None


def _get_frame_cache(video_path: str):
    if st.session_state.get("_frame_cache_video_path") != video_path:
        with st.spinner("Caching video frames..."):
            frame_cache = cached_video_frame_cache(video_path)
        st.session_state._frame_cache_video_path = video_path
        return frame_cache
    return cached_video_frame_cache(video_path)


def _render_frame_slider(frame_df, video_metadata: dict) -> tuple[int, float]:
    fps = float(video_metadata.get("fps") or 30.0)
    frame_count = int(video_metadata.get("frame_count") or 0)
    if frame_count <= 0:
        frame_count = int(frame_df["frame_index"].max() or 0) + 1

    max_frame_index = max(frame_count - 1, 0)
    current_frame_index = int(st.session_state.get("selected_frame_index", 0) or 0)
    current_frame_index = min(max(current_frame_index, 0), max_frame_index)
    st.session_state.selected_frame_index = current_frame_index

    if max_frame_index <= 0:
        st.session_state.selected_frame_index = 0
        st.session_state.selected_second = 0.0
        st.slider("Selected frame", min_value=0, max_value=1, value=0, step=1,
                  disabled=True, key="frame_slider_disabled")
        return 0, 0.0

    selected_frame_index = int(
        st.slider(
            "Selected frame",
            min_value=0,
            max_value=max_frame_index,
            value=current_frame_index,
            step=1,
            key="frame_slider",
        )
    )
    st.session_state.selected_frame_index = selected_frame_index
    selected_second = selected_frame_index / fps if fps > 0 else 0.0
    st.session_state.selected_second = selected_second
    st.caption(f"Timestamp: {selected_second:.3f}s")
    return selected_frame_index, selected_second


def _render_selected_frame_panel(
    frame_df,
    frame_cache,
    selected_frame_index: int,
    selected_second: float,
    timeline_source_label: str,
    probability_column: str,
    threshold: float,
) -> None:
    selected_row = _nearest_frame_row(frame_df, selected_frame_index)
    selected_probability = float(selected_row[probability_column])
    selected_label = "Above threshold" if selected_probability >= threshold else "Below threshold"

    left_col, right_col = st.columns([1.4, 1])
    with left_col:
        frame = frame_cache.frame_at_index(selected_frame_index)
        st.image(
            frame,
            caption=f"Frame {selected_frame_index:,} at {selected_second:.3f}s",
            use_column_width=True,
        )
    with right_col:
        st.metric("Timestamp", f"{selected_second:.3f}s")
        st.metric("Frame index", f"{selected_frame_index:,}")
        st.metric("Timeline signal", timeline_source_label)
        st.metric(
            PROBABILITY_LABELS.get(probability_column, "Probability"),
            format_probability(selected_probability),
        )
        st.metric("Label", selected_label)


def _render_suspicious_moments(frame_df, frame_cache) -> None:
    top_df = frame_df.sort_values("tier1_manipulated_probability", ascending=False).head(10)
    for start in range(0, len(top_df), 5):
        cols = st.columns(5)
        for col, (_, row) in zip(cols, top_df.iloc[start : start + 5].iterrows()):
            with col:
                timestamp = float(row["timestamp_seconds"])
                frame = frame_cache.frame_at_second(timestamp)
                st.image(frame, use_column_width=True)
                st.caption(
                    f"{timestamp:.2f}s | Frame {int(row['frame_index']):,} | "
                    f"{format_probability(row['tier1_manipulated_probability'])}"
                )


def _nearest_frame_row(frame_df, frame_index: int):
    index = (frame_df["frame_index"] - int(frame_index)).abs().idxmin()
    return frame_df.loc[index]


if __name__ == "__main__":
    main()
