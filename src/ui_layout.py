import html

import pandas as pd
import streamlit as st


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        :root {
            --fsof-card-bg: #ffffff;
            --fsof-card-border: rgba(15, 23, 42, 0.14);
            --fsof-card-text: #0f172a;
            --fsof-muted-text: #475569;
        }
        @media (prefers-color-scheme: dark) {
            :root {
                --fsof-card-bg: #1f2937;
                --fsof-card-border: rgba(148, 163, 184, 0.28);
                --fsof-card-text: #f8fafc;
                --fsof-muted-text: #cbd5e1;
            }
        }
        [data-testid="stHorizontalBlock"] [data-testid="column"] {
            min-width: 0;
        }
        [data-testid="stMetric"] {
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            background: var(--secondary-background-color, var(--fsof-card-bg));
            border: 1px solid var(--fsof-card-border);
            border-radius: 8px;
            width: 100%;
            height: 88px;
            min-height: 88px;
            padding: 0.72rem 0.9rem;
            color: var(--text-color, var(--fsof-card-text));
            overflow: hidden;
        }
        [data-testid="stMetric"] * {
            color: var(--text-color, var(--fsof-card-text)) !important;
        }
        [data-testid="stMetricLabel"] {
            margin-bottom: 0.25rem;
        }
        [data-testid="stMetricLabel"] * {
            color: var(--text-color, var(--fsof-card-text)) !important;
            font-size: 0.78rem !important;
            line-height: 1.2 !important;
            opacity: 0.72;
            overflow-wrap: anywhere;
            white-space: normal !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            display: -webkit-box !important;
            max-width: 100%;
            font-size: 1.22rem !important;
            font-weight: 600 !important;
            letter-spacing: 0 !important;
            line-height: 1.12 !important;
            overflow: hidden !important;
            overflow-wrap: anywhere;
            -webkit-box-orient: vertical;
            -webkit-line-clamp: 2;
            text-overflow: ellipsis !important;
            white-space: normal !important;
            word-break: break-word;
        }
        .fsof-status-card {
            box-sizing: border-box;
            width: 100%;
            height: 88px;
            min-height: 88px;
            padding: 0.72rem 0.9rem;
            border-radius: 8px;
            border: 1px solid var(--fsof-card-border);
            background: var(--secondary-background-color, var(--fsof-card-bg));
            color: var(--text-color, var(--fsof-card-text));
            overflow: hidden;
        }
        .fsof-card-label {
            margin-bottom: 0.35rem;
            color: var(--text-color, var(--fsof-card-text));
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.2;
            opacity: 0.72;
        }
        .fsof-prediction-value {
            display: inline-flex;
            max-width: 100%;
            align-items: center;
            border-radius: 6px;
            padding: 0.18rem 0;
            font-size: 1.12rem;
            font-weight: 700;
            letter-spacing: 0;
            line-height: 1.15;
            overflow-wrap: anywhere;
            white-space: normal;
            word-break: break-word;
        }
        .fsof-prediction-real {
            color: #22c55e;
        }
        .fsof-prediction-manipulated {
            color: #ef4444;
        }
        .fsof-prediction-uncertain {
            color: #f59e0b;
        }
        .confidence-timeline {
            width: 100%;
            padding: 0.4rem 0 1rem;
        }
        .confidence-bar {
            position: relative;
            width: 100%;
            height: 22px;
            border-radius: 8px;
            border: 1px solid rgba(15, 23, 42, 0.18);
            overflow: hidden;
        }
        .confidence-marker {
            position: absolute;
            top: -4px;
            width: 4px;
            height: 30px;
            transform: translateX(-50%);
            background: #ffffff;
            border: 1px solid #0f172a;
            border-radius: 2px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.35);
        }
        .fsof-analysis-source {
            display: inline-flex;
            max-width: 100%;
            margin-bottom: 0.75rem;
            padding: 0.35rem 0.55rem;
            border-radius: 6px;
            border: 1px solid var(--fsof-card-border);
            color: var(--text-color, var(--fsof-card-text));
            background: var(--secondary-background-color, var(--fsof-card-bg));
            font-size: 0.86rem;
            font-weight: 600;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }
        .fsof-analysis-copy {
            margin: 0.35rem 0 1rem;
            color: var(--text-color, var(--fsof-card-text));
            font-size: 0.94rem;
            line-height: 1.55;
        }
        .fsof-analysis-heading {
            margin: 0.9rem 0 0.45rem;
            color: var(--text-color, var(--fsof-card-text));
            font-size: 1rem;
            font-weight: 700;
            letter-spacing: 0;
            line-height: 1.3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_probability(value: float) -> str:
    return f"{float(value) * 100:.1f}%"


def format_seconds(value: float) -> str:
    return f"{float(value):.2f}s"


def render_metadata(video_metadata: dict) -> None:
    cols = st.columns(5)
    cols[0].metric("Filename", video_metadata.get("filename", "Unknown"))
    cols[1].metric("FPS", f"{float(video_metadata.get('fps') or 0):.2f}")
    cols[2].metric("Duration", format_seconds(video_metadata.get("duration_seconds") or 0))
    cols[3].metric("Frame count", f"{int(video_metadata.get('frame_count') or 0):,}")
    cols[4].metric("Resolution", video_metadata.get("resolution", "Unknown"))


def render_summary_cards(video_summary: dict) -> None:
    cols = st.columns(4)
    with cols[0]:
        render_prediction_card(video_summary["final_prediction"])
    cols[1].metric(
        "Manipulation Confidence",
        format_probability(video_summary["manipulation_confidence"]),
    )
    cols[2].metric("Fake Frame Ratio", format_probability(video_summary["fake_frame_ratio"]))
    cols[3].metric(
        "Most Suspicious Timestamp",
        format_seconds(video_summary["most_suspicious_timestamp"]),
    )


def render_prediction_card(prediction: str) -> None:
    prediction_text = str(prediction)
    prediction_class = prediction_text.lower()
    if prediction_class not in {"real", "manipulated", "uncertain"}:
        prediction_class = "uncertain"

    st.markdown(
        f"""
        <div class="fsof-status-card">
            <div class="fsof-card-label">Final Prediction</div>
            <div class="fsof-prediction-value fsof-prediction-{prediction_class}">
                {html.escape(prediction_text)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_suspicious_moment_analysis(frame_df: pd.DataFrame, video_summary: dict) -> None:
    suspicious_timestamp = float(video_summary.get("most_suspicious_timestamp", 0.0))
    reference_row = _nearest_row(
        frame_df,
        suspicious_timestamp,
    )
    reference_timestamp = float(reference_row.get("timestamp_seconds", suspicious_timestamp))
    reference_frame = int(reference_row.get("frame_index", 0))
    final_prediction = str(
        video_summary.get("final_prediction", reference_row.get("tier1_prediction", "UNKNOWN"))
    )
    predicted_family = str(reference_row["tier2_prediction"])
    closest_category = str(reference_row["tier3_prediction"])

    st.caption(
        "This analysis is based on the frame closest to the most suspicious timestamp, "
        "not the selected timeline frame."
    )

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="fsof-analysis-source">
                Analysis based on the most suspicious frame at {format_seconds(reference_timestamp)}
                (frame {reference_frame:,}).
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="fsof-analysis-heading">Main Detection</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        with cols[0]:
            render_prediction_card(final_prediction)
        cols[1].metric(
            "Real probability",
            format_probability(reference_row["tier1_real_probability"]),
        )
        cols[2].metric(
            "Manipulated probability",
            format_probability(reference_row["tier1_manipulated_probability"]),
        )

        st.markdown(
            """
            <div class="fsof-analysis-copy">
                The model first evaluates whether the suspicious frame appears real or manipulated.
                It then compares that frame against broader manipulation families and the closest
                FaceForensics++ category pattern.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="fsof-analysis-heading">Manipulation Type</div>',
            unsafe_allow_html=True,
        )
        st.metric("Predicted manipulation family", predicted_family)
        _render_probability_bars(
            [
                ("Real", reference_row["tier2_real_probability"]),
                ("Deep-learning-based", reference_row["tier2_deep_learning_probability"]),
                ("Graphics-based", reference_row["tier2_graphics_probability"]),
            ],
            highlighted_label=predicted_family,
            highlight_text="predicted",
        )

        st.markdown(
            '<div class="fsof-analysis-heading">Closest FF++ Category</div>',
            unsafe_allow_html=True,
        )
        st.metric("Most compatible category", closest_category)
        _render_probability_bars(
            [
                ("Original", reference_row["tier3_original_probability"]),
                ("Deepfakes", reference_row["tier3_deepfakes_probability"]),
                ("Face2Face", reference_row["tier3_face2face_probability"]),
                ("FaceShifter", reference_row["tier3_faceshifter_probability"]),
                ("FaceSwap", reference_row["tier3_faceswap_probability"]),
                ("NeuralTextures", reference_row["tier3_neuraltextures_probability"]),
            ],
            highlighted_label=closest_category,
            highlight_text="closest",
        )
        st.caption(
            "This category represents the closest pattern found by the model, "
            "not a guaranteed source of manipulation. The model is trained with "
            "FaceForensics++ targets, so manipulation category matching is limited "
            "to five dataset classes: Deepfakes, Face2Face, FaceShifter, FaceSwap, "
            "and NeuralTextures."
        )


def render_three_tier_panel(frame_df: pd.DataFrame, video_summary: dict) -> None:
    render_suspicious_moment_analysis(frame_df, video_summary)


def _render_probability_bars(
    probabilities: list[tuple[str, float]],
    highlighted_label: str | None = None,
    highlight_text: str = "selected",
) -> None:
    for label, value in probabilities:
        probability = min(max(float(value), 0.0), 1.0)
        suffix = ""
        if highlighted_label and label == highlighted_label:
            suffix = f" ({highlight_text})"
        st.progress(
            probability,
            text=f"{label}{suffix}: {format_probability(probability)}",
        )


def _nearest_row(frame_df: pd.DataFrame, second: float) -> pd.Series:
    index = (frame_df["timestamp_seconds"] - second).abs().idxmin()
    return frame_df.loc[index]
