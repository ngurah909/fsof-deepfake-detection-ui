import html

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.schemas import PROBABILITY_LABELS


def probability_to_hsl(probability: float) -> str:
    probability = min(max(float(probability), 0.0), 1.0)
    hue = 120 * (1.0 - probability)
    return f"hsl({hue:.0f}, 82%, 44%)"


def build_confidence_gradient(frame_df: pd.DataFrame, probability_column: str) -> str:
    if frame_df.empty or probability_column not in frame_df:
        return "linear-gradient(90deg, hsl(120, 82%, 44%), hsl(0, 82%, 44%))"

    sample_count = min(96, len(frame_df))
    sample_df = frame_df.iloc[
        sorted(set(round(index) for index in pd.Series(range(sample_count)) * (len(frame_df) - 1) / max(sample_count - 1, 1)))
    ]

    max_timestamp = float(frame_df["timestamp_seconds"].max() or 1.0)
    stops = []
    for _, row in sample_df.iterrows():
        position = 0.0
        if max_timestamp > 0:
            position = float(row["timestamp_seconds"]) / max_timestamp * 100.0
        color = probability_to_hsl(float(row[probability_column]))
        stops.append(f"{color} {position:.2f}%")
    return f"linear-gradient(90deg, {', '.join(stops)})"


def render_confidence_timeline(
    frame_df: pd.DataFrame,
    selected_second: float,
    probability_column: str,
    threshold: float,
) -> None:
    _ = threshold
    gradient = build_confidence_gradient(frame_df, probability_column)
    max_timestamp = float(frame_df["timestamp_seconds"].max() or 1.0)
    marker_position = 0.0
    if max_timestamp > 0:
        marker_position = min(max(float(selected_second) / max_timestamp * 100.0, 0.0), 100.0)

    safe_gradient = html.escape(gradient, quote=True)
    st.markdown(
        f"""
        <div class="confidence-timeline" data-gradient="{safe_gradient}">
            <div class="confidence-bar" style="background: {gradient};">
                <div class="confidence-marker" style="left: {marker_position:.2f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_probability_line_chart(
    frame_df: pd.DataFrame,
    probability_column: str,
    threshold: float,
):
    label = PROBABILITY_LABELS.get(probability_column, probability_column)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(
        frame_df["timestamp_seconds"],
        frame_df[probability_column],
        color="#2563eb",
        linewidth=2.0,
        label=label,
    )
    ax.axhline(
        y=threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold {threshold:.2f}",
    )
    ax.set_xlabel("Timestamp (seconds)")
    ax.set_ylabel("Probability")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig
