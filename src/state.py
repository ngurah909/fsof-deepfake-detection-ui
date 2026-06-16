import streamlit as st


def init_session_state() -> None:
    defaults = {
        "video_path": None,
        "video_metadata": None,
        "frame_df": None,
        "video_summary": None,
        "selected_second": 0.0,
        "selected_frame_index": 0,
        "has_result": False,
        "uploaded_file_name": None,
        "_uploaded_file_signature": None,
        "real_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_detection_result() -> None:
    st.session_state.frame_df = None
    st.session_state.video_summary = None
    st.session_state.selected_second = 0.0
    st.session_state.selected_frame_index = 0
    st.session_state.has_result = False


def set_uploaded_video(
    video_path: str,
    video_metadata: dict,
    uploaded_file_name: str,
    uploaded_file_signature: str,
) -> None:
    st.session_state.video_path = video_path
    st.session_state.video_metadata = video_metadata
    st.session_state.uploaded_file_name = uploaded_file_name
    st.session_state._uploaded_file_signature = uploaded_file_signature
    clear_detection_result()


def set_detection_result(result: dict) -> None:
    st.session_state.video_summary = result["video_summary"]
    st.session_state.frame_df = result["frame_df"]
    st.session_state.selected_second = 0.0
    st.session_state.selected_frame_index = 0
    st.session_state.has_result = True
