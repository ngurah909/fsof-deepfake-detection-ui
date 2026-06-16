import streamlit as st


def init_session_state() -> None:
    defaults = {
        "video_path": None,
        "video_metadata": None,
        "uploaded_file_name": None,
        "_uploaded_file_signature": None,
        "real_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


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
