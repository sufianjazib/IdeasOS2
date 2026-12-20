import json
import os
import re
import time
...
def get_bool_secret(key: str, default: bool = False) -> bool:
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        pass
    env_val = os.getenv(key, "").strip().lower()
    return env_val in {"1", "true", "yes", "on"} if env_val else default


show_admin_controls = get_bool_secret("SHOW_ADMIN_CONTROLS", default=False)
def get_bool_secret(key: str, default: bool = False) -> bool:
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        pass
    env_val = os.getenv(key, "").strip().lower()
    return env_val in {"1", "true", "yes", "on"} if env_val else default


show_admin_controls = get_bool_secret("SHOW_ADMIN_CONTROLS", default=False)
import os
import streamlit as st


def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


# Line 34 (after definition, using the secret name—never the raw key)
secret_groq = get_secret("GROQ_API_KEY")


with st.sidebar:
    st.title("🧠 IdeaOS")
    st.caption("VC Startup Idea Evaluation Engine")

    demo_mode = st.toggle(
        "Demo / Offline Mock Mode",
        value=not bool(secret_groq),
        help="Inspect UI and scoring math without spending API calls.",
    )

    if show_admin_controls:
        api_key = st.text_input(
            "Groq API Key (free tier)",
            value=secret_groq,
            type="password",
            placeholder="gsk_...",
        )
        if "available_models" not in st.session_state:
            st.session_state.available_models = DEFAULT_GROQ_MODELS.copy()

        if st.button("🔄 Fetch Active Groq Models", use_container_width=True, disabled=not api_key or demo_mode):
            try:
                st.session_state.available_models = fetch_groq_models(api_key)
                st.success(f"Loaded {len(st.session_state.available_models)} models.")
            except Exception as e:
                st.error(f"Could not fetch models: {e}")

        selected_model = st.selectbox("Model", options=st.session_state.available_models, index=0)
        custom_model = st.text_input("Or custom model ID (optional)", placeholder="e.g. llama-3.3-70b-versatile")
        active_model = custom_model.strip() or selected_model
    else:
        # Hidden from UI: uses server secret + default model automatically
        api_key = secret_groq
        import os
import streamlit as st

DEFAULT_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def get_secret(key: str, default: str = "") -> str:
    try:
       with st.sidebar:
    st.title("🧠 IdeaOS")
    st.caption("VC Startup Idea Evaluation Engine")

    demo_mode = st.toggle(
        "Demo / Offline Mock Mode",
        value=not bool(secret_groq),
    )

    if show_admin_controls:
        api_key = st.text_input("Groq API Key (free tier)", value=secret_groq, type="password")
        selected_model = st.selectbox("Model", options=DEFAULT_GROQ_MODELS, index=0)
        custom_model = st.text_input("Or custom model ID (optional)")
        active_model = custom_model.strip() or selected_model
    else:
        api_key = secret_groq
        active_model = get_secret("GROQ_MODEL") or DEFAULT_GROQ_MODELS[0]
        if api_key:
            st.caption("Inference: **Groq (configured)**")
        else:
            st.caption("Inference: **Demo Mode**")
tle()}: **{int(w*100)}%**")
