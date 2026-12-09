"""Streamlit web interface for SMS Spam Detection (SWYNEX Technologies Internship Task 1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DEFAULT_MODEL_PATH, SAMPLE_MESSAGES, load_trained_model, predict_sms

METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"


@st.cache_resource
def get_model():
    """Load and cache the saved Joblib pipeline without retraining."""
    return load_trained_model(DEFAULT_MODEL_PATH)


@st.cache_data
def get_metrics_summary() -> dict | None:
    """Load saved evaluation metrics if available."""
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    st.set_page_config(
        page_title="SMS Spam Detector | SWYNEX AI/ML",
        page_icon="📩",
        layout="centered",
    )

    st.title("SMS Spam Detection System")
    st.caption(
        "SWYNEX Technologies - AI/ML Internship (Task 1) | Powered by TF-IDF & Scikit-learn"
    )
    st.markdown(
        """
        Enter an SMS message below to classify it as **Ham** (genuine/legitimate) or
        **Spam** (unwanted, promotional, or fraudulent) using the pre-trained machine learning pipeline.
        """
    )

    try:
        model = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python -m src.train` from the project root first to train and save the model.")
        return

    metrics_data = get_metrics_summary()
    if metrics_data:
        best_name = metrics_data.get("best_model", "Saved Classifier")
        best_eval = next(
            (m for m in metrics_data.get("models", []) if m["model_name"] == best_name),
            None,
        )
        if best_eval:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Active Model", best_name.replace(" ", "\n", 1))
            col2.metric("Accuracy", f"{best_eval['accuracy'] * 100:.2f}%")
            col3.metric("Spam Precision", f"{best_eval['spam_precision'] * 100:.2f}%")
            col4.metric("Spam F1-Score", f"{best_eval['spam_f1'] * 100:.2f}%")

    st.divider()

    with st.expander("Try a sample SMS message"):
        selected_sample = st.selectbox(
            "Choose an example message:",
            options=["-- Select a sample --"] + SAMPLE_MESSAGES,
        )
        if selected_sample != "-- Select a sample --":
            st.session_state["sms_input"] = selected_sample

    sms_text = st.text_area(
        "SMS Message Input",
        key="sms_input",
        height=140,
        placeholder="Type or paste an SMS message here (e.g., 'Congratulations! You won a free voucher...')",
    )

    if st.button("Predict", type="primary", use_container_width=True):
        if not sms_text or not sms_text.strip():
            st.warning("Please enter an SMS message before clicking Predict.")
            return

        result = predict_sms(sms_text, model=model)
        label = result["prediction"]
        conf = result["predicted_probability"]
        ham_prob = result["ham_probability"]
        spam_prob = result["spam_probability"]

        st.subheader("Prediction Result")
        if label == "spam":
            st.error(
                f"Prediction: **SPAM** (Confidence: {conf * 100:.2f}%)"
                if conf is not None
                else "Prediction: **SPAM**"
            )
        else:
            st.success(
                f"Prediction: **HAM (Genuine Message)** (Confidence: {conf * 100:.2f}%)"
                if conf is not None
                else "Prediction: **HAM (Genuine Message)**"
            )

        if ham_prob is not None and spam_prob is not None:
            prob_col1, prob_col2 = st.columns(2)
            prob_col1.metric("Ham Probability", f"{ham_prob * 100:.2f}%")
            prob_col2.metric("Spam Probability", f"{spam_prob * 100:.2f}%")
            st.progress(spam_prob, text=f"Spam likelihood: {spam_prob * 100:.2f}%")

        with st.expander("View preprocessed text fed to TF-IDF"):
            st.code(result["cleaned_text"] or "(empty after cleaning)", language="text")


if __name__ == "__main__":
    main()
