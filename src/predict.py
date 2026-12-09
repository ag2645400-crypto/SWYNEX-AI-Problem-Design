"""Prediction module for classifying SMS messages using the saved best model pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib

from src.preprocessing import preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_spam_classifier.joblib"

SAMPLE_MESSAGES = [
    "Hey, are we still meeting outside the college library at 4:30 PM?",
    "CONGRATULATIONS! You have won a FREE Rs.50,000 gift voucher. Click http://bit.ly/win-now to claim!",
    "URGENT! Your bank KYC is suspended. Reply with your OTP or call 1800-111-2222 immediately.",
    "Can you share today's Python lab assignment notes on WhatsApp?",
    "Win a brand new iPhone! Text WIN to 80888 now. Standard SMS charges apply.",
]


def load_trained_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Any:
    """Load the saved Scikit-learn pipeline from disk.

    Raises:
        FileNotFoundError: If the model artifact has not been trained/saved yet.
    """
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Trained model not found at {resolved}. Run 'python -m src.train' first."
        )
    return joblib.load(resolved)


def predict_sms(
    message: str,
    model: Any | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict whether an SMS message is Spam or Ham.

    Args:
        message: Raw SMS text input.
        model: Optional pre-loaded Scikit-learn pipeline to avoid reloading on repeated calls.
        model_path: Path to the saved Joblib pipeline if ``model`` is not provided.

    Returns:
        Dictionary containing raw input, cleaned preview, predicted label, and probabilities.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Input SMS message must be a non-empty string.")

    pipeline = model if model is not None else load_trained_model(model_path)
    cleaned_preview = preprocess_text(message)

    # Note: The saved pipeline already begins with TextPreprocessor, so we pass raw [message]
    # to guarantee identical preprocessing behavior during training and inference.
    predicted_label = str(pipeline.predict([message])[0])

    spam_prob: float | None = None
    ham_prob: float | None = None
    predicted_prob: float | None = None

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([message])[0]
        classes = list(pipeline.classes_)
        class_prob_map = {str(cls): float(p) for cls, p in zip(classes, probs)}
        spam_prob = round(class_prob_map.get("spam", 0.0), 4)
        ham_prob = round(class_prob_map.get("ham", 0.0), 4)
        predicted_prob = round(class_prob_map.get(predicted_label, max(probs)), 4)

    return {
        "message": message,
        "cleaned_text": cleaned_preview,
        "prediction": predicted_label,
        "predicted_probability": predicted_prob,
        "spam_probability": spam_prob,
        "ham_probability": ham_prob,
    }


def main() -> None:
    """CLI entrypoint for predicting either a single message or the 5 sample messages."""
    parser = argparse.ArgumentParser(description="Predict SMS Spam or Ham using saved model.")
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="Optional SMS message to classify. If omitted, runs 5 built-in sample messages.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved Joblib model pipeline.",
    )
    args = parser.parse_args()

    loaded_model = load_trained_model(args.model_path)
    messages = [args.message] if args.message else SAMPLE_MESSAGES

    print("=== SMS Spam Detection Predictions ===")
    for idx, sms in enumerate(messages, start=1):
        result = predict_sms(sms, model=loaded_model)
        prob_str = (
            f"{result['predicted_probability'] * 100:.2f}%"
            if result["predicted_probability"] is not None
            else "N/A"
        )
        print(f"\n[{idx}] Message: {result['message']}")
        print(f"    Cleaned Text: {result['cleaned_text']}")
        print(f"    Predicted Class: {result['prediction'].upper()} (Confidence: {prob_str})")
        if result["spam_probability"] is not None:
            print(
                f"    Probabilities -> Ham: {result['ham_probability'] * 100:.2f}% | "
                f"Spam: {result['spam_probability'] * 100:.2f}%"
            )


if __name__ == "__main__":
    main()
