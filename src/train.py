"""Training, cross-validation comparison, evaluation, and model export for SMS Spam Detection."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.data_loader import clean_dataset, inspect_dataset, load_raw_dataset
from src.preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
BEST_MODEL_PATH = MODELS_DIR / "best_spam_classifier.joblib"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
REPORT_TXT_PATH = REPORTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"


def build_pipeline(
    classifier: Any,
    remove_stopwords: bool = False,
    use_lemmatization: bool = False,
    analyzer: str = "word",
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> Pipeline:
    """Build an end-to-end preprocessing -> TF-IDF -> classifier Scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                TextPreprocessor(
                    remove_stopwords=remove_stopwords,
                    use_lemmatization=use_lemmatization,
                ),
            ),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer=analyzer,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    sublinear_tf=sublinear_tf,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def run_preprocessing_and_ngram_experiments(
    X_train: pd.Series,
    y_train: pd.Series,
) -> list[dict[str, Any]]:
    """Compare preprocessing and TF-IDF n-gram options using 5-fold stratified CV on train set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y_train_binary = (y_train == "spam").astype(int)

    configs = [
        {
            "name": "Word (1,2), keep stopwords, no lemmatization",
            "remove_stopwords": False,
            "use_lemmatization": False,
            "analyzer": "word",
            "ngram_range": (1, 2),
        },
        {
            "name": "Word (1,2), remove stopwords, no lemmatization",
            "remove_stopwords": True,
            "use_lemmatization": False,
            "analyzer": "word",
            "ngram_range": (1, 2),
        },
        {
            "name": "Word (1,2), remove stopwords + lemmatization",
            "remove_stopwords": True,
            "use_lemmatization": True,
            "analyzer": "word",
            "ngram_range": (1, 2),
        },
        {
            "name": "Word (1,1) unigrams only, keep stopwords",
            "remove_stopwords": False,
            "use_lemmatization": False,
            "analyzer": "word",
            "ngram_range": (1, 1),
        },
        {
            "name": "Char_wb (3,5) character n-grams",
            "remove_stopwords": False,
            "use_lemmatization": False,
            "analyzer": "char_wb",
            "ngram_range": (3, 5),
        },
    ]

    results: list[dict[str, Any]] = []
    for cfg in configs:
        nb_pipe = build_pipeline(
            MultinomialNB(alpha=0.1),
            remove_stopwords=cfg["remove_stopwords"],
            use_lemmatization=cfg["use_lemmatization"],
            analyzer=cfg["analyzer"],
            ngram_range=cfg["ngram_range"],
        )
        lr_pipe = build_pipeline(
            LogisticRegression(
                max_iter=1000,
                C=5.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            remove_stopwords=cfg["remove_stopwords"],
            use_lemmatization=cfg["use_lemmatization"],
            analyzer=cfg["analyzer"],
            ngram_range=cfg["ngram_range"],
        )

        nb_scores = cross_val_score(nb_pipe, X_train, y_train_binary, cv=cv, scoring="f1")
        lr_scores = cross_val_score(lr_pipe, X_train, y_train_binary, cv=cv, scoring="f1")

        results.append(
            {
                "configuration": cfg["name"],
                "nb_cv_spam_f1_mean": round(float(np.mean(nb_scores)), 4),
                "lr_cv_spam_f1_mean": round(float(np.mean(lr_scores)), 4),
            }
        )

    return results


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    labels = ["ham", "spam"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_text = classification_report(y_test, y_pred, labels=labels, digits=4)

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "spam_precision": round(
            float(precision_score(y_test, y_pred, pos_label="spam")), 4
        ),
        "spam_recall": round(float(recall_score(y_test, y_pred, pos_label="spam")), 4),
        "spam_f1": round(float(f1_score(y_test, y_pred, pos_label="spam")), 4),
        "ham_precision": round(
            float(precision_score(y_test, y_pred, pos_label="ham")), 4
        ),
        "ham_recall": round(float(recall_score(y_test, y_pred, pos_label="ham")), 4),
        "ham_f1": round(float(f1_score(y_test, y_pred, pos_label="ham")), 4),
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
            "tn_ham_as_ham": tn,
            "fp_ham_as_spam": fp,
            "fn_spam_as_ham": fn,
            "tp_spam_as_spam": tp,
        },
        "classification_report": report_text,
    }


def save_confusion_matrix_plot(
    evaluations: list[dict[str, Any]],
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Plot side-by-side confusion matrices for all evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(evaluations), figsize=(12, 5))
    if len(evaluations) == 1:
        axes = [axes]

    for ax, eval_result in zip(axes, evaluations):
        cm = np.array(eval_result["confusion_matrix"]["matrix"])
        labels = ["Ham", "Spam"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(
            f"{eval_result['model_name']}\n(Spam F1 = {eval_result['spam_f1']:.4f})",
            fontsize=12,
            pad=10,
        )
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("Actual Label", fontsize=11)

    fig.suptitle(
        "Confusion Matrix Comparison on Test Set (20% Stratified Split)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_eda_charts(df: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> dict[str, Path]:
    """Generate and save core EDA visualizations into the reports directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    eda_df = df.copy()
    eda_df["char_length"] = eda_df["message"].str.len()
    eda_df["word_count"] = eda_df["message"].str.split().str.len()

    # 1. Class distribution plot
    class_dist_path = output_dir / "eda_class_distribution.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = eda_df["label"].value_counts()
    palette = {"ham": "#2E86AB", "spam": "#E05A47"}
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=palette,
        legend=False,
        ax=ax,
    )
    total = len(eda_df)
    for idx, (label, count) in enumerate(counts.items()):
        pct = (count / total) * 100
        ax.text(idx, count + 60, f"{count} ({pct:.2f}%)", ha="center", fontweight="bold")
    ax.set_title("SMS Class Distribution (Cleaned UCI Dataset)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Message Class", fontsize=11)
    ax.set_ylabel("Number of Messages", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    fig.savefig(class_dist_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Message length distribution & average comparison
    length_dist_path = output_dir / "eda_message_length.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, color in palette.items():
        subset = eda_df[eda_df["label"] == label]
        sns.histplot(
            subset["char_length"],
            bins=40,
            kde=True,
            color=color,
            label=f"{label.title()} (mean={subset['char_length'].mean():.1f})",
            alpha=0.5,
            ax=axes[0],
        )
    axes[0].set_title("Message Character Length Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Character Length", fontsize=11)
    axes[0].set_ylabel("Frequency", fontsize=11)
    axes[0].set_xlim(0, 400)
    axes[0].legend()

    avg_lengths = eda_df.groupby("label")[["char_length", "word_count"]].mean().reset_index()
    sns.barplot(
        data=avg_lengths,
        x="label",
        y="char_length",
        hue="label",
        palette=palette,
        legend=False,
        ax=axes[1],
    )
    for idx, row in avg_lengths.iterrows():
        axes[1].text(
            idx,
            row["char_length"] + 2,
            f"{row['char_length']:.1f} chars\n({row['word_count']:.1f} words)",
            ha="center",
            fontweight="bold",
        )
    axes[1].set_title("Average Message Length: Ham vs Spam", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Message Class", fontsize=11)
    axes[1].set_ylabel("Average Character Length", fontsize=11)
    axes[1].set_ylim(0, avg_lengths["char_length"].max() * 1.22)
    plt.tight_layout()
    fig.savefig(length_dist_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Most frequent words in Ham vs Spam (removing common stop words for readability)
    from collections import Counter
    from src.preprocessing import _get_english_stopwords, preprocess_text

    stop_words = _get_english_stopwords()
    top_words_path = output_dir / "eda_top_words.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, cls, color in zip(axes, ("ham", "spam"), ("#2E86AB", "#E05A47")):
        tokens: list[str] = []
        for msg in eda_df.loc[eda_df["label"] == cls, "message"]:
            cleaned = preprocess_text(msg)
            tokens.extend(
                tok for tok in cleaned.split() if tok not in stop_words and len(tok) > 1
            )
        common = Counter(tokens).most_common(15)
        words = [item[0] for item in reversed(common)]
        freqs = [item[1] for item in reversed(common)]
        ax.barh(words, freqs, color=color)
        ax.set_title(f"Top 15 Frequent Words in {cls.title()} SMS", fontsize=12, fontweight="bold")
        ax.set_xlabel("Frequency", fontsize=11)
        ax.set_ylabel("Word", fontsize=11)

    plt.tight_layout()
    fig.savefig(top_words_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "class_distribution": class_dist_path,
        "message_length": length_dist_path,
        "top_words": top_words_path,
    }


def train_and_evaluate(save_artifacts: bool = True) -> dict[str, Any]:
    """Execute the full training, comparison, and evaluation pipeline."""
    raw_df = load_raw_dataset(auto_download=True)
    raw_summary = inspect_dataset(raw_df)
    cleaned_df, cleaning_stats = clean_dataset(raw_df)
    clean_summary = inspect_dataset(cleaned_df)

    # Message length statistics for reporting
    eda_df = cleaned_df.copy()
    eda_df["char_length"] = eda_df["message"].str.len()
    eda_df["word_count"] = eda_df["message"].str.split().str.len()
    length_stats = {}
    for cls in ("ham", "spam"):
        sub = eda_df[eda_df["label"] == cls]
        length_stats[cls] = {
            "avg_char_length": round(float(sub["char_length"].mean()), 2),
            "median_char_length": round(float(sub["char_length"].median()), 2),
            "avg_word_count": round(float(sub["word_count"].mean()), 2),
        }

    X = cleaned_df["message"]
    y = cleaned_df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv_experiments = run_preprocessing_and_ngram_experiments(X_train, y_train)

    # Train final candidate models using char_wb (3, 5) TF-IDF selected via 5-fold CV
    # (captures SMS abbreviations, obfuscated words, numbers, and subword spam cues)
    candidates = {
        "Multinomial Naive Bayes": build_pipeline(
            MultinomialNB(alpha=0.1),
            remove_stopwords=False,
            use_lemmatization=False,
            analyzer="char_wb",
            ngram_range=(3, 5),
        ),
        "Logistic Regression": build_pipeline(
            LogisticRegression(
                max_iter=1000,
                C=5.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            remove_stopwords=False,
            use_lemmatization=False,
            analyzer="char_wb",
            ngram_range=(3, 5),
        ),
    }

    evaluations: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        evaluations.append(evaluate_model(name, pipe, X_test, y_test))

    # Select best model strictly by Spam-class F1-score
    best_eval = max(evaluations, key=lambda item: item["spam_f1"])
    best_model_name = best_eval["model_name"]
    best_pipeline = fitted_pipelines[best_model_name]

    results_payload: dict[str, Any] = {
        "dataset": {
            "source": "UCI SMS Spam Collection",
            "url": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
            "raw_summary": raw_summary,
            "cleaning_stats": cleaning_stats,
            "clean_summary": clean_summary,
            "length_stats": length_stats,
        },
        "split": {
            "test_size": TEST_SIZE,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "train_label_counts": {
                str(k): int(v) for k, v in y_train.value_counts().items()
            },
            "test_label_counts": {
                str(k): int(v) for k, v in y_test.value_counts().items()
            },
        },
        "cv_preprocessing_ngram_experiments": cv_experiments,
        "models": evaluations,
        "selection_criterion": "Spam-class F1-score",
        "best_model": best_model_name,
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_pipeline, BEST_MODEL_PATH)
        save_confusion_matrix_plot(evaluations, CONFUSION_MATRIX_PATH)
        generate_eda_charts(cleaned_df, REPORTS_DIR)

        with METRICS_JSON_PATH.open("w", encoding="utf-8") as fh:
            json.dump(results_payload, fh, indent=2)

        report_lines = [
            "SMS SPAM DETECTION - MODEL EVALUATION REPORT",
            "=" * 60,
            f"Dataset: UCI SMS Spam Collection (Cleaned: {clean_summary['total_records']} records)",
            f"Train / Test Split: {len(X_train)} train / {len(X_test)} test (Stratified 80:20, seed={RANDOM_STATE})",
            f"Selection Metric: Spam-class F1-score",
            f"Selected Best Model: {best_model_name} (Spam F1 = {best_eval['spam_f1']:.4f})",
            "",
            "MODEL COMPARISON TABLE",
            "-" * 60,
            f"{'Model':<26} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'Spam F1':>9}",
        ]
        for ev in evaluations:
            report_lines.append(
                f"{ev['model_name']:<26} "
                f"{ev['accuracy']:>9.4f} "
                f"{ev['spam_precision']:>10.4f} "
                f"{ev['spam_recall']:>8.4f} "
                f"{ev['spam_f1']:>9.4f}"
            )
        report_lines.append("")

        for ev in evaluations:
            cm_info = ev["confusion_matrix"]
            report_lines.extend(
                [
                    f"--- {ev['model_name']} ---",
                    ev["classification_report"].strip(),
                    (
                        f"Confusion Matrix Counts -> TN (Ham->Ham): {cm_info['tn_ham_as_ham']}, "
                        f"FP (Ham->Spam): {cm_info['fp_ham_as_spam']}, "
                        f"FN (Spam->Ham): {cm_info['fn_spam_as_ham']}, "
                        f"TP (Spam->Spam): {cm_info['tp_spam_as_spam']}"
                    ),
                    "",
                ]
            )

        REPORT_TXT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
        logger.info("Saved best model to %s", BEST_MODEL_PATH)
        logger.info("Saved evaluation reports to %s", REPORTS_DIR)

    return results_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = train_and_evaluate(save_artifacts=True)
    print(f"\nBest Model Selected: {summary['best_model']}")
    print("\nTest Set Comparison:")
    for model_res in summary["models"]:
        print(
            f"  - {model_res['model_name']}: "
            f"Accuracy={model_res['accuracy']:.4f}, "
            f"Spam Precision={model_res['spam_precision']:.4f}, "
            f"Spam Recall={model_res['spam_recall']:.4f}, "
            f"Spam F1={model_res['spam_f1']:.4f}"
        )
