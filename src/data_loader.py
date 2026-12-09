"""Dataset download, loading, inspection, and cleaning utilities for UCI SMS Spam Collection."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_ZIP_PATH = DEFAULT_RAW_DIR / "sms_spam_collection.zip"
DEFAULT_DATA_FILE = DEFAULT_RAW_DIR / "SMSSpamCollection"


def download_dataset(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    url: str = UCI_DATASET_URL,
    force_download: bool = False,
    timeout: int = 30,
) -> Path:
    """Download and extract the official UCI SMS Spam Collection dataset.

    Args:
        raw_dir: Directory where the zip archive and extracted file are stored.
        url: Official UCI dataset archive URL.
        force_download: If True, re-download even if the extracted file exists.
        timeout: Network timeout in seconds.

    Returns:
        Path to the extracted ``SMSSpamCollection`` file.

    Raises:
        RuntimeError: If downloading or extracting the dataset fails.
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    zip_path = raw_path / "sms_spam_collection.zip"
    extracted_file = raw_path / "SMSSpamCollection"

    if extracted_file.exists() and not force_download:
        logger.info("Dataset already exists at %s", extracted_file)
        return extracted_file

    try:
        logger.info("Downloading UCI SMS Spam Collection from %s ...", url)
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "SWYNEX-SMS-Spam-Detection/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            zip_bytes = response.read()
        zip_path.write_bytes(zip_bytes)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Failed to download dataset from {url}. Check your internet connection."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to save dataset archive to {zip_path}.") from exc

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(raw_path)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"Downloaded archive at {zip_path} is corrupted or invalid."
        ) from exc

    if not extracted_file.exists():
        raise RuntimeError(
            f"Expected file 'SMSSpamCollection' not found after extracting to {raw_path}."
        )

    logger.info("Dataset successfully downloaded and extracted to %s", extracted_file)
    return extracted_file


def load_raw_dataset(
    data_path: Path | str | None = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load the UCI SMS Spam Collection into a pandas DataFrame.

    Args:
        data_path: Optional explicit path to ``SMSSpamCollection``.
        auto_download: Download automatically if the file is missing.

    Returns:
        DataFrame with columns ``['label', 'message']``.
    """
    target_path = Path(data_path) if data_path else DEFAULT_DATA_FILE

    if not target_path.exists():
        if auto_download and data_path is None:
            target_path = download_dataset()
        else:
            raise FileNotFoundError(f"Dataset file not found: {target_path}")

    df = pd.read_csv(
        target_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        keep_default_na=False,
    )
    # Normalize any unexpected empty strings into missing values only if truly empty
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structural summary statistics for the SMS dataset."""
    total_records = int(len(df))
    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    empty_messages = int((df["message"].str.strip() == "").sum())
    duplicate_records = int(df.duplicated(subset=["label", "message"]).sum())

    label_counts = {str(k): int(v) for k, v in df["label"].value_counts().items()}
    label_percentages = {
        str(k): round(float(v) * 100.0, 2)
        for k, v in df["label"].value_counts(normalize=True).items()
    }

    return {
        "total_records": total_records,
        "columns": list(df.columns),
        "missing_values": missing_values,
        "empty_messages": empty_messages,
        "duplicate_records": duplicate_records,
        "label_counts": label_counts,
        "label_percentages": label_percentages,
    }


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove missing/empty messages and duplicate rows from the dataset.

    Args:
        df: Raw DataFrame with ``label`` and ``message`` columns.

    Returns:
        Tuple of (cleaned DataFrame, cleaning summary counts).
    """
    initial_count = len(df)
    cleaned = df.copy()
    cleaned = cleaned.dropna(subset=["label", "message"])
    cleaned = cleaned[cleaned["message"].str.strip() != ""]
    after_missing = len(cleaned)

    cleaned = cleaned.drop_duplicates(subset=["label", "message"], keep="first")
    cleaned = cleaned.reset_index(drop=True)
    final_count = len(cleaned)

    stats = {
        "initial_records": int(initial_count),
        "removed_missing_or_empty": int(initial_count - after_missing),
        "removed_duplicates": int(after_missing - final_count),
        "final_records": int(final_count),
    }
    return cleaned, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raw_df = load_raw_dataset(auto_download=True)
    raw_summary = inspect_dataset(raw_df)
    cleaned_df, cleaning_stats = clean_dataset(raw_df)
    clean_summary = inspect_dataset(cleaned_df)

    print("=== UCI SMS Spam Collection: Raw Dataset Summary ===")
    for key, value in raw_summary.items():
        print(f"  {key}: {value}")

    print("\n=== Cleaning Summary ===")
    for key, value in cleaning_stats.items():
        print(f"  {key}: {value}")

    print("\n=== Cleaned Dataset Summary ===")
    for key, value in clean_summary.items():
        print(f"  {key}: {value}")
