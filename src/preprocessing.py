"""Text preprocessing utilities and Scikit-learn transformer for SMS messages."""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.base import BaseEstimator, TransformerMixin

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
except ImportError:  # pragma: no cover - optional fallback if nltk is unavailable
    nltk = None
    stopwords = None
    WordNetLemmatizer = None

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", flags=re.IGNORECASE)
# Replace punctuation and symbols with spaces while preserving alphanumeric tokens
NON_ALPHANUM_PATTERN = re.compile(r"[^a-z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

_DEFAULT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with",
}


_STOPWORDS_CACHE: set[str] | None = None
_LEMMATIZER_CACHE: WordNetLemmatizer | None = None
_LEMMATIZER_CHECKED = False


def _get_english_stopwords() -> set[str]:
    """Return cached English stop words via NLTK if available, otherwise a small fallback."""
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is not None:
        return _STOPWORDS_CACHE

    if stopwords is not None:
        try:
            _STOPWORDS_CACHE = set(stopwords.words("english"))
            return _STOPWORDS_CACHE
        except LookupError:
            if nltk is not None:
                try:
                    nltk.download("stopwords", quiet=True)
                    _STOPWORDS_CACHE = set(stopwords.words("english"))
                    return _STOPWORDS_CACHE
                except Exception:
                    pass
    _STOPWORDS_CACHE = _DEFAULT_STOPWORDS
    return _STOPWORDS_CACHE


def _get_lemmatizer() -> WordNetLemmatizer | None:
    """Return a cached WordNetLemmatizer if NLTK WordNet data is available."""
    global _LEMMATIZER_CACHE, _LEMMATIZER_CHECKED
    if _LEMMATIZER_CHECKED:
        return _LEMMATIZER_CACHE

    _LEMMATIZER_CHECKED = True
    if WordNetLemmatizer is None:
        return None
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("messages")
        _LEMMATIZER_CACHE = lemmatizer
        return _LEMMATIZER_CACHE
    except LookupError:
        if nltk is not None:
            try:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
                lemmatizer = WordNetLemmatizer()
                lemmatizer.lemmatize("messages")
                _LEMMATIZER_CACHE = lemmatizer
                return _LEMMATIZER_CACHE
            except Exception:
                return None
    return None


def preprocess_text(
    text: str,
    remove_stopwords: bool = False,
    use_lemmatization: bool = False,
) -> str:
    """Clean and normalize a single SMS message for NLP feature extraction.

    Steps applied:
    1. Convert text to lowercase.
    2. Normalize URLs and email addresses into descriptive tokens (``urltoken``, ``emailtoken``).
    3. Remove unnecessary special characters and punctuation by replacing non-alphanumeric
       characters with spaces so adjacent words do not merge.
    4. Collapse repeated whitespace into single spaces and strip ends.
    5. Tokenize on whitespace and optionally apply stop-word removal / lemmatization.

    Args:
        text: Raw SMS string.
        remove_stopwords: Whether to drop English stop words.
        use_lemmatization: Whether to lemmatize tokens with NLTK WordNetLemmatizer.

    Returns:
        Normalized clean text string ready for TF-IDF vectorization.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    cleaned = text.lower()
    cleaned = URL_PATTERN.sub(" urltoken ", cleaned)
    cleaned = EMAIL_PATTERN.sub(" emailtoken ", cleaned)
    cleaned = NON_ALPHANUM_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    if not remove_stopwords and not use_lemmatization:
        return cleaned

    tokens = cleaned.split()
    if remove_stopwords:
        stop_words = _get_english_stopwords()
        tokens = [token for token in tokens if token not in stop_words]

    if use_lemmatization:
        lemmatizer = _get_lemmatizer()
        if lemmatizer is not None:
            tokens = [lemmatizer.lemmatize(token) for token in tokens]

    return " ".join(tokens)


def tokenize_text(text: str) -> list[str]:
    """Tokenize preprocessed SMS text into individual word tokens."""
    normalized = preprocess_text(text)
    return normalized.split() if normalized else []


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that applies ``preprocess_text`` to an iterable."""

    def __init__(
        self,
        remove_stopwords: bool = False,
        use_lemmatization: bool = False,
    ) -> None:
        self.remove_stopwords = remove_stopwords
        self.use_lemmatization = use_lemmatization

    def fit(self, X: Iterable[str], y: object = None) -> "TextPreprocessor":
        """Stateless transformer; returns self for pipeline compatibility."""
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        """Preprocess each SMS string in ``X``."""
        return [
            preprocess_text(
                item,
                remove_stopwords=self.remove_stopwords,
                use_lemmatization=self.use_lemmatization,
            )
            for item in X
        ]
