"""
preprocess.py
--------------
Text cleaning utilities for the DeepCheck fake news detection pipeline.

Avoids external downloads (e.g. NLTK corpora) so the pipeline runs fully
offline. Stop-word removal is handled later by scikit-learn's built-in
TfidfVectorizer(stop_words="english") rather than here, to keep this module
dependency-light.
"""

import re
import string


_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")


def clean_text(text: str) -> str:
    """
    Normalize a raw news article / headline string for vectorization:
      - lowercase
      - strip URLs and HTML tags
      - remove punctuation and non-alphabetic characters
      - collapse repeated whitespace

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    str
        Cleaned text, ready for TF-IDF vectorization.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.digits))
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_series(series):
    """Apply clean_text to a pandas Series of raw article text."""
    return series.astype(str).apply(clean_text)


if __name__ == "__main__":
    sample = "BREAKING!!! Visit http://fake-news.example/click for the SHOCKING truth <b>now</b>."
    print(clean_text(sample))
