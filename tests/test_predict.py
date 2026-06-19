"""
test_predict.py
----------------
Integration tests for src/predict.py. Requires trained model artifacts to
exist (run `python -m src.train` first) — tests are skipped gracefully if
they don't.

Run with:
    python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import VECTORIZER_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(
    not VECTORIZER_PATH.exists(),
    reason="Trained models not found — run `python -m src.train` first.",
)


@pytest.fixture(scope="module")
def predictor():
    from src.predict import DeepCheckPredictor
    return DeepCheckPredictor()


def test_predict_returns_expected_keys(predictor):
    result = predictor.predict("Some news article text about the city council.")
    assert set(result.keys()) >= {"label", "confidence", "model_used", "cleaned_text"}


def test_predict_label_is_valid(predictor):
    result = predictor.predict("Some news article text about the city council.")
    assert result["label"] in {"REAL", "FAKE"}


def test_confidence_in_valid_range(predictor):
    result = predictor.predict("Some news article text about the city council.")
    assert 0.0 <= result["confidence"] <= 1.0


def test_empty_text_returns_unknown(predictor):
    result = predictor.predict("   ")
    assert result["label"] == "UNKNOWN"


def test_predict_all_models_returns_all_three(predictor):
    results = predictor.predict_all_models("Some article text to check.")
    assert set(results.keys()) == {"logistic_regression", "naive_bayes", "svm"}
    for r in results.values():
        assert r["label"] in {"REAL", "FAKE"}
        assert 0.0 <= r["confidence"] <= 1.0
