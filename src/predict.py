"""
predict.py
----------
Loads the trained TF-IDF vectorizer + classifiers and provides a simple API
for scoring new, user-submitted news articles for authenticity.

Confidence scores:
  - Logistic Regression & Naive Bayes expose predict_proba -> true probability.
  - LinearSVC has no predict_proba; we convert its decision_function output
    to a pseudo-confidence via a sigmoid squashing for a consistent interface.
"""

import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_text  # noqa: E402
from src.utils import (  # noqa: E402
    MODEL_REGISTRY,
    VECTORIZER_PATH,
    BEST_MODEL_INFO_PATH,
)
import json


class DeepCheckPredictor:
    """Loads trained artifacts once and scores articles for authenticity."""

    def __init__(self, model_name: str = None):
        if not VECTORIZER_PATH.exists():
            raise FileNotFoundError(
                "No trained vectorizer found. Run `python -m src.train` first."
            )

        self.vectorizer = joblib.load(VECTORIZER_PATH)

        if model_name is None:
            model_name = self._load_best_model_name()
        if model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY)}."
            )

        model_path = MODEL_REGISTRY[model_name]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found for '{model_name}'. Run `python -m src.train` first."
            )

        self.model_name = model_name
        self.model = joblib.load(model_path)

    @staticmethod
    def _load_best_model_name() -> str:
        if BEST_MODEL_INFO_PATH.exists():
            with open(BEST_MODEL_INFO_PATH) as f:
                return json.load(f)["best_model"]
        return "logistic_regression"

    def predict(self, text: str) -> dict:
        """
        Score a single article.

        Returns
        -------
        dict with keys: label, confidence, model_used, cleaned_text
        """
        cleaned = clean_text(text)
        if not cleaned.strip():
            return {
                "label": "UNKNOWN",
                "confidence": 0.0,
                "model_used": self.model_name,
                "cleaned_text": cleaned,
                "warning": "Input text was empty after cleaning.",
            }

        X = self.vectorizer.transform([cleaned])

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]
            classes = list(self.model.classes_)
            label = classes[int(np.argmax(proba))]
            confidence = float(np.max(proba))
        else:
            # LinearSVC: use decision_function + sigmoid as pseudo-confidence
            score = self.model.decision_function(X)[0]
            label = self.model.classes_[1] if score > 0 else self.model.classes_[0]
            confidence = float(1 / (1 + np.exp(-abs(score))))

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "model_used": self.model_name,
            "cleaned_text": cleaned,
        }

    def predict_all_models(self, text: str) -> dict:
        """Score the same article with every trained model, for comparison."""
        results = {}
        cleaned = clean_text(text)
        X = self.vectorizer.transform([cleaned])

        for name, path in MODEL_REGISTRY.items():
            if not path.exists():
                continue
            model = joblib.load(path)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]
                classes = list(model.classes_)
                label = classes[int(np.argmax(proba))]
                confidence = float(np.max(proba))
            else:
                score = model.decision_function(X)[0]
                label = model.classes_[1] if score > 0 else model.classes_[0]
                confidence = float(1 / (1 + np.exp(-abs(score))))
            results[name] = {"label": label, "confidence": round(confidence, 4)}

        return results


if __name__ == "__main__":
    predictor = DeepCheckPredictor()
    sample = (
        "SHOCKING: Leaked documents reveal a massive cover-up about a hidden "
        "cure being suppressed! Share this before it gets taken down!!!"
    )
    print(predictor.predict(sample))
