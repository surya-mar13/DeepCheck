"""
utils.py
--------
Shared constants and helper functions used across the DeepCheck pipeline.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "news.csv"
MODELS_DIR = ROOT_DIR / "models"

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
LOGREG_PATH = MODELS_DIR / "logistic_regression.joblib"
NAIVE_BAYES_PATH = MODELS_DIR / "naive_bayes.joblib"
SVM_PATH = MODELS_DIR / "svm.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
BEST_MODEL_INFO_PATH = MODELS_DIR / "best_model.json"

MODEL_REGISTRY = {
    "logistic_regression": LOGREG_PATH,
    "naive_bayes": NAIVE_BAYES_PATH,
    "svm": SVM_PATH,
}

LABELS = ["FAKE", "REAL"]


def ensure_models_dir():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
