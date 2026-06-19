"""
train.py
--------
Trains and evaluates three classifiers (Logistic Regression, Multinomial
Naive Bayes, and Linear SVM) on TF-IDF features for fake news detection,
then persists the fitted vectorizer + models to disk for the prediction
interface to use.

Usage:
    python -m src.train
    (run from the DeepCheck/ project root)

Requirements:
    data/news.csv must exist with columns: text, label (FAKE/REAL).
    Run data/generate_sample_data.py first if you don't have your own dataset.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_series  # noqa: E402
from src.utils import (  # noqa: E402
    DATA_PATH,
    LOGREG_PATH,
    NAIVE_BAYES_PATH,
    SVM_PATH,
    VECTORIZER_PATH,
    METRICS_PATH,
    BEST_MODEL_INFO_PATH,
    ensure_models_dir,
)

RANDOM_STATE = 42


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Run: python data/generate_sample_data.py to create a demo dataset, "
            "or place your own news.csv (columns: text, label) at that path."
        )
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].str.upper().str.strip()
    df = df[df["label"].isin(["FAKE", "REAL"])]
    return df.reset_index(drop=True)


def build_models():
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, C=10, random_state=RANDOM_STATE
        ),
        "naive_bayes": MultinomialNB(alpha=0.1),
        "svm": LinearSVC(C=1.0, random_state=RANDOM_STATE),
    }


def main():
    print("=" * 60)
    print("DeepCheck — Fake News Detection: Training Pipeline")
    print("=" * 60)

    ensure_models_dir()

    print(f"\n[1/5] Loading data from {DATA_PATH} ...")
    df = load_data(DATA_PATH)
    print(f"      Loaded {len(df)} labeled articles "
          f"({(df['label'] == 'REAL').sum()} REAL / {(df['label'] == 'FAKE').sum()} FAKE)")

    print("\n[2/5] Cleaning text ...")
    df["clean_text"] = clean_series(df["text"])

    print("\n[3/5] Splitting train/test (80/20, stratified) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    print("\n[4/5] Fitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.9,
        min_df=2,
        ngram_range=(1, 2),
        max_features=20000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"      Vocabulary size: {len(vectorizer.vocabulary_)}")

    print("\n[5/5] Training classifiers ...")
    models = build_models()
    results = {}
    fitted_models = {}

    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train_tfidf, y_train)
        elapsed = time.time() - t0

        preds = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, pos_label="REAL")
        report = classification_report(y_test, preds, output_dict=True)
        cm = confusion_matrix(y_test, preds, labels=["FAKE", "REAL"]).tolist()

        results[name] = {
            "accuracy": acc,
            "f1_score": f1,
            "train_time_seconds": round(elapsed, 3),
            "classification_report": report,
            "confusion_matrix": {"labels": ["FAKE", "REAL"], "matrix": cm},
        }
        fitted_models[name] = model

        print(f"      {name:<22} accuracy={acc:.4f}  f1={f1:.4f}  ({elapsed:.2f}s)")

    # Persist vectorizer + models
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(fitted_models["logistic_regression"], LOGREG_PATH)
    joblib.dump(fitted_models["naive_bayes"], NAIVE_BAYES_PATH)
    joblib.dump(fitted_models["svm"], SVM_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best_info = {
        "best_model": best_name,
        "accuracy": results[best_name]["accuracy"],
        "f1_score": results[best_name]["f1_score"],
    }
    with open(BEST_MODEL_INFO_PATH, "w") as f:
        json.dump(best_info, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Best model: {best_name}  (accuracy={best_info['accuracy']:.4f})")
    print(f"Artifacts saved to: {VECTORIZER_PATH.parent}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
