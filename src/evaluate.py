"""
evaluate.py
-----------
Prints a side-by-side comparison of the trained models' performance using
the metrics.json produced by train.py. Run this after training to get a
human-readable summary instead of re-running training.

Usage:
    python -m src.evaluate
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import METRICS_PATH, BEST_MODEL_INFO_PATH  # noqa: E402


def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"No metrics found at {METRICS_PATH}. Run `python -m src.train` first."
        )
    with open(METRICS_PATH) as f:
        return json.load(f)


def print_confusion_matrix(name, cm_data):
    labels = cm_data["labels"]
    matrix = cm_data["matrix"]
    print(f"\n  Confusion matrix ({name}):")
    print(f"                 predicted")
    print(f"               {labels[0]:>6} {labels[1]:>6}")
    for i, row_label in enumerate(labels):
        row = matrix[i]
        print(f"  actual {row_label:>6} {row[0]:>6} {row[1]:>6}")


def main():
    metrics = load_metrics()

    print("=" * 64)
    print("DeepCheck — Model Evaluation Summary")
    print("=" * 64)
    print(f"\n{'Model':<22}{'Accuracy':>12}{'F1 (REAL)':>14}{'Train time':>14}")
    print("-" * 64)
    for name, m in metrics.items():
        print(
            f"{name:<22}{m['accuracy']*100:>11.2f}%{m['f1_score']*100:>13.2f}%"
            f"{m['train_time_seconds']:>12.3f}s"
        )

    for name, m in metrics.items():
        print_confusion_matrix(name, m["confusion_matrix"])

    if BEST_MODEL_INFO_PATH.exists():
        with open(BEST_MODEL_INFO_PATH) as f:
            best = json.load(f)
        print("\n" + "=" * 64)
        print(f"Best model overall: {best['best_model']} "
              f"(accuracy={best['accuracy']*100:.2f}%)")
        print("=" * 64)


if __name__ == "__main__":
    main()
