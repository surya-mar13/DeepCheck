"""
cli.py
------
Lightweight command-line prediction interface for DeepCheck, for users who
prefer the terminal over the web UI. Supports a single one-off check or an
interactive REPL loop.

Usage:
    python app/cli.py "Some article text to check"
    python app/cli.py            # launches interactive mode
    python app/cli.py --model naive_bayes "Some article text"
"""

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.predict import DeepCheckPredictor  # noqa: E402

BANNER = r"""
 ____                  ____ _               _
|  _ \  ___  ___ _ __ / ___| |__   ___  ___| | __
| | | |/ _ \/ _ \ '_ \| |   | '_ \ / _ \/ __| |/ /
| |_| |  __/  __/ |_) | |___| | | |  __/ (__|   <
|____/ \___|\___| .__/ \____|_| |_|\___|\___|_|\_\
                |_|        terminal authenticity check
"""


def print_result(text, result):
    bar_len = 30
    filled = int(result["confidence"] * bar_len)
    bar = "█" * filled + "░" * (bar_len - filled)
    verdict_color = "\033[92m" if result["label"] == "REAL" else "\033[91m"
    reset = "\033[0m"

    print("\n" + "-" * 60)
    print(textwrap.fill(f'"{text.strip()}"', width=60))
    print("-" * 60)
    print(f"Verdict:    {verdict_color}{result['label']}{reset}")
    print(f"Confidence: {bar} {result['confidence']*100:.1f}%")
    print(f"Model used: {result['model_used']}")
    print("-" * 60)


def run_once(predictor, text, model_name):
    result = predictor.predict(text)
    print_result(text, result)


def run_interactive(predictor):
    print(BANNER)
    print("Paste an article (or 'quit' to exit). Press Enter twice to submit.\n")
    while True:
        lines = []
        try:
            line = input(">> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if line.strip().lower() in ("quit", "exit"):
            print("Goodbye.")
            break

        while line.strip() != "":
            lines.append(line)
            try:
                line = input(".. ")
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                return

        text = " ".join(lines).strip()
        if not text:
            continue
        result = predictor.predict(text)
        print_result(text, result)


def main():
    parser = argparse.ArgumentParser(
        description="DeepCheck — check a news article's authenticity from the terminal."
    )
    parser.add_argument("text", nargs="*", help="Article text to check (omit for interactive mode)")
    parser.add_argument(
        "--model",
        choices=["logistic_regression", "naive_bayes", "svm"],
        default=None,
        help="Which trained model to use (default: best model from training)",
    )
    args = parser.parse_args()

    try:
        predictor = DeepCheckPredictor(model_name=args.model)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    if args.text:
        run_once(predictor, " ".join(args.text), args.model)
    else:
        run_interactive(predictor)


if __name__ == "__main__":
    main()
