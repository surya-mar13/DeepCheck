"""
app.py
------
Flask web interface for DeepCheck. Lets a user paste/submit a news article
and returns a real-time authenticity assessment (REAL/FAKE) with a confidence
score, plus a side-by-side comparison across all three trained classifiers.

Usage:
    python app/app.py
    Then open http://127.0.0.1:5000 in your browser.

Requires models to already be trained:
    python -m src.train
"""

import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.predict import DeepCheckPredictor  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")

_predictor_cache = {}


def get_predictor(model_name=None):
    key = model_name or "_default"
    if key not in _predictor_cache:
        _predictor_cache[key] = DeepCheckPredictor(model_name=model_name)
    return _predictor_cache[key]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please provide non-empty article text."}), 400

    try:
        predictor = get_predictor()
        result = predictor.predict(text)
        all_models = predictor.predict_all_models(text)
        return jsonify(
            {
                "primary": result,
                "all_models": all_models,
            }
        )
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503


@app.route("/api/health")
def health():
    try:
        get_predictor()
        return jsonify({"status": "ok"})
    except FileNotFoundError:
        return jsonify({"status": "models_not_trained"}), 503


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
