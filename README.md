# DeepCheck

**AI-powered fake news detection system.** DeepCheck uses TF-IDF vectorization
and three Scikit-learn classifiers — Logistic Regression, Naive Bayes, and
Linear SVM — to assess whether a news article is likely REAL or FAKE, and
returns a confidence score in real time through both a web interface and a
CLI.

```
Python · NLP · Machine Learning · Scikit-learn · Flask
```

---

## ✨ Features

- **TF-IDF + classical ML pipeline** — unigram/bigram TF-IDF features feed
  three interchangeable classifiers (Logistic Regression, Multinomial Naive
  Bayes, Linear SVM).
- **Model comparison out of the box** — every prediction is scored by all
  three models side by side, plus a "best model" pick based on held-out
  accuracy.
- **Real-time prediction interface** — a Flask web app where a user pastes
  an article and gets an instant authenticity verdict with a confidence
  meter, styled as a "wire room" authenticity desk.
- **CLI mode** — for quick checks or scripting, without spinning up a server.
- **Reproducible offline pipeline** — no external downloads required; a
  synthetic sample dataset and generator script are included so the whole
  pipeline runs end to end out of the box.
- **Tested** — unit + integration tests for preprocessing and prediction
  (`pytest`).

---

## 📁 Project structure

```
DeepCheck/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── generate_sample_data.py   # builds a synthetic demo dataset
│   └── news.csv                  # generated demo dataset (text, label)
├── src/
│   ├── preprocess.py              # text cleaning utilities
│   ├── train.py                   # trains + saves all 3 classifiers
│   ├── predict.py                 # DeepCheckPredictor: inference API
│   ├── evaluate.py                # prints saved metrics / confusion matrices
│   └── utils.py                   # shared paths & constants
├── app/
│   ├── app.py                     # Flask web app (prediction interface)
│   ├── cli.py                     # terminal prediction interface
│   ├── templates/index.html
│   └── static/{style.css, app.js}
├── models/                        # trained artifacts (generated, gitignored)
├── notebooks/
│   └── exploration.ipynb          # EDA + step-by-step pipeline walkthrough
└── tests/
    ├── test_preprocess.py
    └── test_predict.py
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the demo dataset (synthetic, offline, ~600 articles)
python data/generate_sample_data.py

# 3. Train all three classifiers (TF-IDF + LogReg / Naive Bayes / SVM)
python -m src.train

# 4a. Run the web prediction interface
python app/app.py
# then open http://127.0.0.1:5000

# 4b. ...or use the CLI instead
python app/cli.py "Paste an article or headline here"
python app/cli.py            # interactive mode
```

Run the test suite at any point with:

```bash
python -m pytest tests/ -v
```

Print a metrics summary (accuracy, F1, confusion matrices per model) without
retraining:

```bash
python -m src.evaluate
```

---

## 🧠 How it works

1. **Preprocessing** (`src/preprocess.py`) — lowercases text, strips URLs and
   HTML, removes digits/punctuation, and collapses whitespace. Stop-word
   removal is handled by `TfidfVectorizer(stop_words="english")` to avoid
   any external corpus downloads.
2. **Feature extraction** — `TfidfVectorizer` with unigrams + bigrams
   (`ngram_range=(1, 2)`), `max_features=20000`, and `min_df=2` / `max_df=0.9`
   to drop overly rare or overly common terms.
3. **Modeling** (`src/train.py`) — trains three classifiers on an 80/20
   stratified split:
   - `LogisticRegression(C=10, max_iter=1000)`
   - `MultinomialNB(alpha=0.1)`
   - `LinearSVC(C=1.0)`

   Each model's accuracy, F1 score, classification report, and confusion
   matrix are saved to `models/metrics.json`; the highest-accuracy model is
   recorded in `models/best_model.json` and used by default at inference
   time.
4. **Inference** (`src/predict.py`) — `DeepCheckPredictor` loads the saved
   vectorizer + model(s) once and exposes `.predict(text)` (single best
   model) and `.predict_all_models(text)` (all three, for comparison).
   Confidence comes from `predict_proba` for Logistic Regression / Naive
   Bayes; `LinearSVC` has no native probability output, so its
   `decision_function` margin is passed through a sigmoid to produce a
   comparable confidence score.
5. **Interfaces** — `app/app.py` (Flask, JSON API + web UI) and `app/cli.py`
   (terminal) both sit on top of the same `DeepCheckPredictor`.

---

## 📊 About the dataset & accuracy

The repository ships with a **synthetic** demo dataset
(`data/generate_sample_data.py` → `data/news.csv`, ~600 articles) so the
entire pipeline — training, evaluation, and both interfaces — works
immediately with no external downloads or API keys. Because the synthetic
REAL/FAKE templates are stylistically distinct, accuracy on this demo set is
very high (often ~100%), which mainly demonstrates that the pipeline is
wired correctly end to end, not real-world performance.

**For production-grade results** (the 90%+ accuracy referenced in the
project goals), replace `data/news.csv` with a real, larger labeled corpus —
for example the
[Fake and Real News Dataset on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
Combine its `True.csv` / `Fake.csv` into a single CSV with columns
`text, label` (label values `REAL` / `FAKE`) and save it to
`data/news.csv`, then re-run:

```bash
python -m src.train
python -m src.evaluate
```

---

## 🛠 Tech stack

| Layer            | Tool                                   |
|-------------------|-----------------------------------------|
| Language          | Python 3.10+                            |
| NLP / Features    | Scikit-learn `TfidfVectorizer`          |
| Models            | Logistic Regression, Multinomial Naive Bayes, Linear SVM |
| Persistence       | `joblib`                                |
| Web interface     | Flask, vanilla HTML/CSS/JS              |
| Testing           | `pytest`                                |

---

## 🗺 Possible extensions

- Swap TF-IDF for word embeddings (Word2Vec, GloVe) or a transformer encoder.
- Add metadata features (publisher, author, posting time, source domain).
- Calibrate `LinearSVC` confidence with `CalibratedClassifierCV` instead of
  a sigmoid approximation.
- Add a browser extension or REST client that scores articles directly from
  a URL.
- Containerize with Docker and deploy the Flask app behind a production WSGI
  server (gunicorn/uwsgi).

---

## License

MIT — use freely, attribution appreciated.
