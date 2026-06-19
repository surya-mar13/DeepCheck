"""
generate_sample_data.py
------------------------
Generates a small SYNTHETIC sample dataset of "real" and "fake" news articles
so the DeepCheck pipeline can be trained and tested end-to-end without any
external downloads.

This is a DEMO dataset only. For production-grade accuracy (90%+, as
referenced in the project description), replace data/news.csv with a real,
labeled corpus such as the "Fake and Real News Dataset" on Kaggle
(https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset),
combine its True.csv / Fake.csv into a single file with columns
[text, label] (label = REAL/FAKE), and save it as data/news.csv.

Usage:
    python generate_sample_data.py
"""

import csv
import random
from pathlib import Path

random.seed(42)

# --- Building blocks for synthetic REAL (factual, neutral, sourced) news ---
REAL_SUBJECTS = [
    "the central bank", "the city council", "researchers at the university",
    "the health ministry", "the transportation department", "the trade commission",
    "local election officials", "the national weather service", "the school board",
    "the state legislature", "the supreme court", "the housing authority",
]
REAL_ACTIONS = [
    "announced a new policy on {topic}",
    "released a quarterly report on {topic}",
    "held a public hearing regarding {topic}",
    "published updated guidelines for {topic}",
    "approved funding for {topic}",
    "issued a statement clarifying {topic}",
    "completed an independent audit of {topic}",
    "confirmed the results of an investigation into {topic}",
]
REAL_TOPICS = [
    "interest rates", "public transportation", "vaccine distribution",
    "renewable energy subsidies", "school funding", "highway maintenance",
    "water quality standards", "small business loans", "voter registration",
    "minimum wage adjustments", "flood prevention infrastructure",
    "unemployment benefits",
]
REAL_TAILS = [
    "Officials said further details would be released next week.",
    "The decision follows months of review by an independent committee.",
    "A full copy of the report is available on the agency's official website.",
    "Public comments will be accepted for the next thirty days.",
    "The change is expected to take effect at the start of next quarter.",
    "Experts cited in the report say the impact will be assessed over time.",
    "The announcement was made during a televised press briefing.",
    "Local representatives are expected to discuss the matter further on Monday.",
]

# --- Building blocks for synthetic FAKE (sensational, unsourced) news ---
FAKE_OPENERS = [
    "You won't believe what scientists don't want you to know about",
    "SHOCKING: Secret government program exposed involving",
    "Doctors hate this one trick related to",
    "Leaked documents reveal a massive cover-up about",
    "BREAKING: Anonymous insider claims chaos behind closed doors over",
    "This common household item is secretly linked to",
    "Experts are too afraid to admit the truth about",
    "Viral post claims celebrities are secretly funding",
]
FAKE_TOPICS = [
    "5G towers", "the water supply", "a miracle weight-loss pill",
    "a hidden cure being suppressed", "a secret world government meeting",
    "a banned vaccine ingredient", "an alien sighting cover-up",
    "a chip implanted in phones", "a doomsday prediction",
    "a celebrity death hoax", "a mind-control frequency",
    "a hidden tax on breathing",
]
FAKE_TAILS = [
    "Share this before it gets taken down!!!",
    "Mainstream media refuses to report on this.",
    "An anonymous source who wishes to remain unnamed confirmed everything.",
    "This has not been verified by any official agency, but sources say it's true.",
    "Forward to everyone you know before it's too late.",
    "No credible outlet will touch this story, which proves the cover-up.",
    "One insider, who declined to be identified, leaked the full story.",
    "Thousands of comments agree this must be true.",
]


def make_real_article():
    subject = random.choice(REAL_SUBJECTS)
    topic = random.choice(REAL_TOPICS)
    action = random.choice(REAL_ACTIONS).format(topic=topic)
    tail = random.choice(REAL_TAILS)
    sentence2_topic = random.choice(REAL_TOPICS)
    text = (
        f"{subject.capitalize()} {action} on Wednesday. "
        f"The move comes after several weeks of discussion related to {sentence2_topic}. "
        f"{tail}"
    )
    return text


def make_fake_article():
    opener = random.choice(FAKE_OPENERS)
    topic = random.choice(FAKE_TOPICS)
    tail = random.choice(FAKE_TAILS)
    tail2 = random.choice(FAKE_TAILS)
    text = (
        f"{opener} {topic}!!! "
        f"People online say this changes everything we thought we knew. "
        f"{tail} {tail2}"
    )
    return text


def generate_dataset(n_per_class=300):
    rows = []
    for _ in range(n_per_class):
        rows.append((make_real_article(), "REAL"))
    for _ in range(n_per_class):
        rows.append((make_fake_article(), "FAKE"))
    random.shuffle(rows)
    return rows


def main():
    out_path = Path(__file__).parent / "news.csv"
    rows = generate_dataset(n_per_class=300)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Generated {len(rows)} synthetic articles -> {out_path}")


if __name__ == "__main__":
    main()
