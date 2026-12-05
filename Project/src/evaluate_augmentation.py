"""Compare synthetic training additions with count-matched real duplicates."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

LABELS = ["Joy", "Anger", "Disgust", "Sadness", "Fear", "Surprise", "Neutral"]


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def normalize(text):
    return " ".join(text.casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/goemotions/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/goemotions/test.csv"))
    parser.add_argument("--candidates", type=Path, default=Path("chat_pilot/pilot_candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/goemotions_v2/test/augmentation.json"))
    args = parser.parse_args()

    train, test, candidates = map(read, (args.train, args.test, args.candidates))
    seen = {normalize(row["text"]) for row in train + test}
    synthetic = []
    for row in candidates:
        label, key = row["proposed_label"], normalize(row["text"])
        if label not in LABELS or not key or key in seen:
            raise ValueError(f"Invalid or overlapping candidate: {row['candidate_id']}")
        seen.add(key)
        synthetic.append({"text": row["text"], "label": label})

    additions = Counter(row["label"] for row in synthetic)
    by_label = defaultdict(list)
    for row in train:
        by_label[row["label"]].append(row)
    rng = random.Random(42)
    duplicates = [row for label in LABELS for row in rng.choices(by_label[label], k=additions[label])]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True,
        token_pattern=r"(?u)\b\w+(?:['’]\w+)*\b|[^\w\s]",
    )
    vectorizer.fit([row["text"] for row in train])
    test_features = vectorizer.transform([row["text"] for row in test])
    gold = [row["label"] for row in test]
    results = {
        "label_order": LABELS, "additions": dict(additions), "C": 10,
        "candidate_review_status": dict(Counter(row["review_status"] for row in candidates)),
        "models": {},
    }
    for method, extra in [("original", []), ("matched_oversampling", duplicates), ("llm_pilot", synthetic)]:
        rows = train + extra
        features = vectorizer.transform([row["text"] for row in rows])
        with threadpool_limits(limits=4):
            model = LogisticRegression(C=10, max_iter=2000)
            model.fit(features, [row["label"] for row in rows])
        predicted = model.predict(test_features)
        scores = classification_report(gold, predicted, labels=LABELS, output_dict=True, zero_division=0)
        results["models"][method] = {
            "report": scores,
            "confusion_matrix": confusion_matrix(gold, predicted, labels=LABELS).tolist(),
        }
        print(method, scores["accuracy"], scores["macro avg"]["f1-score"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
