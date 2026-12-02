"""Extra-credit logistic regression for RST-aware sentence importance.

Run:
    python3 train_logreg.py

Uses sentence-level gold labels declared in make_summaries.py. With only ten
paragraphs, the model is a demonstration of the method, not a robust general
model. It reports leave-one-paragraph-out predictions to reduce leakage.
Requires scikit-learn: python3 -m pip install scikit-learn
"""

import json
import re
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
PARSE_FILE = BASE_DIR / "outputs" / "all_trees.json"
OUT_DIR = BASE_DIR / "outputs" / "logreg"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+(?=(?:["“‘(]*[A-Z0-9]))', (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def walk_leaves(node, path=None, result=None):
    if result is None:
        result = []
    if path is None:
        path = []
    if not isinstance(node, dict):
        return result
    left, right = node.get("left"), node.get("right")
    has_left, has_right = isinstance(left, dict), isinstance(right, dict)
    if not has_left and not has_right:
        result.append({"text": node.get("text", ""), "path": path[:]})
        return result

    nuc = str(node.get("nuclearity") or "").upper()
    rel = str(node.get("relation") or "Unknown")
    depth = len(path) + 1

    if has_left:
        side = "N" if nuc in ("NS", "NN") else ("S" if nuc == "SN" else "U")
        walk_leaves(left, path + [{"relation": rel, "side": side, "depth": depth}], result)
    if has_right:
        side = "N" if nuc in ("SN", "NN") else ("S" if nuc == "NS" else "U")
        walk_leaves(right, path + [{"relation": rel, "side": side, "depth": depth}], result)
    return result


def sentence_features(sent, index, total, leaves):
    stoks = tokenize(sent)
    overlaps = []
    feature = {
        "relative_position": index / max(1, total - 1),
        "is_first": float(index == 0),
        "is_last": float(index == total - 1),
        "sentence_length": min(len(stoks), 80) / 80.0,
    }

    for leaf in leaves:
        ltoks = tokenize(leaf["text"])
        if not stoks or not ltoks:
            continue
        overlap = len(stoks & ltoks) / len(stoks)
        if overlap < 0.15:
            continue
        path = leaf["path"]
        # Aggregate overlap-weighted nuclearity and relation features.
        for item in path:
            side = item["side"]
            rel = re.sub(r"[^a-z0-9]+", "_", item["relation"].lower()).strip("_") or "unknown"
            key = f"{side}_relation_{rel}"
            feature[key] = feature.get(key, 0.0) + overlap / max(1, item["depth"])
            feature[f"nuclearity_{side}"] = feature.get(f"nuclearity_{side}", 0.0) + overlap / max(1, item["depth"])
        overlaps.append(overlap)

    feature["max_edu_overlap"] = max(overlaps, default=0.0)
    feature["mean_edu_overlap"] = sum(overlaps) / len(overlaps) if overlaps else 0.0
    return feature


def main():
    if not PARSE_FILE.exists():
        raise FileNotFoundError("Run python3 run_parser.py first.")

    # Import annotations after paths are set; this is the assignment's manual
    # key-sentence annotation set.
    from make_summaries import GOLD_KEY_SENTENCES

    with PARSE_FILE.open(encoding="utf-8") as f:
        parsed = json.load(f)

    X_dict, y, groups, metadata = [], [], [], []
    for item in parsed:
        if item.get("status") != "success":
            continue
        pid = int(item["paragraph_id"])
        text = item["tree"].get("text", "")
        sents = split_sentences(text)
        leaves = walk_leaves(item["tree"])
        gold = set(GOLD_KEY_SENTENCES.get(pid, []))
        for idx, sent in enumerate(sents):
            X_dict.append(sentence_features(sent, idx, len(sents), leaves))
            y.append(int(idx + 1 in gold))
            groups.append(pid)
            metadata.append({
                "paragraph_id": pid,
                "sentence_index": idx + 1,
                "sentence": sent,
                "gold_label": int(idx + 1 in gold),
            })

    if len(set(y)) < 2:
        raise ValueError("Training labels need both positive and negative examples.")

    # DictVectorizer + scaling + logistic regression.
    vectorizer = DictVectorizer(sparse=True)
    X = vectorizer.fit_transform(X_dict)

    # Leave one paragraph out: each paragraph is evaluated by a model trained
    # on the other paragraphs. Small dataset; treat results cautiously.
    logo = LeaveOneGroupOut()
    predictions = [None] * len(y)
    for train_idx, test_idx in logo.split(X, y, groups):
        model = LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=17
        )
        model.fit(X[train_idx], [y[i] for i in train_idx])
        fold_pred = model.predict(X[test_idx])
        for pos, pred in zip(test_idx, fold_pred):
            predictions[pos] = int(pred)

    accuracy = accuracy_score(y, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="binary", zero_division=0
    )

    # Fit final model on all examples for coefficient interpretation.
    final_model = LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=17
    )
    final_model.fit(X, y)
    names = vectorizer.get_feature_names_out()
    coefs = final_model.coef_[0]
    ranked = sorted(
        [{"feature": str(name), "coefficient": float(coef)} for name, coef in zip(names, coefs)],
        key=lambda item: abs(item["coefficient"]),
        reverse=True,
    )

    for item, pred in zip(metadata, predictions):
        item["loo_prediction"] = pred

    report = {
        "method": "Logistic regression with leave-one-paragraph-out evaluation",
        "training_sentence_count": len(y),
        "positive_key_sentences": int(sum(y)),
        "negative_sentences": int(len(y) - sum(y)),
        "leave_one_paragraph_out_metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        },
        "top_coefficients_by_absolute_magnitude": ranked[:40],
        "all_coefficients": ranked,
        "sentence_predictions": metadata,
        "interpretation_caution": (
            "The dataset contains only ten paragraphs and labels are manually "
            "defined in make_summaries.py. Coefficients are exploratory, not "
            "generalizable evidence about RST theory."
        ),
    }

    out_path = OUT_DIR / "logreg_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 65)
    print("LOGISTIC REGRESSION: EXTRA CREDIT")
    print("=" * 65)
    print(f"Sentences: {len(y)}; positive labels: {sum(y)}; negative labels: {len(y)-sum(y)}")
    print("Leave-one-paragraph-out metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print("\nTop coefficients by absolute magnitude:")
    for item in ranked[:20]:
        direction = "increases" if item["coefficient"] > 0 else "decreases"
        print(f"  {item['feature']}: {item['coefficient']:+.4f} ({direction} predicted key-sentence odds)")
    print(f"\nFull report: {out_path}")


if __name__ == "__main__":
    main()
