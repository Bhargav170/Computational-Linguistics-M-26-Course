"""Evaluate extractive summaries against manually labelled key sentences.

Run:
    python3 make_summaries.py
    python3 evaluate_summaries.py

Sentence-level Accuracy/Precision/Recall/F1 is reported for the rule-based
extractor using the GOLD_KEY_SENTENCES annotation in make_summaries.py.
The baseline text is also evaluated with token-overlap precision/recall/F1
against concatenated gold key sentences. These are different metrics and
should be described separately in the report.
"""

import json
import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "summaries" / "summaries.json"
OUT_DIR = BASE_DIR / "outputs" / "evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def token_list(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def sentence_metrics(predicted_indices, gold_indices, total_sentences):
    predicted = set(predicted_indices)
    gold = set(gold_indices)
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    tn = max(0, total_sentences - tp - fp - fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total_sentences if total_sentences else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def token_overlap_metrics(summary, reference):
    """Unigram-overlap metrics (ROUGE-1-like; not semantic accuracy)."""
    pred = token_list(summary)
    ref = token_list(reference)
    pc, rc = Counter(pred), Counter(ref)
    overlap = sum((pc & rc).values())
    precision = overlap / len(pred) if pred else 0.0
    recall = overlap / len(ref) if ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "unigram_overlap_precision": round(precision, 4),
        "unigram_overlap_recall": round(recall, 4),
        "unigram_overlap_f1": round(f1, 4),
        "overlap_tokens": overlap,
        "summary_token_count": len(pred),
        "reference_token_count": len(ref),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError("Run python3 make_summaries.py first.")

    with INPUT_FILE.open(encoding="utf-8") as f:
        rows = json.load(f)

    per_paragraph = []
    rule_totals = Counter()
    rule_metric_sums = Counter()
    baseline_metric_sums = Counter()

    for row in rows:
        sentences = row["sentences"]
        gold = row["gold_key_sentence_indices"]
        predicted = row["selected_sentence_indices"]
        rule_metrics = sentence_metrics(predicted, gold, len(sentences))

        # Use the original sentence list to create a reference made of the
        # manually identified key sentences.
        gold_set = set(gold)
        reference = " ".join(
            s["sentence"] for s in sentences if s["sentence_index"] in gold_set
        )
        baseline_metrics = token_overlap_metrics(
            row["chatgpt_baseline_summary"], reference
        )
        rule_text_metrics = token_overlap_metrics(
            row["rule_based_summary"], reference
        )

        result = {
            "paragraph_id": row["paragraph_id"],
            "gold_key_sentence_indices": gold,
            "predicted_sentence_indices": predicted,
            "rule_based_sentence_level": rule_metrics,
            "rule_based_unigram_overlap": rule_text_metrics,
            "baseline_unigram_overlap": baseline_metrics,
            "reference_key_sentences": reference,
        }
        per_paragraph.append(result)

        for key in ("TP", "FP", "FN", "TN"):
            rule_totals[key] += rule_metrics[key]
        for key in ("accuracy", "precision", "recall", "f1"):
            rule_metric_sums[key] += rule_metrics[key]
            baseline_metric_sums[key] += baseline_metrics[
                "unigram_overlap_" + key if key != "accuracy" else "unigram_overlap_f1"
            ]

    n = len(per_paragraph)
    # Micro-averaged sentence metrics from summed confusion counts.
    tp, fp, fn, tn = (rule_totals[k] for k in ("TP", "FP", "FN", "TN"))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    total_sentences = tp + fp + fn + tn
    accuracy = (tp + tn) / total_sentences if total_sentences else 0.0

    macro_rule = {
        "accuracy": round(rule_metric_sums["accuracy"] / n, 4) if n else 0.0,
        "precision": round(rule_metric_sums["precision"] / n, 4) if n else 0.0,
        "recall": round(rule_metric_sums["recall"] / n, 4) if n else 0.0,
        "f1": round(rule_metric_sums["f1"] / n, 4) if n else 0.0,
    }
    # Baseline aggregate: macro-average unigram overlap F1.
    baseline_f1 = (
        sum(x["baseline_unigram_overlap"]["unigram_overlap_f1"] for x in per_paragraph) / n
        if n else 0.0
    )
    rule_overlap_f1 = (
        sum(x["rule_based_unigram_overlap"]["unigram_overlap_f1"] for x in per_paragraph) / n
        if n else 0.0
    )

    report = {
        "evaluation_note": (
            "Gold key sentence indices are manual annotations encoded in "
            "make_summaries.py. Sentence-level metrics evaluate extraction. "
            "Unigram-overlap metrics compare summary text with gold key "
            "sentences and are not semantic accuracy."
        ),
        "paragraph_count": n,
        "rule_based_micro_sentence_level": {
            "accuracy": round(accuracy, 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        },
        "rule_based_macro_sentence_level": macro_rule,
        "rule_based_macro_unigram_overlap_f1": round(rule_overlap_f1, 4),
        "baseline_macro_unigram_overlap_f1": round(baseline_f1, 4),
        "per_paragraph": per_paragraph,
    }

    out_path = OUT_DIR / "evaluation.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 65)
    print("EVALUATION")
    print("=" * 65)
    print("Rule-based micro sentence-level metrics:")
    for key, value in report["rule_based_micro_sentence_level"].items():
        print(f"  {key}: {value}")
    print("\nRule-based macro sentence-level metrics:")
    for key, value in macro_rule.items():
        print(f"  {key}: {value}")
    print("\nMacro unigram-overlap F1:")
    print(f"  Rule-based summary: {rule_overlap_f1:.4f}")
    print(f"  Baseline summary:   {baseline_f1:.4f}")
    print(f"\nDetailed report: {out_path}")
    print("\nIMPORTANT: Verify/edit the manual gold labels before reporting scores.")


if __name__ == "__main__":
    main()
