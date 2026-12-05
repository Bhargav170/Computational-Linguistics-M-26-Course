from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/goemotions"
OUTPUT = ROOT / "outputs/goemotions_v2"

CLASSES = [
    "Joy",
    "Anger",
    "Disgust",
    "Sadness",
    "Fear",
    "Surprise",
    "Neutral",
]

SEED = 42


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_split(split):
    allowed = {
        "train",
        "dev",
        "test",
        "dev_unseen_exact",
        "test_unseen_exact",
    }

    if split not in allowed:
        raise ValueError(f"Unknown split: {split}")

    path = DATA / f"{split}.csv"

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        required = {
            "id", "text", "label", "original_labels"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Missing required columns: {path}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"Empty dataset: {path}")

    seen_ids = set()

    for number, row in enumerate(rows, start=2):
        if None in row or any(
            value is None for value in row.values()
        ):
            raise ValueError(
                f"{path.name}, record {number}: malformed CSV"
            )

        if not row["id"] or row["id"] in seen_ids:
            raise ValueError(
                f"{path.name}, record {number}: "
                "missing or duplicate ID"
            )

        if not row["text"].strip():
            raise ValueError(
                f"{path.name}, record {number}: empty text"
            )

        if row["label"] not in CLASSES:
            raise ValueError(
                f"{path.name}, record {number}: "
                f"unknown label {row['label']}"
            )

        seen_ids.add(row["id"])

    return rows


def calculate_metrics(true_labels, predicted_labels):
    true_labels = list(true_labels)
    predicted_labels = list(predicted_labels)

    if not true_labels:
        raise ValueError("Cannot evaluate an empty dataset")

    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            "True and predicted label counts differ"
        )

    if not set(
        true_labels + predicted_labels
    ).issubset(CLASSES):
        raise ValueError(
            "Unknown label supplied to evaluation"
        )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            true_labels,
            predicted_labels,
            labels=CLASSES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=CLASSES,
    )

    row_totals = matrix.sum(axis=1, keepdims=True)

    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )

    accuracy = float(
        accuracy_score(true_labels, predicted_labels)
    )

    return {
        "examples": len(true_labels),
        "accuracy": accuracy,

        # For single-label classification with all classes included,
        # micro precision, recall and F1 equal accuracy.
        "micro_precision": accuracy,
        "micro_recall": accuracy,
        "micro_f1": accuracy,

        # Each of the seven classes receives equal weight.
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),

        # Classes are weighted by their evaluation support.
        "weighted_precision": float(
            np.average(precision, weights=support)
        ),
        "weighted_recall": float(
            np.average(recall, weights=support)
        ),
        "weighted_f1": float(
            np.average(f1, weights=support)
        ),

        "class_order": CLASSES,
        "zero_division_policy": 0,

        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(CLASSES)
        },

        "confusion_matrix_orientation": (
            "Rows=true, columns=predicted"
        ),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_row_normalized": normalized.tolist(),
    }


def save_evaluation(name, rows, predictions):
    predictions = list(predictions)

    metrics = calculate_metrics(
        [row["label"] for row in rows],
        predictions,
    )

    metrics_dir = OUTPUT / "metrics"
    predictions_dir = OUTPUT / "predictions"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # Complete evaluation results.
    save_json(
        metrics_dir / f"{name}.json",
        metrics,
    )

    # Individual predictions for later error analysis.
    prediction_path = predictions_dir / f"{name}.csv"

    with prediction_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "id",
            "text",
            "true_label",
            "predicted_label",
        ])

        for row, prediction in zip(rows, predictions):
            writer.writerow([
                row["id"],
                row["text"],
                row["label"],
                prediction,
            ])

    # Per-class metrics, including all minority classes.
    per_class_path = metrics_dir / f"{name}_per_class.csv"

    with per_class_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "class",
            "precision",
            "recall",
            "f1",
            "support",
        ])

        for label in CLASSES:
            scores = metrics["per_class"][label]
            writer.writerow([
                label,
                scores["precision"],
                scores["recall"],
                scores["f1"],
                scores["support"],
            ])

    # Raw and row-normalized confusion matrices.
    for suffix, key in [
        ("counts", "confusion_matrix"),
        ("normalized", "confusion_matrix_row_normalized"),
    ]:
        path = metrics_dir / f"{name}_confusion_{suffix}.csv"

        with path.open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["true_label"] + CLASSES)

            for label, values in zip(CLASSES, metrics[key]):
                writer.writerow([label] + values)

    print(f"\n{name.upper()}", flush=True)
    print(f"Examples: {metrics['examples']:,}")
    print(f"Accuracy: {100 * metrics['accuracy']:.2f}%")

    print("\nOverall metrics:")
    print(
        f"{'Average':<12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
    )

    for average in ["micro", "macro", "weighted"]:
        print(
            f"{average.capitalize():<12}"
            f"{metrics[f'{average}_precision']:>12.4f}"
            f"{metrics[f'{average}_recall']:>12.4f}"
            f"{metrics[f'{average}_f1']:>12.4f}"
        )

    print("\nPer-class metrics:")
    print(
        f"{'Class':<12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Support':>10}"
    )

    for label in CLASSES:
        scores = metrics["per_class"][label]

        print(
            f"{label:<12}"
            f"{scores['precision']:>12.4f}"
            f"{scores['recall']:>12.4f}"
            f"{scores['f1']:>12.4f}"
            f"{scores['support']:>10}"
        )

    return metrics