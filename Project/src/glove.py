from collections import Counter
from importlib.metadata import version
import csv
import json
import re
import time
import warnings

import joblib
import numpy as np

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from tuning import (
    C_VALUES,
    create_run,
    finish_run,
    check_data,
)

from common import (
    ROOT,
    DATA,
    OUTPUT,
    CLASSES,
    SEED,
    calculate_metrics,
    file_sha256,
    load_split,
    save_json,
)


VECTOR_FILE = ROOT / "embeddings/glove/glove.6B.300d.txt"
RESULT_ROOT = OUTPUT / "glove"

DIMENSIONS = 300

TOKEN_PATTERN = r"(?u)\b\w+(?:['’]\w+)*\b|[^\w\s]"
TOKENIZER = re.compile(TOKEN_PATTERN)


def tokenize(text):
    return TOKENIZER.findall(text.lower())


def load_vectors(path, needed_words):
    vectors = {}

    print("\nReading GloVe vectors...", flush=True)

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.rstrip().split(maxsplit=1)

            if len(parts) != 2:
                raise ValueError(
                    f"Malformed vector at line {line_number}"
                )

            word, values = parts

            if word in needed_words:
                vector = np.fromstring(
                    values,
                    sep=" ",
                    dtype=np.float32,
                )

                if (
                    vector.shape != (DIMENSIONS,)
                    or not np.isfinite(vector).all()
                ):
                    raise ValueError(
                        f"Invalid vector for {word!r}"
                    )

                if word in vectors:
                    raise ValueError(
                        f"Duplicate vector for {word!r}"
                    )

                vectors[word] = vector

            if line_number % 100000 == 0:
                print(
                    f"  Scanned {line_number:,} entries",
                    flush=True,
                )

    print(
        f"Loaded {len(vectors):,} relevant word vectors."
    )

    return vectors


def encode_comments(tokenized, vectors):
    features = np.zeros(
        (len(tokenized), DIMENSIONS),
        dtype=np.float64,
    )

    token_counts = Counter(
        token
        for tokens in tokenized
        for token in tokens
    )

    no_covered_tokens = 0

    for i, tokens in enumerate(tokenized):
        available = [
            vectors[token]
            for token in tokens
            if token in vectors
        ]

        if available:
            features[i] = np.mean(
                available,
                axis=0,
                dtype=np.float64,
            )
        else:
            no_covered_tokens += 1

    total_tokens = sum(token_counts.values())

    covered_tokens = sum(
        count
        for token, count in token_counts.items()
        if token in vectors
    )

    covered_types = sum(
        token in vectors
        for token in token_counts
    )

    # Normalize each comment after averaging its word vectors.
    features = normalize(features, norm="l2")

    coverage = {
        "comments": len(tokenized),
        "token_occurrences": total_tokens,
        "covered_token_occurrences": covered_tokens,
        "oov_token_occurrences": (
            total_tokens - covered_tokens
        ),
        "token_coverage": (
            covered_tokens / total_tokens
            if total_tokens else 0.0
        ),
        "token_types": len(token_counts),
        "covered_token_types": covered_types,
        "type_coverage": (
            covered_types / len(token_counts)
            if token_counts else 0.0
        ),
        "comments_without_covered_tokens": (
            no_covered_tokens
        ),
        "zero_vector_comments": int(
            np.sum(
                np.linalg.norm(features, axis=1) == 0
            )
        ),
        "most_frequent_oov_tokens": [
            {"token": token, "count": count}
            for token, count in sorted(
                (
                    (token, count)
                    for token, count in token_counts.items()
                    if token not in vectors
                ),
                key=lambda item: (-item[1], item[0]),
            )[:30]
        ],
    }

    return features, coverage


def save_results(folder, rows, predictions):
    folder.mkdir(parents=True, exist_ok=True)

    metrics = calculate_metrics(
        [row["label"] for row in rows],
        predictions,
    )

    save_json(folder / "metrics.json", metrics)

    with (folder / "predictions.csv").open(
        "w",
        encoding="utf-8",
        newline="",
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

    with (folder / "classes.csv").open(
        "w",
        encoding="utf-8",
        newline="",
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

    for filename, key in [
        (
            "confusion.csv",
            "confusion_matrix",
        ),
        (
            "confusion_normalized.csv",
            "confusion_matrix_row_normalized",
        ),
    ]:
        with (folder / filename).open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.writer(handle)

            writer.writerow(
                ["true_label"] + CLASSES
            )

            for label, values in zip(
                CLASSES,
                metrics[key],
            ):
                writer.writerow([label] + values)

    print(f"\n{folder.name.upper()}")
    print(
        f"Accuracy: {100 * metrics['accuracy']:.2f}%"
    )

    for average in ["micro", "macro", "weighted"]:
        print(
            f"{average:<9} "
            f"P={metrics[f'{average}_precision']:.4f} "
            f"R={metrics[f'{average}_recall']:.4f} "
            f"F1={metrics[f'{average}_f1']:.4f}"
        )

    print("\nPer-class results:")

    for label in CLASSES:
        scores = metrics["per_class"][label]

        print(
            f"{label:<10} "
            f"P={scores['precision']:.4f} "
            f"R={scores['recall']:.4f} "
            f"F1={scores['f1']:.4f} "
            f"Support={scores['support']}"
        )

    return metrics


def main():
    check_data()
    RESULTS = create_run(RESULT_ROOT, __file__)

    if not VECTOR_FILE.is_file():
        raise FileNotFoundError(VECTOR_FILE)

    baseline_path = (
        OUTPUT / "metrics/baseline_summary.json"
    )

    baseline = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )

    filenames = [
        "train.csv",
        "dev.csv",
        "dev_unseen_exact.csv",
    ]

    hashes = {
        name: file_sha256(DATA / name)
        for name in filenames
    }

    if hashes != baseline["input_sha256"]:
        raise ValueError(
            "Data differs from the baseline run"
        )

    # The embedding grid is shared through tuning.py.
    # The historical TF-IDF grid is intentionally independent.

    train = load_split("train")
    dev = load_split("dev")
    dev_unseen = load_split("dev_unseen_exact")

    if (
        {row["id"] for row in train}
        & {row["id"] for row in dev}
    ):
        raise ValueError(
            "Training and development IDs overlap"
        )

    train_texts = {
        row["text"]
        for row in train
    }

    unseen_indices = np.array(
        [
            i
            for i, row in enumerate(dev)
            if row["text"] not in train_texts
        ],
        dtype=int,
    )

    if [dev[i] for i in unseen_indices] != dev_unseen:
        raise ValueError(
            "Unexpected unseen-exact subset"
        )

    train_tokens = [
        tokenize(row["text"])
        for row in train
    ]

    dev_tokens = [
        tokenize(row["text"])
        for row in dev
    ]

    needed_words = {
        token
        for tokens in train_tokens + dev_tokens
        for token in tokens
    }

    # Looking up fixed pretrained vectors does not fit on dev data.
    vectors = load_vectors(
        VECTOR_FILE,
        needed_words,
    )

    X_train, train_coverage = encode_comments(
        train_tokens,
        vectors,
    )

    X_dev, dev_coverage = encode_comments(
        dev_tokens,
        vectors,
    )

    for split, coverage in [
        ("train", train_coverage),
        ("dev", dev_coverage),
    ]:
        print(
            f"\n{split.upper()} token coverage: "
            f"{100 * coverage['token_coverage']:.2f}%"
        )

        print(
            "Comments without covered tokens:",
            coverage["comments_without_covered_tokens"],
        )

    save_json(
        RESULTS / "coverage.json",
        {
            "train": train_coverage,
            "dev": dev_coverage,
        },
    )

    y_train = np.array([
        row["label"]
        for row in train
    ])

    y_dev = np.array([
        row["label"]
        for row in dev
    ])

    trials = []
    best = None

    for C in C_VALUES:
        config = {
            "C": C,
            "class_weight": None,
            "solver": "lbfgs",
            "max_iter": 2000,
            "tol": 1e-4,
            "random_state": SEED,
        }

        model = LogisticRegression(**config)

        print(
            f"\nTraining GloVe classifier, C={C}...",
            flush=True,
        )

        start = time.perf_counter()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            with threadpool_limits(limits=4):
                model.fit(X_train, y_train)

        elapsed = time.perf_counter() - start

        converged = not any(
            issubclass(
                item.category,
                ConvergenceWarning,
            )
            for item in caught
        )

        predictions = model.predict(X_dev)

        metrics = calculate_metrics(
            y_dev,
            predictions,
        )

        trials.append({
            "config": config,
            "validation": metrics,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "converged": converged,
            "training_seconds": elapsed,
            "iterations": model.n_iter_.tolist(),
            "warnings": [
                str(item.message)
                for item in caught
            ],
        })

        print(
            f"Accuracy: {100 * metrics['accuracy']:.2f}%"
        )
        print(
            f"Macro-F1: {metrics['macro_f1']:.4f}"
        )
        print("Converged:", converged)

        for item in caught:
            print("Warning:", item.message)

        # Preserve completed trials even if a later fit is interrupted.
        save_json(
            RESULTS / "tuning.json",
            trials,
        )

        if converged and (
            best is None
            or metrics["macro_f1"] > best["score"]
        ):
            best = {
                "model": model,
                "predictions": predictions,
                "config": config,
                "score": metrics["macro_f1"],
            }

    save_json(
        RESULTS / "tuning.json",
        trials,
    )

    if any(
        not trial["converged"]
        for trial in trials
    ):
        raise RuntimeError(
            "A candidate did not converge. "
            "Inspect tuning.json before proceeding."
        )

    full = save_results(
        RESULTS / "dev",
        dev,
        best["predictions"],
    )

    unseen = save_results(
        RESULTS / "dev_unseen",
        dev_unseen,
        best["predictions"][unseen_indices],
    )

    print(
        "\nRecording the embedding file hash...",
        flush=True,
    )

    settings = {
        "embedding": "GloVe 6B, 300 dimensions",
        "vector_file": str(
            VECTOR_FILE.relative_to(ROOT)
        ),
        "vector_sha256": file_sha256(VECTOR_FILE),
        "dimensions": DIMENSIONS,
        "lowercase": True,
        "token_pattern": TOKEN_PATTERN,
        "pooling": (
            "Mean of covered token-occurrence vectors"
        ),
        "normalization": "L2 after mean pooling",
        "oov_policy": (
            "Skip missing tokens; zero vector if none covered"
        ),
        "training_condition": (
            "Original data, no class weighting"
        ),
        "classifier_config": best["config"],
        "selection_metric": "Full-development macro-F1",
        "tie_break": (
            "Smaller C, using ascending candidate order"
        ),
        "C_values": C_VALUES,
        "input_sha256": hashes,
        "versions": {
            package: version(package)
            for package in [
                "numpy",
                "scikit-learn",
                "joblib",
            ]
        },
    }

    # Keep the original embedding file for future test encoding.
    joblib.dump(
        {
            "classifier": best["model"],
            "settings": settings,
            "class_order": CLASSES,
        },
        RESULTS / "model.joblib",
    )

    save_json(
        RESULTS / "summary.json",
        {
            "settings": settings,
            "dev": full,
            "dev_unseen": unseen,
        },
    )

    finish_run(
        RESULTS,
        best["config"]["C"],
    )

    print(
        "\nSelected C:",
        best["config"]["C"],
    )
    print("Results saved to:", RESULTS)
    print("The test set was not loaded.")


if __name__ == "__main__":
    main()