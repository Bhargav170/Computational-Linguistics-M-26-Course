from collections import Counter
from importlib.metadata import version
import platform
import time
import warnings

import joblib
import numpy as np

from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from common import (
    CLASSES,
    DATA,
    OUTPUT,
    SEED,
    calculate_metrics,
    file_sha256,
    load_split,
    save_evaluation,
    save_json,
)

C_VALUES = [0.1, 1.0, 10.0]
THREAD_LIMIT = 4

VECTORIZER_CONFIG = {
    "lowercase": True,
    "strip_accents": None,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 100000,
    "sublinear_tf": True,
    "norm": "l2",
    "stop_words": None,
    "token_pattern": r"(?u)\b\w+(?:['’]\w+)*\b|[^\w\s]",
}


def main():
    train = load_split("train")
    dev = load_split("dev")
    dev_unseen = load_split("dev_unseen_exact")

    train_ids = {row["id"] for row in train}
    dev_ids = {row["id"] for row in dev}

    if train_ids & dev_ids:
        raise ValueError("Training and development IDs overlap")

    train_text_set = {row["text"] for row in train}

    unseen_indices = np.array([
        i for i, row in enumerate(dev)
        if row["text"] not in train_text_set
    ], dtype=int)

    expected_unseen = [dev[i] for i in unseen_indices]

    if expected_unseen != dev_unseen:
        raise ValueError(
            "dev_unseen_exact.csv does not match development "
            "data filtered against exact training texts"
        )

    counts = Counter(row["label"] for row in train)

    if set(counts) != set(CLASSES):
        raise ValueError("Training must contain all seven classes")

    y_train = np.array([row["label"] for row in train])
    y_dev = np.array([row["label"] for row in dev])

    print(f"Training examples: {len(train):,}")
    print(f"Development examples: {len(dev):,}")
    print(
        "Development examples with unseen exact text:",
        f"{len(dev_unseen):,}",
    )

    summary = {
        "selection_metric": "Full-development macro-F1",
        "selection_policy": "Select C separately for each condition",
        "tie_break": "Smaller C, using ascending candidate order",
        "C_values": C_VALUES,
        "seed": SEED,
        "thread_limit": THREAD_LIMIT,
        "class_order": CLASSES,
        "training_class_counts": {
            label: counts[label] for label in CLASSES
        },
        "balanced_class_weights": {
            label: len(train) / (len(CLASSES) * counts[label])
            for label in CLASSES
        },
        "input_sha256": {
            name: file_sha256(DATA / name)
            for name in [
                "train.csv",
                "dev.csv",
                "dev_unseen_exact.csv",
            ]
        },
        "environment": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in [
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "joblib",
                    "threadpoolctl",
                ]
            },
        },
        "conditions": {},
    }

    model_dir = OUTPUT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Majority baseline: choose the class using training data only.
    majority_class = max(
        CLASSES,
        key=lambda label: counts[label],
    )

    print(f"\nTraining majority class: {majority_class}")

    majority_full = save_evaluation(
        "majority_dev",
        dev,
        [majority_class] * len(dev),
    )

    majority_unseen = save_evaluation(
        "majority_dev_unseen_exact",
        dev_unseen,
        [majority_class] * len(dev_unseen),
    )

    summary["conditions"]["majority"] = {
        "predicted_class": majority_class,
        "dev": majority_full,
        "dev_unseen_exact": majority_unseen,
    }

    save_json(
        model_dir / "majority.json",
        {
            "predicted_class": majority_class,
            "class_order": CLASSES,
            "training_class_counts": summary["training_class_counts"],
        },
    )

    # Fit vocabulary and IDF on original training comments only.
    print("\nFitting TF-IDF on training data only...", flush=True)

    vectorizer = TfidfVectorizer(
        **VECTORIZER_CONFIG,
        dtype=np.float64,
    )

    start = time.perf_counter()

    X_train = vectorizer.fit_transform(
        [row["text"] for row in train]
    )
    X_dev = vectorizer.transform(
        [row["text"] for row in dev]
    )

    vectorization_seconds = time.perf_counter() - start

    train_zero_rows = int(
        np.sum(X_train.getnnz(axis=1) == 0)
    )
    dev_zero_rows = int(
        np.sum(X_dev.getnnz(axis=1) == 0)
    )

    print(f"Features: {X_train.shape[1]:,}")
    print(f"Vectorization time: {vectorization_seconds:.2f} seconds")
    print(f"Training examples with zero features: {train_zero_rows}")
    print(f"Development examples with zero features: {dev_zero_rows}")

    joblib.dump(
        vectorizer,
        model_dir / "tfidf_vectorizer.joblib",
    )

    summary["representation"] = {
        "name": "TF-IDF",
        "fitted_on": "Original training comments only",
        "config": VECTORIZER_CONFIG,
        "dtype": "float64",
        "features": int(X_train.shape[1]),
        "vectorization_seconds": vectorization_seconds,
        "train_zero_feature_rows": train_zero_rows,
        "dev_zero_feature_rows": dev_zero_rows,
    }

    # Each condition gets the same tuning budget.
    for condition, class_weight in [
        ("original", None),
        ("class_weighted", "balanced"),
    ]:
        print(f"\n{'=' * 60}")
        print(f"CONDITION: {condition.upper()}")

        trials = []
        candidates = []

        for C in C_VALUES:
            config = {
                "C": C,
                "class_weight": class_weight,
                "solver": "lbfgs",
                "max_iter": 2000,
                "tol": 1e-4,
                "random_state": SEED,
            }

            # lbfgs uses L2 regularization by default.
            model = LogisticRegression(**config)

            print(
                f"\nTraining C={C}, class_weight={class_weight}...",
                flush=True,
            )

            start = time.perf_counter()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                with threadpool_limits(limits=THREAD_LIMIT):
                    model.fit(X_train, y_train)

            training_seconds = time.perf_counter() - start

            converged = not any(
                issubclass(item.category, ConvergenceWarning)
                for item in caught
            )

            predictions = model.predict(X_dev)
            scores = calculate_metrics(y_dev, predictions)

            trials.append({
                "config": config,
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
                "training_seconds": training_seconds,
                "converged": converged,
                "iterations": model.n_iter_.tolist(),
                "warnings": [
                    str(item.message) for item in caught
                ],
            })

            candidates.append({
                "model": model,
                "predictions": predictions,
                "scores": scores,
                "config": config,
            })

            print(f"Accuracy: {100 * scores['accuracy']:.2f}%")
            print(f"Macro-F1: {scores['macro_f1']:.4f}")
            print(f"Training time: {training_seconds:.2f} seconds")
            print(f"Converged: {converged}")

            for item in caught:
                print("Warning:", item.message)

        save_json(
            OUTPUT / "metrics" / f"tfidf_{condition}_tuning.json",
            trials,
        )

        # Do not silently compare an incomplete tuning grid.
        if any(not trial["converged"] for trial in trials):
            raise RuntimeError(
                f"A candidate for '{condition}' did not converge. "
                "Tuning results were saved. Resolve convergence "
                "before using this condition's results."
            )

        # max returns the first candidate when scores tie.
        best = max(
            candidates,
            key=lambda candidate: candidate["scores"]["macro_f1"],
        )

        print("\nSelected configuration:", best["config"])

        full_scores = save_evaluation(
            f"tfidf_{condition}_dev",
            dev,
            best["predictions"],
        )

        unseen_scores = save_evaluation(
            f"tfidf_{condition}_dev_unseen_exact",
            dev_unseen,
            best["predictions"][unseen_indices],
        )

        joblib.dump(
            {
                "vectorizer": vectorizer,
                "classifier": best["model"],
                "class_order": CLASSES,
                "condition": condition,
                "classifier_config": best["config"],
                "vectorizer_config": VECTORIZER_CONFIG,
                "training_file_sha256": summary[
                    "input_sha256"
                ]["train.csv"],
            },
            model_dir / f"tfidf_{condition}.joblib",
        )

        summary["conditions"][condition] = {
            "selected_C": best["config"]["C"],
            "class_weight": class_weight,
            "dev": full_scores,
            "dev_unseen_exact": unseen_scores,
        }

    save_json(
        OUTPUT / "metrics" / "baseline_summary.json",
        summary,
    )

    print(f"\n{'=' * 60}")
    print("FULL-DEVELOPMENT COMPARISON")
    print(f"{'Condition':<18} {'Accuracy':>10} {'Macro-F1':>10}")

    for name, result in summary["conditions"].items():
        scores = result["dev"]
        print(
            f"{name:<18} "
            f"{100 * scores['accuracy']:>9.2f}% "
            f"{scores['macro_f1']:>10.4f}"
        )

    print("\nResults saved to:", OUTPUT)
    print("The test set was not loaded.")


if __name__ == "__main__":
    main()