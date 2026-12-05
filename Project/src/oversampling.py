from collections import Counter
from importlib.metadata import version
import csv
import json
import platform
import time
import warnings

import joblib
import numpy as np

from sklearn.exceptions import ConvergenceWarning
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


def main():
    summary_path = OUTPUT / "metrics/baseline_summary.json"
    vectorizer_path = OUTPUT / "models/tfidf_vectorizer.joblib"

    if not summary_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError(
            "Baseline outputs are missing. Run run_baselines.py first."
        )

    baseline = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    # Ensure this experiment uses the same data as the baselines.
    filenames = [
        "train.csv",
        "dev.csv",
        "dev_unseen_exact.csv",
    ]

    input_hashes = {
        name: file_sha256(DATA / name)
        for name in filenames
    }

    for name in filenames:
        if input_hashes[name] != baseline["input_sha256"][name]:
            raise ValueError(
                f"{name} has changed since the baseline run."
            )

    if baseline["C_values"] != C_VALUES:
        raise ValueError("C grid differs from the baseline experiment")

    train = load_split("train")
    dev = load_split("dev")
    dev_unseen = load_split("dev_unseen_exact")

    if (
        {row["id"] for row in train}
        & {row["id"] for row in dev}
    ):
        raise ValueError("Training and development IDs overlap")

    train_texts = {row["text"] for row in train}

    unseen_indices = np.array([
        i for i, row in enumerate(dev)
        if row["text"] not in train_texts
    ], dtype=int)

    if [dev[i] for i in unseen_indices] != dev_unseen:
        raise ValueError("Unexpected unseen-exact development subset")

    y_train = np.array([row["label"] for row in train])
    y_dev = np.array([row["label"] for row in dev])

    original_counts = Counter(y_train.tolist())

    if set(original_counts) != set(CLASSES):
        raise ValueError("Training must contain all seven classes")

    target = max(original_counts.values())
    rng = np.random.default_rng(SEED)

    # Start with every original row exactly once.
    selected_indices = list(range(len(train)))

    # Add copies sampled only from the corresponding training class.
    for label in CLASSES:
        class_indices = np.flatnonzero(y_train == label)
        required = target - len(class_indices)

        if required > 0:
            additions = rng.choice(
                class_indices,
                size=required,
                replace=True,
            )
            selected_indices.extend(additions.tolist())

    selected_indices = np.array(selected_indices, dtype=int)
    rng.shuffle(selected_indices)

    y_balanced = y_train[selected_indices]
    balanced_counts = Counter(y_balanced.tolist())

    if any(balanced_counts[label] != target for label in CLASSES):
        raise RuntimeError("Oversampling did not balance all classes")

    repetition_counts = np.bincount(
        selected_indices,
        minlength=len(train),
    )

    if np.any(repetition_counts < 1):
        raise RuntimeError("An original training example was lost")

    print(f"Original training examples: {len(train):,}")
    print(f"Balanced training examples: {len(selected_indices):,}")
    print(f"Target per class: {target:,}")
    print(f"Random seed: {SEED}")

    print(
        f"\n{'Class':<12}"
        f"{'Original':>12}"
        f"{'Added':>12}"
        f"{'Final':>12}"
    )

    for label in CLASSES:
        print(
            f"{label:<12}"
            f"{original_counts[label]:>12}"
            f"{target - original_counts[label]:>12}"
            f"{balanced_counts[label]:>12}"
        )

    # Save the exact sampling choices without duplicating text files.
    sampling_dir = OUTPUT / "sampling"
    sampling_dir.mkdir(parents=True, exist_ok=True)

    indices_path = sampling_dir / f"ros_indices_seed_{SEED}.npy"
    np.save(indices_path, selected_indices)

    counts_path = sampling_dir / f"ros_repetitions_seed_{SEED}.csv"

    with counts_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "original_row_index",
            "id",
            "label",
            "total_occurrences",
            "additional_copies",
        ])

        for i, row in enumerate(train):
            occurrences = int(repetition_counts[i])
            writer.writerow([
                i,
                row["id"],
                row["label"],
                occurrences,
                occurrences - 1,
            ])

    print("\nLoading the existing TF-IDF vectorizer...", flush=True)
    vectorizer = joblib.load(vectorizer_path)

    # Transform only: never refit vocabulary or IDF on duplicated rows.
    X_train = vectorizer.transform(
        [row["text"] for row in train]
    )
    X_dev = vectorizer.transform(
        [row["text"] for row in dev]
    )

    if X_train.shape[1] != baseline["representation"]["features"]:
        raise ValueError("Unexpected TF-IDF feature count")

    X_balanced = X_train[selected_indices]

    print(f"Features: {X_balanced.shape[1]:,}")
    print("TF-IDF vocabulary and IDF were not refitted.")

    trials = []
    best = None

    for C in C_VALUES:
        config = {
            "C": C,
            # Oversampling already balances the class counts.
            "class_weight": None,
            "solver": "lbfgs",
            "max_iter": 2000,
            "tol": 1e-4,
            "random_state": SEED,
        }

        model = LogisticRegression(**config)
        print(f"\nTraining random oversampling, C={C}...", flush=True)

        start = time.perf_counter()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            with threadpool_limits(limits=THREAD_LIMIT):
                model.fit(X_balanced, y_balanced)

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
            "macro_precision": scores["macro_precision"],
            "macro_recall": scores["macro_recall"],
            "macro_f1": scores["macro_f1"],
            "training_seconds": training_seconds,
            "converged": converged,
            "iterations": model.n_iter_.tolist(),
            "warnings": [str(item.message) for item in caught],
        })

        print(f"Accuracy: {100 * scores['accuracy']:.2f}%")
        print(f"Macro precision: {scores['macro_precision']:.4f}")
        print(f"Macro recall: {scores['macro_recall']:.4f}")
        print(f"Macro-F1: {scores['macro_f1']:.4f}")
        print(f"Training time: {training_seconds:.2f} seconds")
        print(f"Converged: {converged}")

        for item in caught:
            print("Warning:", item.message)

        if best is None or scores["macro_f1"] > best["score"]:
            best = {
                "model": model,
                "predictions": predictions,
                "config": config,
                "score": scores["macro_f1"],
            }

    save_json(
        OUTPUT / "metrics/tfidf_oversampled_tuning.json",
        trials,
    )

    if any(not trial["converged"] for trial in trials):
        raise RuntimeError(
            "A candidate did not converge. Tuning results were saved. "
            "Resolve convergence before using these results."
        )

    print("\nSelected configuration:", best["config"])

    full_scores = save_evaluation(
        "tfidf_oversampled_dev",
        dev,
        best["predictions"],
    )

    unseen_scores = save_evaluation(
        "tfidf_oversampled_dev_unseen_exact",
        dev_unseen,
        best["predictions"][unseen_indices],
    )

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": best["model"],
            "class_order": CLASSES,
            "condition": "random_oversampling",
            "classifier_config": best["config"],
            "vectorizer_config": baseline["representation"]["config"],
            "training_file_sha256": input_hashes["train.csv"],
            "sampling_seed": SEED,
        },
        OUTPUT / "models/tfidf_oversampled.joblib",
    )

    summary = {
        "condition": "random_oversampling",
        "sampling_policy": (
            "Retain every original row once; add within-class "
            "samples with replacement to the largest class count"
        ),
        "seed": SEED,
        "target_per_class": target,
        "original_examples": len(train),
        "balanced_examples": len(selected_indices),
        "added_examples": len(selected_indices) - len(train),
        "original_class_counts": {
            label: original_counts[label] for label in CLASSES
        },
        "balanced_class_counts": {
            label: balanced_counts[label] for label in CLASSES
        },
        "representation_policy": (
            "Reuse original-training TF-IDF vocabulary and IDF"
        ),
        "C_values": C_VALUES,
        "selection_metric": "Full-development macro-F1",
        "tie_break": "Smaller C, using ascending candidate order",
        "selected_C": best["config"]["C"],
        "input_sha256": input_hashes,
        "vectorizer_sha256": file_sha256(vectorizer_path),
        "sampling_indices_sha256": file_sha256(indices_path),
        "dev": full_scores,
        "dev_unseen_exact": unseen_scores,
        "trials": trials,
        "environment": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in [
                    "numpy", "scipy", "scikit-learn",
                    "joblib", "threadpoolctl",
                ]
            },
        },
    }

    save_json(
        OUTPUT / "metrics/oversampling_summary.json",
        summary,
    )

    print(f"\n{'=' * 72}")
    print("FULL-DEVELOPMENT COMPARISON")
    print(
        f"{'Condition':<20}"
        f"{'Accuracy':>12}"
        f"{'Macro-P':>12}"
        f"{'Macro-R':>12}"
        f"{'Macro-F1':>12}"
    )

    comparison = {
        name: result["dev"]
        for name, result in baseline["conditions"].items()
    }
    comparison["oversampled"] = full_scores

    for name, scores in comparison.items():
        print(
            f"{name:<20}"
            f"{100 * scores['accuracy']:>11.2f}%"
            f"{scores['macro_precision']:>12.4f}"
            f"{scores['macro_recall']:>12.4f}"
            f"{scores['macro_f1']:>12.4f}"
        )

    print("\nResults saved to:", OUTPUT)
    print("Original dataset files were not modified.")
    print("The test set was not loaded.")


if __name__ == "__main__":
    main()