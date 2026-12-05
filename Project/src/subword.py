from collections import Counter
from importlib.metadata import version
from time import perf_counter
import gc
import platform
import warnings

import fasttext
import joblib
import numpy as np

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from tuning import (
    C_VALUES,
    create_run,
    finish_run,
    check_data,
)

from common import (
    ROOT,
    OUTPUT,
    CLASSES,
    SEED,
    load_split,
    calculate_metrics,
    save_json,
    file_sha256,
)

from glove import (
    tokenize,
    encode_comments,
    save_results,
)


MODEL_FILE = ROOT / "embeddings/fasttext/cc.en.300.bin"
RESULT_ROOT = OUTPUT / "fasttext"

DIMENSIONS = 300


def reconstruct_vector(model, token):
    """
    Average the underlying word/subword components.

    This avoids the per-word normalization observed in
    get_word_vector() in the installed fastText package.
    """
    _, component_ids = model.get_subwords(token)

    if len(component_ids) == 0:
        return None

    vector = np.zeros(
        DIMENSIONS,
        dtype=np.float64,
    )

    for component_id in component_ids:
        component = np.asarray(
            model.get_input_vector(int(component_id)),
            dtype=np.float64,
        )

        if component.shape != (DIMENSIONS,):
            raise ValueError(
                f"Unexpected component shape for {token!r}: "
                f"{component.shape}"
            )

        if not np.isfinite(component).all():
            raise ValueError(
                f"Non-finite component values for {token!r}"
            )

        vector += component

    vector /= len(component_ids)

    if not np.isfinite(vector).all():
        raise ValueError(
            f"Non-finite vector for {token!r}"
        )

    if np.linalg.norm(vector) == 0.0:
        return None

    return vector


def build_vectors(model, needed_tokens):
    vectors = {}
    token_status = {}

    print(
        f"\nBuilding vectors for "
        f"{len(needed_tokens):,} token types...",
        flush=True,
    )

    for number, token in enumerate(
        sorted(needed_tokens),
        start=1,
    ):
        in_vocabulary = model.get_word_id(token) >= 0
        vector = reconstruct_vector(model, token)

        if vector is None:
            token_status[token] = "no_vector"
        else:
            vectors[token] = vector
            token_status[token] = (
                "in_vocabulary"
                if in_vocabulary
                else "oov_with_subwords"
            )

        if number % 5000 == 0:
            print(
                f"  Processed {number:,} / "
                f"{len(needed_tokens):,} token types",
                flush=True,
            )

    return vectors, token_status


def coverage_report(tokenized_comments, token_status):
    counts = Counter(
        token
        for comment in tokenized_comments
        for token in comment
    )

    total_occurrences = sum(counts.values())
    total_types = len(counts)

    occurrence_counts = Counter()
    type_counts = Counter()

    for token, count in counts.items():
        status = token_status[token]
        occurrence_counts[status] += count
        type_counts[status] += 1

    categories = {}

    for status in [
        "in_vocabulary",
        "oov_with_subwords",
        "no_vector",
    ]:
        occurrences = occurrence_counts[status]

        categories[status] = {
            "token_occurrences": occurrences,
            "token_types": type_counts[status],
            "percentage_of_token_occurrences": (
                100.0 * occurrences / total_occurrences
                if total_occurrences else 0.0
            ),
        }

    covered = (
        occurrence_counts["in_vocabulary"]
        + occurrence_counts["oov_with_subwords"]
    )

    return {
        "comments": len(tokenized_comments),
        "token_occurrences": total_occurrences,
        "token_types": total_types,
        "categories": categories,
        "usable_vector_coverage_percentage": (
            100.0 * covered / total_occurrences
            if total_occurrences else 0.0
        ),
        "comments_without_usable_tokens": sum(
            not any(
                token_status[token] != "no_vector"
                for token in comment
            )
            for comment in tokenized_comments
        ),
        "most_frequent_oov_with_subwords": [
            {"token": token, "count": count}
            for token, count in counts.most_common()
            if token_status[token] == "oov_with_subwords"
        ][:30],
        "most_frequent_tokens_without_vectors": [
            {"token": token, "count": count}
            for token, count in counts.most_common()
            if token_status[token] == "no_vector"
        ][:30],
    }


def print_coverage(name, report):
    print(f"\n{name} COVERAGE")

    for status, detail in report["categories"].items():
        print(
            f"  {status}: "
            f"{detail['token_occurrences']:,} occurrences "
            f"({detail['percentage_of_token_occurrences']:.2f}%)"
        )

    print(
        "  Usable vector coverage: "
        f"{report['usable_vector_coverage_percentage']:.2f}%"
    )

    print(
        "  Comments without usable tokens:",
        report["comments_without_usable_tokens"],
    )


def main():
    check_data()
    RESULTS = create_run(RESULT_ROOT, __file__)

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"fastText model not found: {MODEL_FILE}"
        )

    train = load_split("train")
    dev = load_split("dev")
    saved_unseen = load_split("dev_unseen_exact")

    train_ids = {
        row["id"]
        for row in train
    }

    dev_ids = {
        row["id"]
        for row in dev
    }

    if train_ids & dev_ids:
        raise ValueError(
            "Training and development IDs overlap."
        )

    train_texts = {
        row["text"]
        for row in train
    }

    unseen_mask = np.array(
        [
            row["text"] not in train_texts
            for row in dev
        ],
        dtype=bool,
    )

    dev_unseen = [
        row
        for row, retain in zip(dev, unseen_mask)
        if retain
    ]

    if not dev_unseen:
        raise ValueError(
            "No unseen development comments remain."
        )

    if dev_unseen != saved_unseen:
        raise ValueError(
            "dev_unseen_exact.csv does not match the subset "
            "computed from train.csv and dev.csv."
        )

    print(f"Training examples: {len(train):,}")
    print(f"Development examples: {len(dev):,}")
    print(
        f"Unseen development examples: {len(dev_unseen):,}"
    )

    train_tokens = [
        tokenize(row["text"])
        for row in train
    ]

    dev_tokens = [
        tokenize(row["text"])
        for row in dev
    ]

    needed_tokens = {
        token
        for comments in [train_tokens, dev_tokens]
        for comment in comments
        for token in comment
    }

    print(
        "\nLoading fastText model...",
        flush=True,
    )

    start = perf_counter()

    embedding_model = fasttext.load_model(
        str(MODEL_FILE)
    )

    loading_seconds = perf_counter() - start

    if embedding_model.get_dimension() != DIMENSIONS:
        raise ValueError(
            "Expected 300-dimensional fastText vectors."
        )

    start = perf_counter()

    vectors, token_status = build_vectors(
        embedding_model,
        needed_tokens,
    )

    extraction_seconds = perf_counter() - start

    # Release the large embedding model before classifier training.
    del embedding_model
    gc.collect()

    coverage = {
        "definition": (
            "Vocabulary membership and usable subword "
            "representations are reported separately. "
            "Counts include punctuation and repeated "
            "token occurrences."
        ),
        "train": coverage_report(
            train_tokens,
            token_status,
        ),
        "dev": coverage_report(
            dev_tokens,
            token_status,
        ),
    }

    print_coverage("TRAIN", coverage["train"])
    print_coverage("DEV", coverage["dev"])

    print(
        "\nBuilding comment vectors...",
        flush=True,
    )

    start = perf_counter()

    # Same mean pooling and comment L2 normalization as GloVe.
    train_features, _ = encode_comments(
        train_tokens,
        vectors,
    )

    dev_features, _ = encode_comments(
        dev_tokens,
        vectors,
    )

    encoding_seconds = perf_counter() - start

    for name, features, rows in [
        ("train", train_features, train),
        ("dev", dev_features, dev),
    ]:
        if features.shape != (len(rows), DIMENSIONS):
            raise ValueError(
                f"Unexpected {name} feature shape."
            )

        if not np.isfinite(features).all():
            raise ValueError(
                f"Non-finite {name} comment vectors."
            )

        coverage[name]["zero_vector_comments"] = int(
            np.sum(
                np.linalg.norm(features, axis=1) == 0.0
            )
        )

    save_json(
        RESULTS / "coverage.json",
        coverage,
    )

    del vectors
    gc.collect()

    train_labels = np.array([
        row["label"]
        for row in train
    ])

    dev_labels = np.array([
        row["label"]
        for row in dev
    ])

    trials = []
    best_model = None
    best_config = None
    best_score = -1.0

    for c_value in C_VALUES:
        config = {
            "C": c_value,
            "class_weight": None,
            "solver": "lbfgs",
            "max_iter": 2000,
            "tol": 1e-4,
            "random_state": SEED,
        }

        print(
            f"\nTraining fastText classifier, C={c_value}...",
            flush=True,
        )

        classifier = LogisticRegression(**config)
        start = perf_counter()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            with threadpool_limits(limits=4):
                classifier.fit(
                    train_features,
                    train_labels,
                )

        training_seconds = perf_counter() - start

        convergence_messages = [
            str(item.message)
            for item in caught
            if issubclass(
                item.category,
                ConvergenceWarning,
            )
        ]

        other_messages = [
            str(item.message)
            for item in caught
            if not issubclass(
                item.category,
                ConvergenceWarning,
            )
        ]

        for message in other_messages:
            print("Warning:", message)

        predictions = classifier.predict(
            dev_features
        )

        scores = calculate_metrics(
            dev_labels,
            predictions,
        )

        trial = {
            "config": config,
            "training_seconds": training_seconds,
            "iterations": classifier.n_iter_.tolist(),
            "converged": not convergence_messages,
            "convergence_warnings": convergence_messages,
            "other_warnings": other_messages,
            "validation": scores,
        }

        trials.append(trial)

        # Save completed trials after each configuration.
        save_json(
            RESULTS / "tuning.json",
            trials,
        )

        print(
            f"Accuracy: {100 * scores['accuracy']:.2f}%"
        )
        print(
            f"Macro-F1: {scores['macro_f1']:.4f}"
        )
        print("Converged:", trial["converged"])

        if (
            trial["converged"]
            and scores["macro_f1"] > best_score
        ):
            best_score = scores["macro_f1"]
            best_model = classifier
            best_config = config.copy()

    save_json(
        RESULTS / "tuning.json",
        trials,
    )

    if any(
        not trial["converged"]
        for trial in trials
    ):
        raise RuntimeError(
            "At least one configuration did not converge. "
            "Tuning results were saved; resolve convergence "
            "before using these results."
        )

    if best_model is None:
        raise RuntimeError(
            "No valid classifier was selected."
        )

    predictions = best_model.predict(
        dev_features
    )

    save_results(
        RESULTS / "dev",
        dev,
        predictions,
    )

    save_results(
        RESULTS / "dev_unseen",
        dev_unseen,
        predictions[unseen_mask],
    )

    print(
        "\nRecording the embedding file hash...",
        flush=True,
    )

    embedding_hash = file_sha256(MODEL_FILE)

    data_folder = (
        ROOT / "data/processed/goemotions"
    )

    settings = {
        "representation": (
            "fastText component-average word vectors"
        ),
        "embedding_file": str(
            MODEL_FILE.relative_to(ROOT)
        ),
        "embedding_sha256": embedding_hash,
        "dimensions": DIMENSIONS,
        "tokenization": (
            "Shared glove.tokenize function; lowercase; "
            "punctuation retained; no stopword removal"
        ),
        "word_vector": (
            "Arithmetic mean of get_input_vector() "
            "components returned by get_subwords(); "
            "no per-word normalization"
        ),
        "comment_vector": (
            "Arithmetic mean over usable token occurrences, "
            "followed by L2 normalization"
        ),
        "missing_vector_policy": (
            "Skip tokens with no components or a zero "
            "component average; retain comments with no "
            "usable tokens as zero vectors"
        ),
        "training_condition": (
            "Original training data, unweighted"
        ),
        "class_order": CLASSES,
        "C_values": C_VALUES,
        "selected_classifier_config": best_config,
        "selection_metric": (
            "Full-development macro-F1"
        ),
        "tie_policy": (
            "First C in ascending grid order"
        ),
        "seed": SEED,
        "source_sha256": {
            split: file_sha256(
                data_folder / f"{split}.csv"
            )
            for split in [
                "train",
                "dev",
                "dev_unseen_exact",
            ]
        },
        "script_sha256": {
            name: file_sha256(
                ROOT / "src" / name
            )
            for name in [
                "common.py",
                "glove.py",
                "subword.py",
            ]
        },
        "versions": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in [
                    "fasttext-community",
                    "numpy",
                    "scikit-learn",
                    "joblib",
                    "threadpoolctl",
                ]
            },
        },
    }

    summary = {
        "settings": settings,
        "timing_seconds": {
            "model_loading": loading_seconds,
            "word_vector_extraction": extraction_seconds,
            "comment_encoding": encoding_seconds,
        },
        "coverage": coverage,
        "dev": calculate_metrics(
            dev_labels,
            predictions,
        ),
        "dev_unseen": calculate_metrics(
            dev_labels[unseen_mask],
            predictions[unseen_mask],
        ),
        "test_loaded": False,
    }

    save_json(
        RESULTS / "summary.json",
        summary,
    )

    joblib.dump(
        {
            "classifier": best_model,
            "settings": settings,
            "class_order": CLASSES,
        },
        RESULTS / "model.joblib",
    )

    finish_run(
        RESULTS,
        best_config["C"],
    )

    print(
        "\nSelected C:",
        best_config["C"],
    )
    print("Results saved to:", RESULTS)
    print("The test set was not loaded.")


if __name__ == "__main__":
    main()