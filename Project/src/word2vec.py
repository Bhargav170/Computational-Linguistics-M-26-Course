import gzip
import json
import time
import warnings
from importlib.metadata import version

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
    DATA,
    OUTPUT,
    CLASSES,
    SEED,
    calculate_metrics,
    file_sha256,
    load_split,
    save_json,
)

from glove import (
    TOKEN_PATTERN,
    tokenize,
    encode_comments,
    save_results,
)


VECTOR_FILE = (
    ROOT / "embeddings/word2vec/google_news_hf.bin.gz"
)

RESULT_ROOT = OUTPUT / "word2vec"

EXPECTED_SHA256 = (
    "21c05ae916a67a4da59b1d006903355cced7de7da1e42bff9f0504198c748da8"
)

DIMENSIONS = 300


def load_vectors(path, needed_words):
    """Read binary Word2Vec entries, retaining only needed words."""
    vectors = {}

    print(
        "\nReading compressed Word2Vec vectors...",
        flush=True,
    )

    with gzip.open(path, "rb") as handle:
        header = handle.readline().decode("ascii").strip()
        entries, dimensions = map(int, header.split())

        if entries != 3_000_000 or dimensions != DIMENSIONS:
            raise ValueError(
                f"Unexpected Word2Vec header: {header}"
            )

        bytes_per_vector = dimensions * 4

        for index in range(entries):
            word_bytes = bytearray()

            # Each entry contains a word, a space, then binary floats.
            while True:
                char = handle.read(1)

                if not char:
                    raise EOFError(
                        "Unexpected end while reading "
                        f"entry {index}"
                    )

                # Some files separate entries with newlines.
                if not word_bytes and char in (b"\n", b"\r"):
                    continue

                if char == b" ":
                    break

                word_bytes.extend(char)

            raw_vector = handle.read(bytes_per_vector)

            if len(raw_vector) != bytes_per_vector:
                raise EOFError(
                    f"Incomplete vector at entry {index}"
                )

            # Byte matching avoids decoding irrelevant vocabulary.
            if bytes(word_bytes) in needed_words:
                word = needed_words[bytes(word_bytes)]

                vector = np.frombuffer(
                    raw_vector,
                    dtype="<f4",
                ).copy()

                if not np.isfinite(vector).all():
                    raise ValueError(
                        f"Invalid vector for {word!r}"
                    )

                if word in vectors:
                    raise ValueError(
                        f"Duplicate vector for {word!r}"
                    )

                vectors[word] = vector

            if (index + 1) % 500000 == 0:
                print(
                    f"  Scanned {index + 1:,} / "
                    f"{entries:,} entries",
                    flush=True,
                )

        # Reading to EOF also triggers gzip integrity checking.
        trailing = handle.read()

        if trailing.strip():
            raise ValueError(
                "Unexpected data after the final vector"
            )

    print(
        f"Loaded {len(vectors):,} relevant word vectors."
    )

    return vectors, entries


def main():
    check_data()
    RESULTS = create_run(RESULT_ROOT, __file__)

    if not VECTOR_FILE.is_file():
        raise FileNotFoundError(VECTOR_FILE)

    print(
        "Verifying the embedding file...",
        flush=True,
    )

    vector_hash = file_sha256(VECTOR_FILE)

    if vector_hash != EXPECTED_SHA256:
        raise ValueError("Word2Vec checksum mismatch")

    baseline = json.loads(
        (OUTPUT / "metrics/baseline_summary.json").read_text(
            encoding="utf-8"
        )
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

    vocabulary = {
        token
        for tokens in train_tokens + dev_tokens
        for token in tokens
    }

    needed_words = {
        word.encode("utf-8"): word
        for word in vocabulary
    }

    vectors, entries = load_vectors(
        VECTOR_FILE,
        needed_words,
    )

    save_json(
        RESULTS / "download.json",
        {
            "source": (
                "https://huggingface.co/LoganKilpatrick/"
                "GoogleNews-vectors-negative300/resolve/main/"
                "GoogleNews-vectors-negative300.bin.gz"
            ),
            "local_path": str(
                VECTOR_FILE.relative_to(ROOT)
            ),
            "sha256": vector_hash,
            "checksum_matched": True,
            "gzip_integrity_passed": True,
            "entries_read": entries,
            "dimensions": DIMENSIONS,
        },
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
            f"\nTraining Word2Vec classifier, C={C}...",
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
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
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

        # Save completed trials after every configuration.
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

    settings = {
        "embedding": "Word2Vec Google News, 300 dimensions",
        "vector_file": str(
            VECTOR_FILE.relative_to(ROOT)
        ),
        "vector_sha256": vector_hash,
        "dimensions": DIMENSIONS,
        "lowercase": True,
        "token_pattern": TOKEN_PATTERN,
        "lookup": "Exact lowercase token; no case fallback",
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