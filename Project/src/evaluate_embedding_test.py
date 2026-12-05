"""Evaluate the three archived GoEmotions embedding classifiers on held-out data."""

import argparse
import csv
from importlib.metadata import version
from itertools import combinations
import json
import warnings

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from common import CLASSES, DATA, OUTPUT, ROOT, file_sha256, load_split, save_json
from glove import DIMENSIONS, encode_comments, load_vectors as load_glove, save_results, tokenize
from word2vec import load_vectors as load_word2vec


RUNS = {
    "word2vec": "20261119_160724_888509Z",
    "glove": "20261119_160446_247567Z",
    "fasttext": "20261119_161004_963243Z",
}
MODEL_NAMES = {"word2vec": "Word2Vec", "glove": "GloVe", "fasttext": "fastText"}
TEST_HASHES = {
    "test": "078c6072a17700a93577ea31f0e91a86793cd7980470a97dfcba5a258b34c6d8",
    "test_unseen_exact": "a6304625eef9ce76d0b7423ededf540a4354909bf373dc709f070c423c4342c9",
}
RESULTS = OUTPUT / "embedding_test"
BOOTSTRAP_SEED = 2026
BOOTSTRAP_DRAWS = 5_000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_predictions(path, rows):
    with path.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    actual = [(row["id"], row["label"]) for row in rows]
    from_file = [(row["id"], row["true_label"]) for row in records]
    if actual != from_file:
        raise ValueError(f"The example IDs or gold labels in {path} differ from the split.")
    return np.array([row["predicted_label"] for row in records])


def load_splits():
    hashes = {
        name: file_sha256(DATA / f"{name}.csv")
        for name in ("train", "dev", *TEST_HASHES)
    }
    for name, expected in TEST_HASHES.items():
        if hashes[name] != expected:
            raise ValueError(f"{name}.csv differs from the archived GoEmotions split.")
    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")
    clean_test = load_split("test_unseen_exact")

    earlier_texts = {row["text"] for split in (train, dev) for row in split}
    clean_mask = np.array([row["text"] not in earlier_texts for row in test])
    if [row for row, keep in zip(test, clean_mask) if keep] != clean_test:
        raise ValueError("The exact-unseen subset does not match the original test split.")
    return {"dev": dev, "test": test, "test_unseen_exact": clean_test}, hashes, clean_mask


def get_vectors(model_name, path, tokens):
    if model_name == "word2vec":
        return load_word2vec(path, {token.encode("utf-8"): token for token in tokens})[0]
    if model_name == "glove":
        return load_glove(path, tokens)

    from subword import build_vectors, fasttext

    model = fasttext.load_model(str(path))
    if model.get_dimension() != DIMENSIONS:
        raise ValueError(f"Expected {DIMENSIONS} dimensions in {path}.")
    vectors, _ = build_vectors(model, tokens)
    return vectors


def evaluate(model_name, splits, hashes, clean_mask):
    print(f"\n{MODEL_NAMES[model_name]} on the archived test split", flush=True)
    run = OUTPUT / model_name / "extended" / RUNS[model_name]
    settings = read_json(run / "summary.json")["settings"]
    if model_name == "fasttext":
        paths = settings["source_sha256"]
        vector_path = ROOT / settings["embedding_file"]
        vector_hash = settings["embedding_sha256"]
        config = settings["selected_classifier_config"]
    else:
        paths = {name.removesuffix(".csv"): digest for name, digest in settings["input_sha256"].items()}
        vector_path = ROOT / settings["vector_file"]
        vector_hash = settings["vector_sha256"]
        config = settings["classifier_config"]

    for name in ("train", "dev"):
        if hashes[name] != paths[name]:
            raise ValueError(f"{name}.csv differs from the data used for {run}.")
    if not vector_path.is_file():
        raise FileNotFoundError(f"Missing the original {MODEL_NAMES[model_name]} vectors: {vector_path}")
    print(f"Verifying {vector_path.name}...", flush=True)
    if file_sha256(vector_path) != vector_hash:
        raise ValueError(f"{vector_path} differs from the vectors used to train this classifier.")

    model_path = run / "model.joblib"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The model is the local archive from the original project run.
        classifier = joblib.load(model_path)["classifier"]
    if classifier.n_features_in_ != DIMENSIONS or set(classifier.classes_) != set(CLASSES):
        raise ValueError(f"Unexpected input dimensions or classes in {model_path}.")
    params = classifier.get_params()
    if any(params[key] != value for key, value in config.items()):
        raise ValueError(f"The model settings in {model_path} differ from its archived summary.")

    dev_rows = splits["dev"]
    dev_reference = read_predictions(run / "dev/predictions.csv", dev_rows)
    test_rows = splits["test"]
    tokenized = [tokenize(row["text"]) for row in dev_rows + test_rows]
    tokens = {token for comment in tokenized for token in comment}
    vectors = get_vectors(model_name, vector_path, tokens)

    dev_features, _ = encode_comments(tokenized[:len(dev_rows)], vectors)
    test_features, test_coverage = encode_comments(tokenized[len(dev_rows):], vectors)
    with threadpool_limits(limits=4):
        dev_predictions = classifier.predict(dev_features)
        test_predictions = classifier.predict(test_features)
    dev_agreement = int(np.count_nonzero(dev_predictions == dev_reference))
    print(f"Development replay: {dev_agreement:,} / {len(dev_rows):,} predictions match.", flush=True)

    destination = RESULTS / model_name
    save_results(destination / "test", test_rows, test_predictions)
    save_results(destination / "test_unseen_exact", splits["test_unseen_exact"], test_predictions[clean_mask])
    save_json(destination / "run.json", {
        "development_run": str(run.relative_to(ROOT)),
        "parameters": config,
        "classifier_sha256": file_sha256(model_path),
        "embedding_sha256": vector_hash,
        "split_sha256": hashes,
        "test_coverage": test_coverage,
        "dev_predictions_matching": dev_agreement,
        "dev_examples": len(dev_rows),
        "versions": {
            name: version(name) for name in ("scikit-learn", "numpy", "joblib", "threadpoolctl")
        },
        "model_load_warnings": [str(warning.message) for warning in caught],
    })


def paired_intervals(gold, predictions):
    indices_by_class = [np.flatnonzero(gold == index) for index in range(len(CLASSES))]
    count = len(CLASSES)

    def macro_f1(encoded):
        confusion = np.bincount(encoded, minlength=count ** 2).reshape(count, count)
        numerator = 2 * confusion.diagonal()
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        return float(np.divide(
            numerator, denominator, out=np.zeros(count), where=denominator != 0
        ).mean())

    encoded = {name: count * gold + prediction for name, prediction in predictions.items()}
    scores = {name: np.empty(BOOTSTRAP_DRAWS) for name in encoded}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for draw in range(BOOTSTRAP_DRAWS):
        rows = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in indices_by_class
        ])
        for name, classes in encoded.items():
            scores[name][draw] = macro_f1(classes[rows])

    results = []
    for left, right in combinations(predictions, 2):
        lower, upper = np.quantile(scores[left] - scores[right], [0.025, 0.975])
        results.append({
            "left": left,
            "right": right,
            "difference": macro_f1(encoded[left]) - macro_f1(encoded[right]),
            "lower_95": float(lower),
            "upper_95": float(upper),
        })
    return results


def summarize(splits, hashes):
    by_model = {}
    predictions = {}
    to_index = {name: index for index, name in enumerate(CLASSES)}
    test_rows = splits["test"]
    gold = np.array([to_index[row["label"]] for row in test_rows])
    for name in RUNS:
        folder = RESULTS / name
        run = read_json(folder / "run.json")
        if run["split_sha256"] != hashes:
            raise ValueError(f"Run {folder} does not match the current test data.")
        by_model[name] = {
            "run": run,
            "test": read_json(folder / "test/metrics.json"),
            "test_unseen_exact": read_json(folder / "test_unseen_exact/metrics.json"),
        }
        predictions[name] = np.array([
            to_index[label] for label in read_predictions(folder / "test/predictions.csv", test_rows)
        ])

    output = RESULTS / "summary.json"
    save_json(output, {
        "models": by_model,
        "paired_bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "draws": BOOTSTRAP_DRAWS,
            "split": "test",
            "macro_f1_differences": paired_intervals(gold, predictions),
        },
    })

    metrics = ["examples", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
    with (RESULTS / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "split", *metrics])
        for name, record in by_model.items():
            for split in ("test", "test_unseen_exact"):
                writer.writerow([MODEL_NAMES[name], split, *(record[split][metric] for metric in metrics)])
    print(f"\nSaved the three-model comparison to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--model", choices=RUNS, help="Evaluate one archived classifier.")
    modes.add_argument("--summarize", action="store_true", help="Combine three completed runs.")
    args = parser.parse_args()

    splits, hashes, clean_mask = load_splits()
    if args.summarize:
        summarize(splits, hashes)
    elif args.model:
        evaluate(args.model, splits, hashes, clean_mask)
    else:
        for name in RUNS:
            evaluate(name, splits, hashes, clean_mask)
        summarize(splits, hashes)


if __name__ == "__main__":
    main()
