from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/goemotions"
PROCESSED = ROOT / "data/processed/goemotions"
METRICS = ROOT / "outputs/metrics"

PROCESSED.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)

groups = {
    "Joy": [
        "admiration", "amusement", "approval", "caring",
        "desire", "excitement", "gratitude", "joy",
        "love", "optimism", "pride", "relief"
    ],
    "Anger": [
        "anger", "annoyance", "disapproval"
    ],
    "Disgust": [
        "disgust"
    ],
    "Sadness": [
        "disappointment", "embarrassment", "grief",
        "remorse", "sadness"
    ],
    "Fear": [
        "fear", "nervousness"
    ],
    "Surprise": [
        "confusion", "curiosity", "realization", "surprise"
    ],
    "Neutral": [
        "neutral"
    ]
}

mapping = {}

for group, emotions in groups.items():
    for emotion in emotions:
        if emotion in mapping:
            raise ValueError(f"Emotion assigned twice: {emotion}")
        mapping[emotion] = group

emotion_names = (RAW / "emotions.txt").read_text(
    encoding="utf-8"
).splitlines()

assert len(emotion_names) == 28
assert len(set(emotion_names)) == 28
assert set(mapping) == set(emotion_names)

expected_sizes = {
    "train": 43410,
    "dev": 5426,
    "test": 5427
}

audit = {
    "task": "Single-label classification into six emotion groups plus Neutral",
    "class_order": list(groups),
    "mapping": groups,
    "neutral_policy": (
        "Keep neutral-only examples; exclude neutral mixed with emotions"
    ),
    "mixed_group_policy": (
        "Keep examples mapping to exactly one group; "
        "exclude examples mapping to multiple groups"
    ),
    "text_processing": "None; original text preserved",
    "split_policy": "Original train/dev/test splits preserved",
    "source_sha256": {},
    "splits": {}
}

for filename in ["emotions.txt", "train.tsv", "dev.tsv", "test.tsv"]:
    audit["source_sha256"][filename] = hashlib.sha256(
        (RAW / filename).read_bytes()
    ).hexdigest()

for split, expected_size in expected_sizes.items():
    kept = []
    excluded = []
    counts = Counter()
    seen_ids = set()
    total = 0

    with (RAW / f"{split}.tsv").open(
        encoding="utf-8", newline=""
    ) as file:
        reader = csv.reader(
            file,
            delimiter="\t",
            quoting=csv.QUOTE_NONE
        )

        for row_number, row in enumerate(reader, start=1):
            if len(row) != 3:
                raise ValueError(
                    f"{split}, row {row_number}: expected 3 columns"
                )

            text, label_string, example_id = row

            try:
                label_ids = [
                    int(value) for value in label_string.split(",")
                ]
            except ValueError as error:
                raise ValueError(
                    f"{split}, row {row_number}: invalid label IDs"
                ) from error

            if not all(
                0 <= value < len(emotion_names)
                for value in label_ids
            ):
                raise ValueError(
                    f"{split}, row {row_number}: label ID out of range"
                )

            if not example_id:
                raise ValueError(
                    f"{split}, row {row_number}: missing example ID"
                )

            if example_id in seen_ids:
                raise ValueError(
                    f"{split}: duplicate ID {example_id}"
                )

            seen_ids.add(example_id)
            total += 1

            labels = [emotion_names[value] for value in label_ids]
            original_labels = ",".join(labels)
            mapped_groups = {mapping[label] for label in labels}

            if len(mapped_groups) != 1:
                if "Neutral" in mapped_groups:
                    reason = "neutral_mixed_with_emotion"
                else:
                    reason = "multiple_emotion_groups"

                excluded.append([
                    example_id,
                    original_labels,
                    reason
                ])
                continue

            final_label = next(iter(mapped_groups))

            kept.append([
                example_id,
                text,
                final_label,
                original_labels
            ])

            counts[final_label] += 1

    assert total == expected_size, (split, total, expected_size)
    assert total == len(kept) + len(excluded)
    assert sum(counts.values()) == len(kept)

    with (PROCESSED / f"{split}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "id", "text", "label", "original_labels"
        ])
        writer.writerows(kept)

    with (PROCESSED / f"{split}_excluded.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "id", "original_labels", "reason"
        ])
        writer.writerows(excluded)

    reasons = Counter(row[2] for row in excluded)

    class_percentages = {
        group: round(100 * counts[group] / len(kept), 2)
        if kept else 0.0
        for group in groups
    }

    audit["splits"][split] = {
        "original_examples": total,
        "retained_examples": len(kept),
        "excluded_examples": len(excluded),
        "retained_percentage": round(100 * len(kept) / total, 2),
        "exclusion_reasons": {
            "neutral_mixed_with_emotion": reasons[
                "neutral_mixed_with_emotion"
            ],
            "multiple_emotion_groups": reasons[
                "multiple_emotion_groups"
            ]
        },
        "class_counts": {
            group: counts[group] for group in groups
        },
        "class_percentages": class_percentages
    }

    print(f"\n{split.upper()}")
    print(f"Original: {total}")
    print(f"Retained: {len(kept)}")
    print(f"Excluded: {len(excluded)}")
    print(
        "Neutral mixed with emotion:",
        reasons["neutral_mixed_with_emotion"]
    )
    print(
        "Multiple emotion groups:",
        reasons["multiple_emotion_groups"]
    )

    for group in groups:
        print(
            f"  {group:<10} {counts[group]:>6}"
            f"  ({class_percentages[group]:.2f}%)"
        )

audit_path = METRICS / "goemotions_preprocessing.json"

audit_path.write_text(
    json.dumps(audit, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nProcessed datasets saved to:", PROCESSED)
print("Preprocessing audit saved to:", audit_path)