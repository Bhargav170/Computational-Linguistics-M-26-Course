"""Shared settings for the extended embedding comparison."""

from datetime import datetime, timezone
from pathlib import Path
import json
import shutil

from common import (
    DATA,
    ROOT,
    OUTPUT,
    file_sha256,
    save_json,
)


C_VALUES = [0.1, 1.0, 10.0, 100.0, 1000.0]


def check_data():
    """Check that the input files match the original baseline run."""
    baseline_path = OUTPUT / "metrics/baseline_summary.json"

    baseline = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )

    filenames = [
        "train.csv",
        "dev.csv",
        "dev_unseen_exact.csv",
    ]

    current_hashes = {
        name: file_sha256(DATA / name)
        for name in filenames
    }

    if current_hashes != baseline["input_sha256"]:
        raise ValueError(
            "Data differs from the original baseline run."
        )


def create_run(experiment_folder, script_file):
    """Create a unique output directory and save the source code."""
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%fZ"
    )

    folder = experiment_folder / "extended" / timestamp
    folder.mkdir(parents=True, exist_ok=False)

    source_folder = folder / "source"
    source_folder.mkdir()

    script_names = sorted({
        "common.py",
        "glove.py",
        "tuning.py",
        Path(script_file).name,
    })

    for name in script_names:
        shutil.copy2(
            ROOT / "src" / name,
            source_folder / name,
        )

    save_json(
        folder / "run.json",
        {
            "status": "started",
            "C_values": C_VALUES,
            "selection_metric": "Full-development macro-F1",
            "test_loaded": False,
            "source_sha256": {
                name: file_sha256(source_folder / name)
                for name in script_names
            },
        },
    )

    print("Extended grid:", C_VALUES, flush=True)
    print("New run folder:", folder, flush=True)

    return folder


def finish_run(folder, selected_c):
    """Mark a successfully completed experiment."""
    path = folder / "run.json"

    record = json.loads(
        path.read_text(encoding="utf-8")
    )

    at_boundary = selected_c in (
        C_VALUES[0],
        C_VALUES[-1],
    )

    record.update({
        "status": "completed",
        "selected_C": selected_c,
        "selected_at_grid_boundary": at_boundary,
        "completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    })

    save_json(path, record)

    if at_boundary:
        print(
            "Selected C is at a grid boundary; "
            "report it as best within this grid."
        )