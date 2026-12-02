import csv
import json
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "all_trees.json"
OUTPUT_DIR = BASE_DIR / "outputs" / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def walk_tree(node, paragraph_id, rows, parent_id=None, depth=0):
    """Collect each node from a serialized binary RST tree."""
    if not isinstance(node, dict):
        return

    node_id = node.get("id")
    left = node.get("left")
    right = node.get("right")

    # A leaf is normally a node with no children. Keep leaves too,
    # but relation/nuclearity frequencies are counted for internal nodes.
    is_leaf = not isinstance(left, dict) and not isinstance(right, dict)

    rows.append({
        "paragraph_id": paragraph_id,
        "node_id": node_id,
        "parent_id": parent_id,
        "depth": depth,
        "is_leaf": is_leaf,
        "start": node.get("start"),
        "end": node.get("end"),
        "relation": node.get("relation"),
        "nuclearity": node.get("nuclearity"),
        "text": node.get("text", ""),
    })

    if isinstance(left, dict):
        walk_tree(left, paragraph_id, rows, node_id, depth + 1)
    if isinstance(right, dict):
        walk_tree(right, paragraph_id, rows, node_id, depth + 1)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Run run_parser.py first."
        )

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        parsed_results = json.load(f)

    all_rows = []
    paragraph_summaries = []
    failed_paragraphs = []

    for item in parsed_results:
        paragraph_id = item.get("paragraph_id", "unknown")
        status = item.get("status")

        if status != "success":
            failed_paragraphs.append({
                "paragraph_id": paragraph_id,
                "error": item.get("error", "Unknown parser failure"),
            })
            continue

        tree = item.get("tree")
        if not isinstance(tree, dict):
            failed_paragraphs.append({
                "paragraph_id": paragraph_id,
                "error": "No serialized tree found in result JSON",
            })
            continue

        rows = []
        walk_tree(tree, paragraph_id, rows)

        internal_nodes = [row for row in rows if not row["is_leaf"]]
        relation_counts = Counter(
            row["relation"] for row in internal_nodes if row["relation"]
        )
        nuclearity_counts = Counter(
            row["nuclearity"] for row in internal_nodes if row["nuclearity"]
        )

        paragraph_summaries.append({
            "paragraph_id": paragraph_id,
            "original_text": item.get("original_text", ""),
            "root_relation": tree.get("relation"),
            "root_nuclearity": tree.get("nuclearity"),
            "total_nodes": len(rows),
            "internal_nodes": len(internal_nodes),
            "leaf_nodes": sum(row["is_leaf"] for row in rows),
            "relation_counts": dict(sorted(relation_counts.items())),
            "nuclearity_counts": dict(sorted(nuclearity_counts.items())),
            "nodes": rows,
        })
        all_rows.extend(rows)

    # Full per-paragraph analysis.
    summary_path = OUTPUT_DIR / "rst_analysis.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source_file": str(INPUT_FILE.relative_to(BASE_DIR)),
                "paragraphs_processed": len(paragraph_summaries),
                "failed_paragraphs": failed_paragraphs,
                "paragraphs": paragraph_summaries,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Node-level CSV: useful for the report and further modelling.
    csv_path = OUTPUT_DIR / "rst_nodes.csv"
    fieldnames = [
        "paragraph_id", "node_id", "parent_id", "depth", "is_leaf",
        "start", "end", "relation", "nuclearity", "text"
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Aggregate counts across internal nodes only.
    internal_rows = [row for row in all_rows if not row["is_leaf"]]
    relation_counts = Counter(
        row["relation"] for row in internal_rows if row["relation"]
    )
    nuclearity_counts = Counter(
        row["nuclearity"] for row in internal_rows if row["nuclearity"]
    )

    counts_path = OUTPUT_DIR / "relation_counts.json"
    with counts_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "internal_nodes_counted": len(internal_rows),
                "relation_counts": dict(relation_counts.most_common()),
                "nuclearity_counts": dict(nuclearity_counts.most_common()),
                "failed_paragraphs": failed_paragraphs,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 65)
    print("RST TREE ANALYSIS")
    print("=" * 65)
    print(f"Input: {INPUT_FILE}")
    print(f"Paragraphs successfully analysed: {len(paragraph_summaries)}")
    print(f"Failed/missing paragraphs: {len(failed_paragraphs)}")
    print(f"Internal nodes counted: {len(internal_rows)}")

    print("\nRhetorical relation frequencies (internal nodes):")
    for relation, count in relation_counts.most_common():
        print(f"  {relation}: {count}")

    print("\nNuclearity frequencies (internal nodes):")
    for nuclearity, count in nuclearity_counts.most_common():
        print(f"  {nuclearity}: {count}")

    print("\nFiles created:")
    print(f"  {summary_path}")
    print(f"  {csv_path}")
    print(f"  {counts_path}")

    if failed_paragraphs:
        print("\nWarnings:")
        for item in failed_paragraphs:
            print(f"  Paragraph {item['paragraph_id']}: {item['error']}")


if __name__ == "__main__":
    main()
