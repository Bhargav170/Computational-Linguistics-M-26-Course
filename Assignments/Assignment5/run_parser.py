import json
import traceback
from pathlib import Path

from isanlp_rst.parser import Parser
from paragraphs import PARAGRAPHS


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
TREES_DIR = OUTPUT_DIR / "trees"
RS3_DIR = OUTPUT_DIR / "rs3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TREES_DIR.mkdir(parents=True, exist_ok=True)
RS3_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Print RST tree recursively
# --------------------------------------------------

def print_tree(node, depth=0):
    if node is None:
        return

    indent = "  " * depth

    print(
        f"{indent}ID: {getattr(node, 'id', None)} | "
        f"Relation: {getattr(node, 'relation', None)} | "
        f"Nuclearity: {getattr(node, 'nuclearity', None)}"
    )

    print(f"{indent}Text: {getattr(node, 'text', '')}")

    left = getattr(node, "left", None)
    right = getattr(node, "right", None)

    if left is not None:
        print(f"{indent}LEFT:")
        print_tree(left, depth + 1)

    if right is not None:
        print(f"{indent}RIGHT:")
        print_tree(right, depth + 1)


# --------------------------------------------------
# Convert tree into JSON-compatible dictionary
# --------------------------------------------------

def serialize_tree(node):
    if node is None:
        return None

    return {
        "id": getattr(node, "id", None),
        "start": getattr(node, "start", None),
        "end": getattr(node, "end", None),
        "text": getattr(node, "text", ""),
        "relation": getattr(node, "relation", None),
        "nuclearity": getattr(node, "nuclearity", None),
        "left": serialize_tree(getattr(node, "left", None)),
        "right": serialize_tree(getattr(node, "right", None)),
    }


# --------------------------------------------------
# Main parser pipeline
# --------------------------------------------------

def main():
    print("=" * 70)
    print("RST DISCOURSE PARSER")
    print("=" * 70)

    print(f"Paragraphs loaded: {len(PARAGRAPHS)}")
    print(f"Output directory: {OUTPUT_DIR}")

    if len(PARAGRAPHS) != 10:
        raise ValueError(
            f"Expected 10 paragraphs, but found {len(PARAGRAPHS)}."
        )

    # Initialize the pretrained model only once.
    print("\nLoading pretrained RST model...", flush=True)

    parser = Parser(
        hf_model_name="tchewik/isanlp_rst_v3",
        hf_model_version="rstdt",
        cuda_device=-1,
    )

    print("Model loaded successfully.", flush=True)

    results = []

    # Process paragraphs sequentially to limit memory use.
    for index, paragraph in enumerate(PARAGRAPHS, start=1):
        paragraph_id = paragraph["id"]
        text = paragraph["text"]

        print("\n" + "=" * 70)
        print(f"PARAGRAPH {index}/10")
        print("=" * 70, flush=True)

        try:
            parsed = parser(text)

            if "rst" not in parsed or not parsed["rst"]:
                raise RuntimeError("The parser returned no RST tree.")

            tree = parsed["rst"][0]

            # Print complete discourse tree.
            print("\nDISCOURSE TREE:")
            print_tree(tree)

            # Save tree as JSON.
            tree_json = serialize_tree(tree)
            json_path = TREES_DIR / f"paragraph_{paragraph_id}.json"

            with json_path.open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "paragraph_id": paragraph_id,
                        "original_text": text,
                        "tree": tree_json,
                    },
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            # Save tree in RS3 format.
            rs3_path = RS3_DIR / f"paragraph_{paragraph_id}.rs3"
            tree.to_rs3(str(rs3_path))

            results.append({
                "paragraph_id": paragraph_id,
                "status": "success",
                "tree_json": str(json_path.relative_to(BASE_DIR)),
                "tree_rs3": str(rs3_path.relative_to(BASE_DIR)),
                "tree": tree_json,
            })

            print(f"\nJSON saved: {json_path}")
            print(f"RS3 saved:  {rs3_path}", flush=True)

        except Exception as error:
            print(
                f"\nERROR processing paragraph {paragraph_id}: {error}",
                flush=True,
            )
            traceback.print_exc()

            results.append({
                "paragraph_id": paragraph_id,
                "status": "failed",
                "error": str(error),
            })

    # Save combined results.
    combined_path = OUTPUT_DIR / "all_trees.json"

    with combined_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    successful = sum(
        result["status"] == "success"
        for result in results
    )

    failed = len(results) - successful

    print("\n" + "=" * 70)
    print("PARSER SUMMARY")
    print("=" * 70)
    print(f"Total paragraphs:      {len(PARAGRAPHS)}")
    print(f"Successfully parsed:   {successful}")
    print(f"Failed:                {failed}")
    print(f"Combined results:      {combined_path}")
    print("=" * 70)

    if failed:
        print(
            "\nSome paragraphs failed. Review the error messages above."
        )


if __name__ == "__main__":
    main()