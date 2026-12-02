"""Build a PDF report from the project's generated outputs.

Run after running parser, analysis, summaries, and evaluation:
    python3 build_report.py

The report includes the original paragraphs, selected rule-based summaries,
baseline summary texts, parser root information, and computed metrics. For
submission, add/verify tree figures or RS3 visualizations and replace baseline
texts with actual ChatGPT outputs if the instructor requires live ChatGPT
outputs rather than manually drafted baselines.
"""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    KeepTogether
)

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "report.pdf"


def load_json(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return None


def para(text, style):
    return Paragraph(escape(str(text or "")).replace("\n", "<br/>"), style)


def main():
    parser_data = load_json(BASE / "outputs" / "all_trees.json") or []
    analysis_data = load_json(BASE / "outputs" / "analysis" / "relation_counts.json") or {}
    summaries = load_json(BASE / "outputs" / "summaries" / "summaries.json") or []
    evaluation = load_json(BASE / "outputs" / "evaluation" / "evaluation.json") or {}
    logreg = load_json(BASE / "outputs" / "logreg" / "logreg_report.json") or {}

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER,
        fontSize=19, leading=23, spaceAfter=18
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading1"], fontSize=14,
        leading=17, spaceBefore=12, spaceAfter=8
    ))
    styles.add(ParagraphStyle(
        name="SubSection", parent=styles["Heading2"], fontSize=11,
        leading=14, spaceBefore=8, spaceAfter=5
    ))
    styles.add(ParagraphStyle(
        name="BodySmall", parent=styles["BodyText"], fontSize=8.5,
        leading=11, spaceAfter=6, wordWrap="CJK"
    ))
    styles.add(ParagraphStyle(
        name="MonoSmall", parent=styles["Code"], fontSize=7.5, leading=9
    ))

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4,
        rightMargin=1.7*cm, leftMargin=1.7*cm,
        topMargin=1.6*cm, bottomMargin=1.6*cm
    )
    story = []
    story.append(para("Discourse-based Text Summarization using Rhetorical Structure Theory", styles["TitleCenter"]))
    story.append(para("Assignment Report", styles["Heading2"]))
    story.append(para(
        "Name: ____________________    Roll number: ____________________    Course: ____________________",
        styles["BodyText"]))
    story.append(Spacer(1, 10))
    story.append(para("Abstract", styles["Section"]))
    story.append(para(
        "This project applies a pretrained Rhetorical Structure Theory (RST) parser to ten English paragraphs. "
        "The exported discourse trees are analysed for rhetorical relations and nuclearity. A simple extractive "
        "heuristic ranks sentences using EDU overlap, nuclearity context, tree depth, relation priors, and sentence "
        "position. The project also includes a baseline-summary comparison and an exploratory logistic-regression "
        "experiment using manually assigned key-sentence labels. All reported metrics should be interpreted in light "
        "of the small dataset and the manual nature of the reference annotations.", styles["BodySmall"]))

    story.append(para("1. Method and parser", styles["Section"]))
    successful = sum(x.get("status") == "success" for x in parser_data)
    story.append(para(
        f"The parser output contains {successful} successful parses out of {len(parser_data)} result records. "
        "The model is loaded through isanlp-rst using the pretrained tchewik/isanlp_rst_v3 model, rstdt version. "
        "The .rs3 exports preserve the tree structures for inspection. A successful run confirms execution, not "
        "that every predicted discourse relation is linguistically correct.", styles["BodySmall"]))
    story.append(para("2. Nuclearity and relation distribution", styles["Section"]))
    rels = analysis_data.get("relation_counts", {})
    nucs = analysis_data.get("nuclearity_counts", {})
    if rels:
        data = [["Relation", "Count"]] + [[str(k), str(v)] for k, v in rels.items()]
        table = Table(data, colWidths=[8*cm, 3*cm], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
            ("FONTSIZE", (0,0), (-1,-1), 8),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
        ]))
        story.append(table)
    else:
        story.append(para("Run analyse_trees.py to populate relation counts.", styles["BodySmall"]))
    story.append(Spacer(1, 8))
    story.append(para("Nuclearity counts: " + (", ".join(f"{k}: {v}" for k,v in nucs.items()) if nucs else "not available"), styles["BodySmall"]))

    story.append(para("3. Rule-based summaries and original paragraphs", styles["Section"]))
    story.append(para(
        "The heuristic assigns more importance to nucleus-supported content than satellite-supported content, "
        "discounts deeper tree levels, and applies small priors to selected relation types and sentence position. "
        "The exact selected sentences and scores are exported to outputs/summaries/summaries.json.", styles["BodySmall"]))
    for row in summaries:
        story.append(para(f"Paragraph {row['paragraph_id']}", styles["SubSection"]))
        story.append(para("<b>Original:</b> " + escape(row.get("original_paragraph", "")), styles["BodySmall"]))
        story.append(para("<b>Rule-based extractive summary:</b> " + escape(row.get("rule_based_summary", "")), styles["BodySmall"]))
        story.append(para("<b>Baseline summary:</b> " + escape(row.get("chatgpt_baseline_summary", "")), styles["BodySmall"]))
        story.append(para(
            "<b>Selected sentence indices:</b> " + escape(str(row.get("selected_sentence_indices", []))) +
            " | Gold key sentence indices: " + escape(str(row.get("gold_key_sentence_indices", []))),
            styles["BodySmall"]))

    story.append(para("4. Evaluation", styles["Section"]))
    micro = evaluation.get("rule_based_micro_sentence_level", {})
    macro = evaluation.get("rule_based_macro_sentence_level", {})
    if micro:
        story.append(para("Rule-based micro sentence-level metrics: " + "; ".join(f"{k} = {v}" for k,v in micro.items()), styles["BodySmall"]))
        story.append(para("Rule-based macro sentence-level metrics: " + "; ".join(f"{k} = {v}" for k,v in macro.items()), styles["BodySmall"]))
        story.append(para(
            "Macro unigram-overlap F1 — rule-based: " +
            str(evaluation.get("rule_based_macro_unigram_overlap_f1", "n/a")) +
            "; baseline: " + str(evaluation.get("baseline_macro_unigram_overlap_f1", "n/a")),
            styles["BodySmall"]))
    else:
        story.append(para("Run evaluate_summaries.py to populate the evaluation metrics.", styles["BodySmall"]))
    story.append(para(
        "The gold key-sentence indices are manual annotations, not a universally accepted gold standard. "
        "Sentence-level Accuracy/Precision/Recall/F1 evaluates which original sentences were selected. "
        "Unigram-overlap precision/recall/F1 compares summary words with the reference text and is not semantic accuracy. "
        "The baseline summary strings in this project are drafted texts unless replaced by actual ChatGPT outputs; "
        "do not describe them as live ChatGPT generations without doing that step.", styles["BodySmall"]))

    story.append(para("5. Discussion", styles["Section"]))
    story.append(para(
        "RST provides a principled way to distinguish central discourse content from supporting material. "
        "A nucleus-first heuristic is interpretable and inexpensive, but it may miss important satellites that provide "
        "causes, evidence, concessions, or contextual details. Matching EDU leaves to sentences by token overlap is "
        "approximate, especially when a sentence contains multiple EDUs or an EDU crosses sentence boundaries. "
        "Relation priors are hand-set and can overfit these ten examples. Further improvements include manual validation "
        "of tree relations, sentence/EDU alignment, a stronger reference annotation protocol, multiple annotators, "
        "semantic evaluation, and tuning weights on a larger dataset.", styles["BodySmall"]))

    story.append(para("6. Extra credit: logistic regression", styles["Section"]))
    metrics = logreg.get("leave_one_paragraph_out_metrics", {})
    if metrics:
        story.append(para(
            "Leave-one-paragraph-out metrics: " + "; ".join(f"{k} = {v:.4f}" for k,v in metrics.items()),
            styles["BodySmall"]))
        top = logreg.get("top_coefficients_by_absolute_magnitude", [])[:12]
        if top:
            data = [["Feature", "Coefficient"]] + [[x["feature"], f'{x["coefficient"]:+.4f}'] for x in top]
            table = Table(data, colWidths=[11*cm, 3*cm], repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
                ("FONTSIZE", (0,0), (-1,-1), 7.5),
                ("VALIGN", (0,0), (-1,-1), "TOP"),
            ]))
            story.append(table)
        story.append(para(
            "Positive coefficients increase the model's predicted odds that a sentence is labelled key; negative "
            "coefficients decrease them, holding other features fixed. Relation features are split by nuclearity path "
            "(N or S). With only ten paragraphs and manually assigned labels, these coefficients are exploratory and "
            "cannot establish broad claims about RST theory.", styles["BodySmall"]))
    else:
        story.append(para("Run train_logreg.py to populate the extra-credit results.", styles["BodySmall"]))

    story.append(para("7. Limitations and conclusion", styles["Section"]))
    story.append(para(
        "The system is transparent and reproducible but depends on parser predictions, heuristic weights, and manual "
        "reference labels. The dataset is too small for strong generalization claims. Results should be interpreted as "
        "a compact demonstration of RST-informed summarization rather than a definitive comparison of summarization methods.",
        styles["BodySmall"]))
    story.append(para("References", styles["Section"]))
    story.append(para(
        "Mann, W. C., & Thompson, S. A. (1988). Rhetorical Structure Theory: Toward a Functional Theory of Text Organization. "
        "Text, 8(3), 243–281.<br/>"
        "isanlp-rst pretrained parser and the tchewik/isanlp_rst_v3 model; consult the package/model documentation used for installation.",
        styles["BodySmall"]))

    doc.build(story)
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
