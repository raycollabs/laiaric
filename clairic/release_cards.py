"""Sample: Render ASD-STE100 model card and source table for Step S12 release."""


def render_model_card(model_name, base_model, license_name, eval_report, sources):
    # Sample: Format model card markdown with Apache-2.0 license, S11 metrics, and source table.
    lines = [
        f"# {model_name}",
        "",
        f"- License: `{license_name}`",
        f"- Base model: `{base_model}`",
        "- Input format: text only",
        "- Teacher mode: Option B (local agent draft plus open-weight teacher)",
        "",
        "## Evaluation metrics",
        "",
        f"- Schema-valid rate: {eval_report.get('schema_valid_rate', 0.0):.4f}",
        f"- Field F1: {eval_report.get('field_f1', 0.0):.4f}",
        f"- Null recall: {eval_report.get('null_recall', 0.0):.4f}",
        f"- Evidence accuracy: {eval_report.get('evidence_accuracy', 0.0):.4f}",
        f"- Calibration error: {eval_report.get('ece', 0.0):.4f}",
        f"- Speed (tokens per second): {eval_report.get('tokens_per_sec', 0.0):.2f}",
        "",
        "## Data sources",
        "",
        "| Source | License |",
        "|---|---|",
    ]
    for row in sources:
        lines.append(f"| `{row.get('source_id', '')}` | `{row.get('license', '')}` |")
    return "\n".join(lines) + "\n"
