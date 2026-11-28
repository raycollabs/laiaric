"""Sample: Evaluate any OpenAI-compatible server against S2 JSONL rows and compute release gate metrics."""
import json
from pathlib import Path

from clairic.eval_harness import _norm, expected_calibration_error, field_exact_f1, null_precision_recall
from clairic.serve_local import DEFAULT_SERVER_URL, enrich_extraction, post_chat_json
from clairic.teacher_batch import build_local_teacher_request


def evaluate_dataset(rows, server_url=DEFAULT_SERVER_URL, model="local", requester=post_chat_json, limit=None):
    # Sample: Send S2 rows to local server, compute F1, null recall, evidence accuracy, ECE, and tok/s.
    subset = rows[:limit] if limit is not None else rows
    valid_count = 0
    f1_sum = 0.0
    ev_total = 0
    ev_correct = 0
    gold_nulls = []
    pred_nulls = []
    confidences = []
    correctness = []
    tps_values = []
    domain_scores = {}

    for row in subset:
        req = build_local_teacher_request(row["text"], row["schema"], model=model)
        req["logprobs"] = True
        req["top_logprobs"] = 5
        resp = requester(req, url=server_url)
        choice = resp["choices"][0]
        content = choice.get("message", {}).get("content", "")
        try:
            raw_payload = json.loads(content) if isinstance(content, str) and content.strip() else {}
        except json.JSONDecodeError:
            raw_payload = {}

        lp_items = (choice.get("logprobs") or {}).get("content") or []
        enriched = enrich_extraction(row["text"], row["schema"], raw_payload, token_logprobs=lp_items)
        if enriched["valid"]:
            valid_count += 1

        gold_fields = row["gold"]["fields"]
        pred_fields = enriched["fields"] if isinstance(enriched["fields"], dict) else {}
        gold_vals = {k: v.get("value") for k, v in gold_fields.items()}
        pred_vals = {k: (pred_fields[k].get("value") if isinstance(pred_fields.get(k), dict) else None) for k in gold_fields}
        row_f1 = field_exact_f1(gold_vals, pred_vals)["f1"]
        f1_sum += row_f1
        dom = row.get("domain", "unknown")
        bucket = domain_scores.setdefault(dom, {"count": 0, "valid": 0, "f1_sum": 0.0})
        bucket["count"] += 1
        bucket["valid"] += 1 if enriched["valid"] else 0
        bucket["f1_sum"] += row_f1

        for key, g_entry in gold_fields.items():
            g_val = g_entry.get("value")
            p_entry = pred_fields.get(key) if isinstance(pred_fields.get(key), dict) else {}
            p_val = p_entry.get("value")
            p_ev = p_entry.get("evidence")
            gold_nulls.append(g_val is None)
            pred_nulls.append(p_val is None)
            if p_val is not None:
                ev_total += 1
                if isinstance(p_ev, str) and p_ev and p_ev in row["text"]:
                    ev_correct += 1
            confidences.append(enriched.get("field_confidences", {}).get(key, enriched["confidence"]))
            correctness.append(_norm(p_val) == _norm(g_val))

        tps = (resp.get("timings") or {}).get("predicted_per_second")
        if isinstance(tps, (int, float)):
            tps_values.append(float(tps))

    n = max(len(subset), 1)
    null_metrics = null_precision_recall(gold_nulls, pred_nulls)
    per_domain = {
        dom: {
            "count": info["count"],
            "schema_valid_rate": info["valid"] / max(info["count"], 1),
            "field_f1": info["f1_sum"] / max(info["count"], 1),
        }
        for dom, info in sorted(domain_scores.items())
    }
    return {
        "count": len(subset),
        "schema_valid_rate": valid_count / n,
        "field_f1": f1_sum / n,
        "null_precision": null_metrics["precision"],
        "null_recall": null_metrics["recall"],
        "null_f1": null_metrics["f1"],
        "evidence_accuracy": (ev_correct / ev_total) if ev_total else 1.0,
        "ece": expected_calibration_error(confidences, correctness),
        "tokens_per_sec": (sum(tps_values) / len(tps_values)) if tps_values else 0.0,
        "per_domain": per_domain,
    }


def select_balanced_rows(rows, per_domain):
    # Sample: Pick up to per_domain rows from each domain in order so quick evals cover all 6 Durai domains.
    buckets = {}
    selected = []
    for row in rows:
        dom = row.get("domain", "unknown")
        count = buckets.get(dom, 0)
        if count < per_domain:
            buckets[dom] = count + 1
            selected.append(row)
    return selected


def load_s2_jsonl(path):
    # Sample: Load frozen S2 JSON lines from data/s2_eval/s2_eval.jsonl.
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows
