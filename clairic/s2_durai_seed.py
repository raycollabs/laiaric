"""Sample: Generate and hash 300 text-only S2 evaluation pairs across 6 Durai and general domains."""
import hashlib
import json
from pathlib import Path

from clairic.durai_schemas import (
    DURAI_DOMAINS,
    app_spec_schema,
    failure_triage_schema,
    hillclimb_policy_candidate_schema,
)
from clairic.label_verify import verify_label
from clairic.scrub import scrub_pii


def _ev(source_text, substring):
    # Sample: Return dict {value: substring, evidence: substring} if present, else null pair.
    if substring is not None and str(substring) in source_text:
        return {"value": substring, "evidence": str(substring)}
    return {"value": None, "evidence": None}


def _app_spec_item(idx):
    # Sample: Create domain 1 Durai app prompt plus ontology/context/RL record and expected structured fields.
    profiles = ["trading-position", "transaction", "finance", "retail-order", "reservation"]
    strategies = ["SINGLE", "SUBAGENTS", "TEAM"]
    packs = ["durai-ontology/v4", "trading-reporting-v4", "retail-hold-v2", "ledger-core-v3", "session-ctx-v1"]
    app = f"app-{profiles[idx % 5]}-{idx:02d}"
    prof = profiles[idx % 5]
    strat = strategies[idx % 3]
    pack = packs[(idx // 2) % 5]
    include_pack = idx % 3 != 0
    include_strat = idx % 4 != 0
    include_risk = idx % 2 == 0
    include_pg = idx % 3 == 0
    pack_text = f"Pulled ontology pack {pack}." if include_pack else "Ontology pack unassigned."
    strat_text = f"RL route advisor selected {strat}." if include_strat else "RL advisor pending."
    risk_text = f"Primary risk: stale revision {idx + 1}." if include_risk else "No risk note stated."
    pg_text = "Database: PostgreSQL required." if include_pg else "Storage choice stays open."
    text = (
        f"User prompt: Create service {app} under profile {prof}. "
        f"{pack_text} {strat_text} {pg_text} {risk_text}"
    )
    fields = {
        "app_name": {"value": app, "evidence": app},
        "domain_profile": {"value": prof, "evidence": prof},
        "strategy": {"value": strat, "evidence": strat} if include_strat else {"value": None, "evidence": None},
        "ontology_pack_id": {"value": pack, "evidence": pack} if include_pack else {"value": None, "evidence": None},
        "requires_postgresql": {"value": True, "evidence": "PostgreSQL required"} if include_pg else {"value": None, "evidence": None},
        "primary_risk": {"value": f"stale revision {idx + 1}", "evidence": f"stale revision {idx + 1}"} if include_risk else {"value": None, "evidence": None},
    }
    return {"id": f"s2-d1-{idx:03d}", "domain": DURAI_DOMAINS[0], "text": text, "schema": app_spec_schema(), "gold": {"fields": fields}}


def _laya_three_item(idx):
    # Sample: Create domain 2 Durai prompt plus 3 options for Laya selection and gold candidate tuple fields.
    apps = ["book-close", "checkout-api", "ticket-hold", "pnl-report", "order-sync"]
    target = f"{apps[idx % 5]}-{idx:02d}"
    opt1 = f"SINGLE-{idx}"
    opt2 = f"SUBAGENTS-{idx}"
    opt3 = f"TEAM-{idx}"
    has_opt3 = idx % 2 == 0
    has_opt2 = idx % 4 != 0
    has_latency = idx % 3 == 0
    opt2_text = f"Option 2: {opt2} separates API and UI modules." if has_opt2 else "Option 2 omitted."
    opt3_text = f"Option 3: {opt3} runs lead, dev, and reviewer roles." if has_opt3 else "Option 3 not supplied."
    lat_note = f"Latency cap {150 + idx} ms." if has_latency else "Latency budget omitted."
    text = (
        f"User prompt: Build {target} with Durai context and RL history. "
        f"Option 1: {opt1} uses one module. "
        f"{opt2_text} "
        f"{opt3_text} {lat_note}"
    )
    schema = {
        "type": "object",
        "properties": {
            "target_app": {"type": ["string", "null"]},
            "candidate_1_tag": {"type": ["string", "null"]},
            "candidate_2_tag": {"type": ["string", "null"]},
            "candidate_3_tag": {"type": ["string", "null"]},
            "latency_cap": {"type": ["string", "null"]},
        },
        "required": ["target_app", "candidate_1_tag", "candidate_2_tag", "candidate_3_tag", "latency_cap"],
        "additionalProperties": False,
    }
    fields = {
        "target_app": {"value": target, "evidence": target},
        "candidate_1_tag": {"value": opt1, "evidence": opt1},
        "candidate_2_tag": {"value": opt2, "evidence": opt2} if has_opt2 else {"value": None, "evidence": None},
        "candidate_3_tag": {"value": opt3, "evidence": opt3} if has_opt3 else {"value": None, "evidence": None},
        "latency_cap": {"value": f"{150 + idx} ms", "evidence": f"{150 + idx} ms"} if has_latency else {"value": None, "evidence": None},
    }
    return {"id": f"s2-d2-{idx:03d}", "domain": DURAI_DOMAINS[1], "text": text, "schema": schema, "gold": {"fields": fields}}


def _sdk_bug_ticket_item(idx):
    # Sample: Create domain 3 SDK error telemetry log and structured bug ticket gold output.
    codes = ["SQLSTATE 23505", "HTTP 422", "SQLSTATE 22023", "TIMEOUT 504", "KEY_ERR"]
    modules = ["inventory.py", "booking_api.py", "session_worker.py", "payment_intents.py", "outbox.py"]
    sev_list = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    code = codes[idx % 5]
    mod = modules[(idx // 2) % 5]
    sev = sev_list[idx % 4]
    has_sev = idx % 3 != 0
    has_endpoint = idx % 2 == 0
    has_fp = idx % 3 != 0
    endpoint = f"/v1/items/{idx}"
    sev_text = f"Severity: {sev}." if has_sev else "Severity pending triage."
    ep_text = f"Endpoint {endpoint} failed." if has_endpoint else "Endpoint not logged."
    fp_text = f"Fingerprint fp-{idx:04d}." if has_fp else "Fingerprint pending."
    text = (
        f"SDK monitor alert #{idx}: {code} inside {mod}. "
        f"{sev_text} {ep_text} {fp_text}"
    )
    schema = {
        "type": "object",
        "properties": {
            "error_code": {"type": ["string", "null"]},
            "module_name": {"type": ["string", "null"]},
            "severity": {"type": ["string", "null"], "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", None]},
            "endpoint": {"type": ["string", "null"]},
            "fingerprint": {"type": ["string", "null"]},
        },
        "required": ["error_code", "module_name", "severity", "endpoint", "fingerprint"],
        "additionalProperties": False,
    }
    fields = {
        "error_code": {"value": code, "evidence": code},
        "module_name": {"value": mod, "evidence": mod},
        "severity": {"value": sev, "evidence": sev} if has_sev else {"value": None, "evidence": None},
        "endpoint": {"value": endpoint, "evidence": endpoint} if has_endpoint else {"value": None, "evidence": None},
        "fingerprint": {"value": f"fp-{idx:04d}", "evidence": f"fp-{idx:04d}"} if has_fp else {"value": None, "evidence": None},
    }
    return {"id": f"s2-d3-{idx:03d}", "domain": DURAI_DOMAINS[2], "text": text, "schema": schema, "gold": {"fields": fields}}


def _failure_triage_item(idx):
    # Sample: Create domain 4 build failure log and Durai failure_triage gold JSON with nulls.
    cases = [
        ("setup", "fixture", "FIXTURE_SEED", "STOP_FIXTURE", "CRITICAL"),
        ("test", "candidate", "CANDIDATE_ASSERTION", "RETRY_CANDIDATE", "HIGH"),
        ("compile", "candidate", "CANDIDATE_COMPILE", "RETRY_CANDIDATE", "MEDIUM"),
        ("evaluation", "evaluator", "EVALUATOR_START", "REPEAT_EVALUATION", "HIGH"),
        ("worker", "budget", "BUDGET_EXHAUSTED", "STOP_BUDGET", "LOW"),
    ]
    phase, origin, reason, choice, sev = cases[idx % 5]
    has_reason = idx % 4 != 0
    has_choice = idx % 2 == 0
    has_sev = idx % 2 == 1
    reason_text = f"Reason code {reason}." if has_reason else "Reason code pending."
    choice_text = f"Selected triage action {choice}." if has_choice else "Triage decision deferred."
    sev_text = f"Impact severity {sev}." if has_sev else "Impact rating skipped."
    text = (
        f"Run R-{idx:03d} report: failure in phase {phase} from origin {origin}. "
        f"{reason_text} {choice_text} {sev_text}"
    )
    fields = {
        "phase": {"value": phase, "evidence": phase},
        "origin": {"value": origin, "evidence": origin},
        "reasonCode": {"value": reason, "evidence": reason} if has_reason else {"value": None, "evidence": None},
        "choice": {"value": choice, "evidence": choice} if has_choice else {"value": None, "evidence": None},
        "severity": {"value": sev, "evidence": sev} if has_sev else {"value": None, "evidence": None},
    }
    return {"id": f"s2-d4-{idx:03d}", "domain": DURAI_DOMAINS[3], "text": text, "schema": failure_triage_schema(), "gold": {"fields": fields}}


def _hillclimb_item(idx):
    # Sample: Create domain 5 RL episode history and PROPOSED policy_candidate gold JSON.
    rules = ["candidate-retry", "stalled-retry", "loose-modules", "budget-low", "scope-guard"]
    rule = rules[idx % 5]
    passed = 12 + (idx % 7)
    failed = 1 + (idx % 4)
    has_rule = idx % 4 != 0
    has_change = idx % 2 == 0
    has_metric = idx % 3 == 0
    rule_text = f"Rule {rule} status PROPOSED." if has_rule else "Status PROPOSED with target rule unassigned."
    change = f"increase retry window by {idx % 3 + 1}"
    change_text = f"Proposal: {change}." if has_change else "Proposal text pending."
    metric_text = f"Target metric: pass_rate +{2 + (idx % 4)}pct." if has_metric else "Metric target unset."
    text = (
        f"Episode EP-{idx:03d} checked {passed} passed and {failed} failed checks. "
        f"{rule_text} {change_text} {metric_text} Human reviewer must approve."
    )
    fields = {
        "target_rule": {"value": rule, "evidence": rule} if has_rule else {"value": None, "evidence": None},
        "proposed_change": {"value": change, "evidence": change} if has_change else {"value": None, "evidence": None},
        "status": {"value": "PROPOSED", "evidence": "PROPOSED"},
        "expected_metric": {"value": f"pass_rate +{2 + (idx % 4)}pct", "evidence": f"pass_rate +{2 + (idx % 4)}pct"} if has_metric else {"value": None, "evidence": None},
        "requires_human_approval": {"value": True, "evidence": "Human reviewer must approve"},
    }
    return {"id": f"s2-d5-{idx:03d}", "domain": DURAI_DOMAINS[4], "text": text, "schema": hillclimb_policy_candidate_schema(), "gold": {"fields": fields}}


def _general_unseen_item(idx):
    # Sample: Create domain 6 unseen general invoice and shipment extraction pair with >=25% null fields.
    vendor = f"Northwind Supply {idx + 1}"
    amount = round(100.0 + idx * 12.5, 2)
    amount_str = f"{amount:.2f}"
    has_po = idx % 3 == 0
    has_notes = idx % 2 == 0
    po_val = f"PO-{9000 + idx}"
    po_text = f"Order {po_val}." if has_po else "No PO listed."
    notes_text = f"Note: Dock {idx % 5 + 1}." if has_notes else "No note."
    text = f"Receipt #{500 + idx} issued by {vendor} for {amount_str} USD. {po_text} {notes_text}"
    schema = {
        "type": "object",
        "properties": {
            "vendor": {"type": ["string", "null"]},
            "total": {"type": ["number", "null"]},
            "currency": {"type": ["string", "null"]},
            "po_number": {"type": ["string", "null"]},
            "dock_note": {"type": ["string", "null"]},
        },
        "required": ["vendor", "total", "currency", "po_number", "dock_note"],
        "additionalProperties": False,
    }
    fields = {
        "vendor": {"value": vendor, "evidence": vendor},
        "total": {"value": amount, "evidence": amount_str},
        "currency": {"value": "USD", "evidence": "USD"},
        "po_number": {"value": po_val, "evidence": po_val} if has_po else {"value": None, "evidence": None},
        "dock_note": {"value": f"Dock {idx % 5 + 1}", "evidence": f"Dock {idx % 5 + 1}"} if has_notes else {"value": None, "evidence": None},
    }
    return {"id": f"s2-d6-{idx:03d}", "domain": DURAI_DOMAINS[5], "text": text, "schema": schema, "gold": {"fields": fields}}


def build_s2_eval_dataset(per_domain=50):
    # Sample: Build 300 verified text-only S2 rows (50 per domain across 6 domains).
    builders = (
        _app_spec_item,
        _laya_three_item,
        _sdk_bug_ticket_item,
        _failure_triage_item,
        _hillclimb_item,
        _general_unseen_item,
    )
    rows = []
    for builder in builders:
        for idx in range(per_domain):
            item = builder(idx)
            item["text"] = scrub_pii(item["text"])
            check = verify_label(item["text"], item["schema"], item["gold"])
            if not check["ok"]:
                raise ValueError(f"INVALID_S2_SEED: {item['id']} -> {check}")
            rows.append(item)
    return rows


def write_frozen_s2_eval(output_dir, rows=None):
    # Sample: Write s2_eval.jsonl and SHA-256 manifest.json into output_dir.
    items = rows if rows is not None else build_s2_eval_dataset()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "s2_eval.jsonl"
    payload = "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in items) + "\n"
    jsonl_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest = {"count": len(items), "sha256": digest, "domains": list(DURAI_DOMAINS)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
