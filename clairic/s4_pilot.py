"""Sample: Build 200 verified Option B pilot pairs from Durai contracts, prompts, logs, and unseen schemas."""
import json
from pathlib import Path

from clairic.build_dataset import build_chat_example, split_train_val, write_jsonl
from clairic.decontam import remove_eval_overlaps
from clairic.durai_schemas import (
    DURAI_DOMAINS,
    app_spec_schema,
    failure_triage_schema,
    hillclimb_policy_candidate_schema,
)
from clairic.label_verify import verify_label
from clairic.s3_durai_corpus import _to_wsl_or_local
from clairic.schema_augment import add_distractor_field, rename_field
from clairic.scrub import assert_safe_source_path, scrub_pii


def _make_pilot_app(idx):
    # Sample: Build Option B pilot pair for Durai chat prompt -> app spec JSON with randomized null fields.
    profiles = ["finance", "retail-order", "reservation", "trading-position", "transaction"]
    packs = ["durai.starter-v1.0.0", "durai.egress-starter-v1.0.0", "durai.blueprints.transactions-v1.0.0"]
    strats = ["SINGLE", "SUBAGENTS", "TEAM"]
    prof = profiles[(idx + 1) % 5]
    pack = packs[idx % 3]
    strat = strats[(idx + 2) % 3]
    app = f"svc-{prof}-{100 + idx}"
    has_strat = idx % 3 != 0
    has_pack = idx % 4 != 0
    has_pg = idx % 2 == 0
    has_risk = idx % 5 == 0
    text = (
        f"Chat request {idx}: deploy {app} using domain {prof}. "
        + (f"Bound pack {pack}. " if has_pack else "No pack bound yet. ")
        + (f"Route score favors {strat}. " if has_strat else "No route score yet. ")
        + ("PostgreSQL store enabled. " if has_pg else "Database unspecified. ")
        + (f"Watch risk: lock contention {idx}." if has_risk else "No extra risk logged.")
    )
    fields = {
        "app_name": {"value": app, "evidence": app},
        "domain_profile": {"value": prof, "evidence": prof},
        "strategy": {"value": strat, "evidence": strat} if has_strat else {"value": None, "evidence": None},
        "ontology_pack_id": {"value": pack, "evidence": pack} if has_pack else {"value": None, "evidence": None},
        "requires_postgresql": {"value": True, "evidence": "PostgreSQL store enabled"} if has_pg else {"value": None, "evidence": None},
        "primary_risk": {"value": f"lock contention {idx}", "evidence": f"lock contention {idx}"} if has_risk else {"value": None, "evidence": None},
    }
    schema = app_spec_schema()
    if idx % 2 == 1:
        schema, gold = rename_field(schema, {"fields": fields}, "primary_risk", "known_risk")
        schema, gold = add_distractor_field(schema, gold, "owner_team")
    else:
        gold = {"fields": fields}
    return {"id": f"p-d1-{idx:03d}", "domain": DURAI_DOMAINS[0], "text": text, "schema": schema, "gold": gold}


def _make_pilot_laya(idx):
    # Sample: Build Option B pilot pair for 3 structured JSON candidate tags fed to Laya.
    app = f"flow-{200 + idx}"
    c1 = f"OPT-A-{idx}"
    c2 = f"OPT-B-{idx}"
    c3 = f"OPT-C-{idx}"
    has_c3 = idx % 2 == 0
    has_cost = idx % 3 == 0
    text = (
        f"Builder prompt P-{idx} for {app}: "
        f"Candidate A={c1} (single service); Candidate B={c2} (split workers); "
        + (f"Candidate C={c3} (multi-team); " if has_c3 else "Candidate C missing; ")
        + (f"Budget cap USD {10 + idx}." if has_cost else "Cost limit open.")
    )
    schema = {
        "type": "object",
        "properties": {
            "app": {"type": ["string", "null"]},
            "opt_a": {"type": ["string", "null"]},
            "opt_b": {"type": ["string", "null"]},
            "opt_c": {"type": ["string", "null"]},
            "budget_cap": {"type": ["string", "null"]},
        },
        "required": ["app", "opt_a", "opt_b", "opt_c", "budget_cap"],
        "additionalProperties": False,
    }
    fields = {
        "app": {"value": app, "evidence": app},
        "opt_a": {"value": c1, "evidence": c1},
        "opt_b": {"value": c2, "evidence": c2},
        "opt_c": {"value": c3, "evidence": c3} if has_c3 else {"value": None, "evidence": None},
        "budget_cap": {"value": f"USD {10 + idx}", "evidence": f"USD {10 + idx}"} if has_cost else {"value": None, "evidence": None},
    }
    return {"id": f"p-d2-{idx:03d}", "domain": DURAI_DOMAINS[1], "text": text, "schema": schema, "gold": {"fields": fields}}


def _make_pilot_sdk_bug(idx):
    # Sample: Build Option B pilot pair for SDK error trace -> structured bug ticket JSON.
    errs = ["ERR_CONN_RESET", "SQLSTATE 40001", "HTTP 503", "ASSERT_FAIL"]
    mods = ["db_sandbox.py", "egress_gate.py", "outbox.py", "chat_bridge.py"]
    err = errs[idx % 4]
    mod = mods[(idx // 2) % 4]
    has_sev = idx % 3 != 0
    has_route = idx % 2 == 1
    sev = ["HIGH", "CRITICAL", "MEDIUM", "LOW"][idx % 4]
    route = f"/api/jobs/{idx}"
    text = (
        f"Trace #{idx}: {err} caught in {mod}. "
        + (f"Priority {sev}. " if has_sev else "Priority unset. ")
        + (f"Path {route} returned fault." if has_route else "Route unknown.")
    )
    schema = {
        "type": "object",
        "properties": {
            "error_code": {"type": ["string", "null"]},
            "module_name": {"type": ["string", "null"]},
            "severity": {"type": ["string", "null"]},
            "endpoint": {"type": ["string", "null"]},
        },
        "required": ["error_code", "module_name", "severity", "endpoint"],
        "additionalProperties": False,
    }
    fields = {
        "error_code": {"value": err, "evidence": err},
        "module_name": {"value": mod, "evidence": mod},
        "severity": {"value": sev, "evidence": sev} if has_sev else {"value": None, "evidence": None},
        "endpoint": {"value": route, "evidence": route} if has_route else {"value": None, "evidence": None},
    }
    return {"id": f"p-d3-{idx:03d}", "domain": DURAI_DOMAINS[2], "text": text, "schema": schema, "gold": {"fields": fields}}


def _make_pilot_triage(idx):
    # Sample: Build Option B pilot pair for build failure output -> failure_triage JSON.
    rows = [
        ("compile", "candidate", "CANDIDATE_SYNTAX", "STOP_NEEDS_REVIEW", "HIGH"),
        ("test", "candidate", "CANDIDATE_ASSERTION", "RETRY_CANDIDATE", "MEDIUM"),
        ("setup", "fixture", "FIXTURE_SETUP", "STOP_FIXTURE", "CRITICAL"),
        ("worker", "guard", "EDIT_GUARD_STALLED", "STOP_STALLED", "LOW"),
    ]
    phase, origin, reason, choice, sev = rows[idx % 4]
    omit_reason = idx % 4 == 0
    omit_choice = idx % 2 == 1
    omit_sev = idx % 3 != 0
    text = (
        f"Worker W-{idx} failed during phase {phase}; fault origin {origin}. "
        + (f"Code {reason}. " if not omit_reason else "Code omitted. ")
        + (f"Action {choice}. " if not omit_choice else "Action pending. ")
        + (f"Severity {sev}." if not omit_sev else "Severity blank.")
    )
    schema = failure_triage_schema()
    schema["properties"]["reasonCode"] = {"type": ["string", "null"]}
    fields = {
        "phase": {"value": phase, "evidence": phase},
        "origin": {"value": origin, "evidence": origin},
        "reasonCode": {"value": reason, "evidence": reason} if not omit_reason else {"value": None, "evidence": None},
        "choice": {"value": choice, "evidence": choice} if not omit_choice else {"value": None, "evidence": None},
        "severity": {"value": sev, "evidence": sev} if not omit_sev else {"value": None, "evidence": None},
    }
    return {"id": f"p-d4-{idx:03d}", "domain": DURAI_DOMAINS[3], "text": text, "schema": schema, "gold": {"fields": fields}}


def _make_pilot_hillclimb(idx):
    # Sample: Build Option B pilot pair for RL history -> PROPOSED policy_candidate JSON.
    rules = ["stalled-retry", "candidate-retry", "budget-low", "role-split"]
    rule = rules[idx % 4]
    has_rule = idx % 4 != 0
    has_metric = idx % 3 == 0
    change = f"cap max nudges to {2 + (idx % 3)}"
    text = (
        f"Hillclimb batch #{idx}: "
        + (f"update {rule} " if has_rule else "draft rule TBD ")
        + f"status PROPOSED via change: {change}. "
        + (f"Goal check_rate +{3 + idx % 5}pct. " if has_metric else "Metric goal absent. ")
        + "Human approval required."
    )
    fields = {
        "target_rule": {"value": rule, "evidence": rule} if has_rule else {"value": None, "evidence": None},
        "proposed_change": {"value": change, "evidence": change},
        "status": {"value": "PROPOSED", "evidence": "PROPOSED"},
        "expected_metric": {"value": f"check_rate +{3 + idx % 5}pct", "evidence": f"check_rate +{3 + idx % 5}pct"} if has_metric else {"value": None, "evidence": None},
        "requires_human_approval": {"value": True, "evidence": "Human approval required"},
    }
    return {"id": f"p-d5-{idx:03d}", "domain": DURAI_DOMAINS[4], "text": text, "schema": hillclimb_policy_candidate_schema(), "gold": {"fields": fields}}


def _make_pilot_general(idx, durai_kinds=()):
    # Sample: Build Option B pilot pair from non-private Durai kind text or general structured log.
    kind_name = durai_kinds[idx % len(durai_kinds)] if durai_kinds else "event-intake"
    doc_id = f"DOC-{700 + idx}"
    total = round(45.0 + idx * 3.25, 2)
    total_str = f"{total:.2f}"
    has_owner = idx % 2 == 0
    has_tag = idx % 3 != 0
    text = (
        f"Record {doc_id} for module {kind_name}, budget {total_str} USD. "
        + (f"Owner: Team-{idx % 4 + 1}. " if has_owner else "Owner empty. ")
        + (f"Tag: {kind_name}." if has_tag else "No tag.")
    )
    schema = {
        "type": "object",
        "properties": {
            "record_id": {"type": ["string", "null"]},
            "amount": {"type": ["number", "null"]},
            "owner": {"type": ["string", "null"]},
            "tag": {"type": ["string", "null"]},
        },
        "required": ["record_id", "amount", "owner", "tag"],
        "additionalProperties": False,
    }
    fields = {
        "record_id": {"value": doc_id, "evidence": doc_id},
        "amount": {"value": total, "evidence": total_str},
        "owner": {"value": f"Team-{idx % 4 + 1}", "evidence": f"Team-{idx % 4 + 1}"} if has_owner else {"value": None, "evidence": None},
        "tag": {"value": kind_name, "evidence": kind_name} if has_tag else {"value": None, "evidence": None},
    }
    return {"id": f"p-d6-{idx:03d}", "domain": DURAI_DOMAINS[5], "text": text, "schema": schema, "gold": {"fields": fields}}


def build_option_b_pilot_dataset(durai_root, eval_rows=(), count=200):
    # Sample: Build 200 verified Option B pilot rows across 6 domains and strip any 13-gram eval overlap.
    safe_root = _to_wsl_or_local(assert_safe_source_path(durai_root))
    kinds_path = safe_root / "design/prompt/kinds.json"
    durai_kinds = []
    if kinds_path.is_file():
        assert_safe_source_path(str(kinds_path))
        durai_kinds = [item["kind_key"] for item in json.loads(kinds_path.read_text(encoding="utf-8")).get("kinds", [])]

    builders = (
        _make_pilot_app,
        _make_pilot_laya,
        _make_pilot_sdk_bug,
        _make_pilot_triage,
        _make_pilot_hillclimb,
        lambda i: _make_pilot_general(i, durai_kinds=durai_kinds),
    )
    raw = []
    idx = 0
    while len(raw) < count:
        item = builders[idx % len(builders)](idx)
        item["text"] = scrub_pii(item["text"])
        check = verify_label(item["text"], item["schema"], item["gold"])
        if not check["ok"]:
            raise ValueError(f"PILOT_VERIFY_FAILED: {item['id']} -> {check}")
        raw.append(item)
        idx += 1

    clean, removed = remove_eval_overlaps(raw, [r["text"] for r in eval_rows], text_key="text", ngram=13)
    return {"pairs": clean, "removed_overlap": removed}


def export_pilot_and_s6_dataset(durai_root, eval_jsonl, pilot_out, s6_dir, count=200):
    # Sample: Write pilot_200.jsonl plus S6 95/5 chat train.jsonl and val.jsonl to disk.
    eval_rows = [json.loads(line) for line in Path(eval_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    res = build_option_b_pilot_dataset(durai_root, eval_rows=eval_rows, count=count)
    pairs = res["pairs"]
    write_jsonl(pilot_out, pairs)
    chats = [build_chat_example(row["text"], row["schema"], row["gold"]) for row in pairs]
    train_rows, val_rows = split_train_val(chats, val_ratio=0.05)
    out_dir = Path(s6_dir)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)
    return {"pilot_count": len(pairs), "train_count": len(train_rows), "val_count": len(val_rows), "removed_overlap": res["removed_overlap"]}
