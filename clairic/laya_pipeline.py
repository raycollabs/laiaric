"""Sample: Ask Clairic for 3 structured JSON candidates and ask Laya to select 1 winner."""
import json

from clairic.serve_local import (
    DEFAULT_LAYA_URL,
    DEFAULT_SERVER_URL,
    enrich_extraction,
    post_chat_json,
    select_with_laya,
)
from clairic.teacher_batch import build_local_teacher_request

CANDIDATE_ANGLES = (
    "Candidate 1 rule: prefer minimal SINGLE module layout when evidence supports low complexity.",
    "Candidate 2 rule: prefer balanced SUBAGENTS split across API and UI when evidence shows distinct modules.",
    "Candidate 3 rule: prefer full TEAM roles with strict reviewer separation when risk or complexity appears.",
)


def generate_three_candidates(
    durai_context,
    schema,
    server_url=DEFAULT_SERVER_URL,
    model="local",
    requester=post_chat_json,
):
    # Sample: Send 3 constrained prompts to Clairic server and return 3 enriched structured candidates.
    candidates = []
    for angle in CANDIDATE_ANGLES:
        prompt_text = f"{durai_context}\n{angle}"
        req = build_local_teacher_request(prompt_text, schema, model=model)
        req["logprobs"] = True
        req["top_logprobs"] = 5
        resp = requester(req, url=server_url)
        choice = resp["choices"][0]
        content = choice.get("message", {}).get("content", "")
        raw_payload = json.loads(content) if isinstance(content, str) and content.strip() else {}
        lp_items = (choice.get("logprobs") or {}).get("content") or []
        candidates.append(enrich_extraction(durai_context, schema, raw_payload, token_logprobs=lp_items))
    return candidates


def generate_three_and_select(
    user_prompt,
    durai_context,
    schema,
    clairic_url=DEFAULT_SERVER_URL,
    laya_url=DEFAULT_LAYA_URL,
    clairic_requester=post_chat_json,
    laya_requester=post_chat_json,
):
    # Sample: Produce 3 Clairic candidates for user_prompt and invoke Laya selector for 1 winner.
    candidates = generate_three_candidates(durai_context, schema, server_url=clairic_url, requester=clairic_requester)
    selection = select_with_laya(
        user_prompt=user_prompt,
        durai_context=durai_context,
        candidates=[{"fields": c["fields"], "confidence": c["confidence"], "valid": c["valid"]} for c in candidates],
        laya_url=laya_url,
        requester=laya_requester,
    )
    return {
        "winner_index": selection["selected_index"],
        "winner": candidates[selection["selected_index"]],
        "laya_reason": selection["reason"],
        "candidates": candidates,
    }
