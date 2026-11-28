"""Sample: Wrap serve_local and laya_pipeline as MCP tools and publish an A2A agent card."""
import json

from clairic.laya_pipeline import generate_three_and_select
from clairic.serve_local import DEFAULT_LAYA_URL, DEFAULT_SERVER_URL, enrich_extraction, post_chat_json
from clairic.teacher_batch import build_local_teacher_request


def extract_tool(source_text, schema, server_url=DEFAULT_SERVER_URL, model="local", requester=post_chat_json):
    # Sample: Send source_text and schema to Clairic server and return enriched fields, spans, and scores.
    req = build_local_teacher_request(source_text, schema, model=model)
    req["logprobs"] = True
    req["top_logprobs"] = 5
    resp = requester(req, url=server_url)
    choice = resp["choices"][0]
    content = choice.get("message", {}).get("content", "")
    raw_payload = json.loads(content) if isinstance(content, str) and content.strip() else {}
    lp_items = (choice.get("logprobs") or {}).get("content") or []
    return enrich_extraction(source_text, schema, raw_payload, token_logprobs=lp_items)


def laya_three_candidates_tool(
    user_prompt,
    durai_context,
    schema,
    clairic_url=DEFAULT_SERVER_URL,
    laya_url=DEFAULT_LAYA_URL,
    clairic_requester=post_chat_json,
    laya_requester=post_chat_json,
):
    # Sample: Generate 3 Clairic JSON candidates for user_prompt and ask Laya to pick 1 winner.
    return generate_three_and_select(
        user_prompt=user_prompt,
        durai_context=durai_context,
        schema=schema,
        clairic_url=clairic_url,
        laya_url=laya_url,
        clairic_requester=clairic_requester,
        laya_requester=laya_requester,
    )


def a2a_agent_card(endpoint="http://127.0.0.1:8080"):
    # Sample: Return Apache-2.0 A2A agent card listing extract and laya_three_candidates skills.
    return {
        "name": "clairic-open",
        "license": "Apache-2.0",
        "endpoint": endpoint,
        "inputModes": ["text/plain"],
        "outputModes": ["application/json"],
        "skills": [
            {"id": "extract", "name": "Schema JSON Extraction", "description": "Extract JSON fields with exact evidence spans and calibrated confidence."},
            {"id": "laya_three_candidates", "name": "Three-Candidate Laya Flow", "description": "Produce 3 schema-valid JSON candidates for Laya selection."},
        ],
    }
