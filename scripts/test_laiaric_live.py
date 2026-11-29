"""Sample: Live test of laiaric-open-Q8_0 on Durai structured extraction."""
import json
import urllib.request
from clairic.serve_local import enrich_extraction, post_chat_json
from clairic.teacher_batch import build_local_teacher_request

def test_durai_sample():
    # Sample: Send a representative Durai app spec prompt to running laiaric-open server.
    text = (
        "Project: Durai CRM Gateway\n"
        "Target Version: v2.4.1\n"
        "Maintainer: engineering@durai.internal\n"
        "Deployment Region: us-east-2\n"
        "Max Concurrency: 128\n"
        "Error Budget: 99.95%\n"
    )
    schema = {
        "type": "object",
        "properties": {
            "project_name": {"type": "string"},
            "version": {"type": "string"},
            "maintainer_email": {"type": "string"},
            "region": {"type": "string"},
            "concurrency_limit": {"type": "integer"},
            "unmentioned_field": {"type": ["string", "null"]}
        },
        "required": ["project_name", "version", "maintainer_email", "region", "concurrency_limit", "unmentioned_field"]
    }
    req = build_local_teacher_request(text, schema)
    req["logprobs"] = True
    req["top_logprobs"] = 5
    resp = post_chat_json(req, url="http://127.0.0.1:18090/v1/chat/completions")
    choice = resp["choices"][0]
    content = choice.get("message", {}).get("content", "")
    lp_items = (choice.get("logprobs") or {}).get("content") or []
    raw = json.loads(content)
    enriched = enrich_extraction(text, schema, raw, token_logprobs=lp_items)
    timings = resp.get("timings", {})
    output = {
        "raw": raw,
        "valid": enriched["valid"],
        "confidence": enriched["confidence"],
        "field_confidences": enriched["field_confidences"],
        "spans": enriched["spans"],
        "tokens_per_sec": timings.get("predicted_per_second")
    }
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    test_durai_sample()
