"""Sample: Locate unique evidence spans, compute logprob confidence and p_null, and invoke Laya over 3 JSON candidates."""
import json
import math
import urllib.request

try:
    import jsonschema
except ImportError:
    jsonschema = None


def _validate_schema(instance, schema):
    # Sample: Validate instance against schema using jsonschema if installed, or check type and required keys.
    if jsonschema is not None:
        jsonschema.validate(instance=instance, schema=schema)
        return True
    if not isinstance(instance, dict):
        raise ValueError("SCHEMA_TYPE_ERROR")
    for req in schema.get("required", []):
        if req not in instance:
            raise ValueError(f"SCHEMA_MISSING: {req}")
    props = schema.get("properties", {})
    for key, val in instance.items():
        if key not in props and schema.get("additionalProperties") is False:
            raise ValueError(f"SCHEMA_EXTRA: {key}")
    return True


DEFAULT_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_LAYA_URL = "http://127.0.0.1:8081/v1/chat/completions"


def find_unique_span(source_text, evidence):
    # Sample: Search Acme Ltd (2 matches -> None) and 1,250.00 USD (1 match -> [31, 43]).
    if not evidence or not isinstance(evidence, str):
        return None
    first = source_text.find(evidence)
    if first < 0:
        return None
    second = source_text.find(evidence, first + 1)
    if second >= 0:
        return None
    return [first, first + len(evidence)]


def confidence_from_logprobs(value_logprobs):
    # Sample: Average [-0.1, -0.3] to -0.2 and return exp(-0.2) near 0.8187.
    if not value_logprobs:
        return 0.0
    mean_lp = sum(float(x) for x in value_logprobs) / len(value_logprobs)
    return math.exp(mean_lp)


def p_null_from_top_logprobs(top_candidates):
    # Sample: Read token null logprob ln(0.25) from top candidates and return probability 0.25.
    total = 0.0
    for item in top_candidates or []:
        token = str(item.get("token", "")).strip().lower()
        if token == "null":
            total += math.exp(float(item["logprob"]))
    return min(max(total, 0.0), 1.0)


def enrich_extraction(source_text, schema, raw_payload, token_logprobs=None):
    # Sample: Attach spans, valid flag, complete flag, and overall logprob confidence to extracted fields.
    fields = raw_payload.get("fields", {}) if isinstance(raw_payload, dict) else {}
    plain = {name: (entry.get("value") if isinstance(entry, dict) else entry) for name, entry in fields.items()}
    valid = True
    try:
        _validate_schema(plain, schema)
    except Exception:
        valid = False

    spans = {}
    for name, entry in fields.items():
        if not isinstance(entry, dict) or entry.get("value") is None:
            spans[name] = None
        else:
            spans[name] = find_unique_span(source_text, entry.get("evidence"))

    all_lp = [float(item["logprob"]) for item in (token_logprobs or []) if "logprob" in item]
    overall_conf = confidence_from_logprobs(all_lp)
    complete = bool(fields) and all(isinstance(v, dict) and "value" in v for v in fields.values())
    return {
        "fields": fields,
        "spans": spans,
        "confidence": overall_conf,
        "valid": valid,
        "complete": complete,
    }


def post_chat_json(payload, url=DEFAULT_SERVER_URL, timeout=60):
    # Sample: Post JSON request to local llama-server endpoint and parse response dict.
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_laya_request(user_prompt, durai_context, candidates, model="laya"):
    # Sample: Send prompt, Durai context, and 3 JSON candidates to Laya selector schema.
    if len(candidates) != 3:
        raise ValueError(f"EXPECTED_THREE_CANDIDATES: got {len(candidates)}")
    select_schema = {
        "type": "object",
        "properties": {
            "selected_index": {"type": "integer", "enum": [0, 1, 2]},
            "reason": {"type": "string"},
        },
        "required": ["selected_index", "reason"],
        "additionalProperties": False,
    }
    prompt_body = json.dumps(
        {"user_prompt": user_prompt, "durai_context": durai_context, "candidates": candidates},
        ensure_ascii=False,
    )
    return {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Select one candidate index (0, 1, or 2) that best satisfies user_prompt and durai_context."},
            {"role": "user", "content": prompt_body},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "laya_selection", "strict": True, "schema": select_schema},
        },
    }


def select_with_laya(user_prompt, durai_context, candidates, laya_url=DEFAULT_LAYA_URL, requester=post_chat_json):
    # Sample: Query Laya over 3 structured candidates and return index 1 plus selected JSON candidate.
    payload = build_laya_request(user_prompt, durai_context, candidates)
    resp = requester(payload, url=laya_url)
    content = resp["choices"][0]["message"]["content"]
    decision = json.loads(content) if isinstance(content, str) else content
    idx = int(decision["selected_index"])
    return {"selected_index": idx, "reason": decision.get("reason", ""), "candidate": candidates[idx]}
