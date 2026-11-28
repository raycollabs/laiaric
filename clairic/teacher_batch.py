"""Sample: Build Anthropic or Option B local teacher requests and filter refusal or truncated replies."""
import hashlib
import json

SYSTEM_PROMPT = (
    "Copy values only from the text. Do not guess. "
    "Write null when the text does not state the value. "
    "Write evidence as an exact copy of the shortest text that proves the value. "
    "Follow the schema types."
)


def make_custom_id(source_text, schema):
    # Sample: Hash invoice text and schema JSON. Return 24-char deterministic id string.
    payload = json.dumps({"text": source_text, "schema": schema}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def envelope_schema(schema):
    # Sample: Wrap schema properties vendor and total into {fields: {name: {value, evidence}}}.
    props = schema.get("properties", {})
    wrapped_fields = {}
    for name, field_schema in props.items():
        wrapped_fields[name] = {
            "type": "object",
            "properties": {
                "value": field_schema,
                "evidence": {"type": ["string", "null"]},
            },
            "required": ["value", "evidence"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {
            "fields": {
                "type": "object",
                "properties": wrapped_fields,
                "required": list(wrapped_fields.keys()),
                "additionalProperties": False,
            }
        },
        "required": ["fields"],
        "additionalProperties": False,
    }


def build_anthropic_batch_request(source_text, schema, model="claude-opus-5-5"):
    # Sample: Build 1 Anthropic batch item with effort medium and without temperature keys.
    cid = make_custom_id(source_text, schema)
    env = envelope_schema(schema)
    return {
        "custom_id": cid,
        "params": {
            "model": model,
            "max_tokens": 8000,
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "output_config": {
                "effort": "medium",
                "format": {"type": "json_schema", "schema": env},
            },
            "messages": [
                {
                    "role": "user",
                    "content": json.dumps({"schema": schema, "text": source_text}, ensure_ascii=False),
                }
            ],
        },
    }


def build_local_teacher_request(source_text, schema, model="local"):
    # Sample: Build 1 Option B OpenAI-compatible local teacher request with temperature 0.
    env = envelope_schema(schema)
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"schema": schema, "text": source_text}, ensure_ascii=False)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "clairic_envelope", "strict": True, "schema": env},
        },
    }


def filter_teacher_results(results):
    # Sample: Keep end_turn JSON rows and write refusal or max_tokens rows to rejected list.
    kept = []
    rejected = []
    for row in results:
        cid = row.get("custom_id", "unknown")
        res = row.get("result", {})
        rtype = res.get("type", "lost")
        if rtype != "succeeded":
            rejected.append({"custom_id": cid, "reason": rtype.upper()})
            continue
        msg = res.get("message", {})
        stop_reason = msg.get("stop_reason")
        if stop_reason == "refusal":
            rejected.append({"custom_id": cid, "reason": "REFUSAL"})
            continue
        if stop_reason == "max_tokens":
            rejected.append({"custom_id": cid, "reason": "MAX_TOKENS"})
            continue
        blocks = msg.get("content", [])
        raw_text = "".join(item.get("text", "") for item in blocks if isinstance(item, dict))
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            rejected.append({"custom_id": cid, "reason": "PARSE_ERROR"})
            continue
        kept.append({"custom_id": cid, "label": parsed})
    return kept, rejected
