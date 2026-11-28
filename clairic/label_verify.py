"""Sample: Check invoice label against schema and source text and reject missing evidence or non-null evidence on null field."""
import jsonschema


def verify_label(source_text, schema, label):
    # Sample: Check Acme Limited against source Acme Ltd. Return ok=False with reason EVIDENCE_NOT_FOUND.
    reasons = []
    if not isinstance(label, dict) or not isinstance(label.get("fields"), dict):
        return {"ok": False, "reasons": ["SCHEMA_ERROR"], "bad_fields": []}

    fields = label["fields"]
    plain_values = {key: item.get("value") if isinstance(item, dict) else item for key, item in fields.items()}
    try:
        jsonschema.validate(instance=plain_values, schema=schema)
    except jsonschema.ValidationError:
        reasons.append("SCHEMA_ERROR")

    bad_fields = []
    for name, entry in fields.items():
        if not isinstance(entry, dict):
            reasons.append("SCHEMA_ERROR")
            bad_fields.append(name)
            continue
        value = entry.get("value")
        evidence = entry.get("evidence")
        if value is None:
            if evidence is not None:
                reasons.append("NULL_WITH_EVIDENCE")
                bad_fields.append(name)
            continue
        if not isinstance(evidence, str) or not evidence or evidence not in source_text:
            reasons.append("EVIDENCE_NOT_FOUND")
            bad_fields.append(name)

    total_fields = max(len(fields), 1)
    too_many_bad = len(bad_fields) / total_fields > 0.2
    ok = not reasons and not too_many_bad
    return {"ok": ok, "reasons": list(dict.fromkeys(reasons)), "bad_fields": bad_fields}
