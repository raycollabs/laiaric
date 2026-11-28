"""Sample: Rename due_date to payment_deadline in schema and gold fields while value stays 2026-12-15."""
from copy import deepcopy


def rename_field(schema, gold, old_name, new_name):
    # Sample: Pass schema and gold with due_date=2026-12-15. Rename to payment_deadline and return updated copies.
    updated_schema = deepcopy(schema)
    props = updated_schema.get("properties", {})
    if old_name in props:
        new_props = {}
        for key, value in props.items():
            new_props[new_name if key == old_name else key] = value
        updated_schema["properties"] = new_props
    if "required" in updated_schema:
        updated_schema["required"] = [new_name if item == old_name else item for item in updated_schema["required"]]

    updated_gold = deepcopy(gold)
    fields = updated_gold.get("fields", {})
    if old_name in fields:
        new_fields = {}
        for key, value in fields.items():
            new_fields[new_name if key == old_name else key] = value
        updated_gold["fields"] = new_fields
    return updated_schema, updated_gold


def add_distractor_field(schema, gold, field_name, field_type="string"):
    # Sample: Add nullable field notes_ref to schema and null gold entry. Return updated schema and gold.
    updated_schema = deepcopy(schema)
    props = updated_schema.setdefault("properties", {})
    if field_name not in props:
        props[field_name] = {"type": [field_type, "null"]}
    updated_gold = deepcopy(gold)
    fields = updated_gold.setdefault("fields", {})
    fields.setdefault(field_name, {"value": None, "evidence": None})
    return updated_schema, updated_gold
