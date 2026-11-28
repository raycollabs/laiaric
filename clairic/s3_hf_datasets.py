"""Sample: Load open Apache-2.0 Hugging Face extraction datasets into D:/hf-cache and merge into S3."""
import json
import os
import re

os.environ.setdefault("HF_HOME", "/mnt/d/hf-cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/d/hf-cache/datasets")

from clairic.data_fetch import require_license
from clairic.decontam import remove_eval_overlaps
from clairic.label_verify import verify_label
from clairic.s3_durai_corpus import assert_trainable_hf_dataset
from clairic.scrub import scrub_pii

OPEN_TRAIN_SOURCES = (
    {"source_id": "suneeldk/text-json", "repo_id": "suneeldk/text-json", "license": "Apache-2.0"},
    {"source_id": "epfl-dlab/JSONSchemaBench", "repo_id": "epfl-dlab/JSONSchemaBench", "license": "MIT"},
    {"source_id": "abr-6024/schema-json-extractor-synthetic", "repo_id": "abr-6024/schema-json-extractor-synthetic", "license": "Apache-2.0"},
)


def validate_train_source_list(sources):
    # Sample: Verify every open training source has a license line and is not in TEST_ONLY_DATASETS.
    checked = []
    for item in sources:
        repo = assert_trainable_hf_dataset(item["repo_id"])
        checked.append(require_license({"source_id": item.get("source_id", repo), "license": item.get("license", "")}))
    return checked


def normalize_hf_text_json_row(row, idx, source_id="suneeldk/text-json", license_name="Apache-2.0"):
    # Sample: Convert HF text-json row {input, output} into scrubbed Clairic S3 record.
    raw_text = str(row.get("input") or row.get("text") or row.get("prompt") or "")
    raw_out = row.get("output") or row.get("json") or row.get("completion") or "{}"
    if isinstance(raw_out, str):
        try:
            parsed_out = json.loads(raw_out)
        except json.JSONDecodeError:
            parsed_out = None
    else:
        parsed_out = raw_out
    return {
        "id": f"hf-tj-{idx:05d}",
        "source_id": source_id,
        "license": license_name,
        "text": scrub_pii(raw_text),
        "raw_output": parsed_out,
    }


def _find_evidence_for_scalar(source_text, scalar_val):
    # Sample: Find exact case-preserving substring inside source_text for scalar_val or return None.
    if scalar_val is None or isinstance(scalar_val, list) or isinstance(scalar_val, dict):
        return None
    text_s = str(scalar_val).strip()
    if not text_s:
        return None
    if text_s in source_text:
        return text_s
    match = re.search(re.escape(text_s), source_text, re.IGNORECASE)
    if match:
        return match.group(0)
    words = [w for w in re.findall(r"[A-Za-z0-9_'-]{4,}", text_s) if w.lower() in source_text.lower()]
    if words:
        m2 = re.search(re.escape(words[0]), source_text, re.IGNORECASE)
        if m2:
            return m2.group(0)
    return None


def build_grounded_example_from_text_json(row, idx):
    # Sample: Split Input/Schema/Output prompt string, ground scalars with exact substrings, and drop missing hallucinations.
    raw = str(row.get("text", ""))
    m = re.search(r"### Input:\s*(.*?)\s*### Schema:\s*(\{.*?\})\s*### Output:\s*(\{.*\})", raw, re.DOTALL)
    if not m:
        return None
    source_text = scrub_pii(m.group(1).strip())
    try:
        raw_out = json.loads(m.group(3).strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(raw_out, dict):
        return None

    props = {}
    fields = {}
    for key, val in raw_out.items():
        if isinstance(val, (list, dict)):
            continue
        props[key] = {"type": ["string", "null"] if not isinstance(val, (int, float)) else ["number", "string", "null"]}
        ev = _find_evidence_for_scalar(source_text, val)
        if ev is None:
            fields[key] = {"value": None, "evidence": None}
        else:
            ground_val = ev if isinstance(val, str) and ev != val else val
            fields[key] = {"value": ground_val, "evidence": ev}
    if not fields:
        return None
    schema = {"type": "object", "properties": props, "required": list(props.keys()), "additionalProperties": False}
    gold = {"fields": fields}
    if not verify_label(source_text, schema, gold)["ok"]:
        return None
    return {"id": f"hf-tj-verified-{idx:05d}", "source_id": "suneeldk/text-json", "license": "Apache-2.0", "text": source_text, "schema": schema, "gold": gold}


def _safe_arrow_rows(ds):
    # Sample: Decode Hugging Face Arrow table columns with UTF-8 replace so Latin-1 bytes do not fail.
    import pyarrow as pa
    import pyarrow.compute as pc

    table = ds.data.table if hasattr(ds.data, "table") else ds.data
    cols = {}
    for name in table.column_names:
        col = table[name].combine_chunks()
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            col = pc.cast(col, pa.large_binary())
            cols[name] = [b.decode("utf-8", errors="replace") if b is not None else None for b in col.to_pylist()]
        else:
            cols[name] = col.to_pylist()
    length = len(next(iter(cols.values()), []))
    return [{name: cols[name][i] for name in cols} for i in range(length)]


def fetch_suneeldk_text_json(eval_texts=(), limit=2000):
    # Sample: Download suneeldk/text-json into /mnt/d/hf-cache/datasets and remove 13-gram eval overlaps.
    from datasets import load_dataset

    assert_trainable_hf_dataset("suneeldk/text-json")
    ds = load_dataset("suneeldk/text-json", split="train", cache_dir=os.environ["HF_DATASETS_CACHE"])
    rows = []
    for idx, row in enumerate(_safe_arrow_rows(ds)):
        if limit is not None and idx >= limit:
            break
        item = build_grounded_example_from_text_json(row, idx)
        if item is not None:
            rows.append(item)
    clean, removed = remove_eval_overlaps(rows, eval_texts, text_key="text", ngram=13)
    return {"rows": clean, "removed_overlap": removed}


def fetch_jsonschemabench(config="Glaiveai2K", limit=500):
    # Sample: Download epfl-dlab/JSONSchemaBench schemas into D:/hf-cache/datasets and keep valid dict schemas.
    from datasets import load_dataset

    assert_trainable_hf_dataset("epfl-dlab/JSONSchemaBench")
    ds = load_dataset("epfl-dlab/JSONSchemaBench", config, split="train", cache_dir=os.environ["HF_DATASETS_CACHE"])
    rows = []
    for idx, row in enumerate(_safe_arrow_rows(ds)):
        if limit is not None and idx >= limit:
            break
        raw_schema = row.get("json_schema") or row.get("schema")
        if isinstance(raw_schema, str):
            try:
                parsed = json.loads(raw_schema)
            except json.JSONDecodeError:
                continue
        elif isinstance(raw_schema, dict):
            parsed = raw_schema
        else:
            continue
        if isinstance(parsed, dict) and parsed.get("type") == "object":
            rows.append({"id": f"jsb-{config.lower()}-{idx:05d}", "source_id": "epfl-dlab/JSONSchemaBench", "license": "MIT", "schema": parsed})
    return rows


def build_grounded_example_from_abr_row(row, idx):
    # Sample: Convert abr-6024 row into Clairic envelope keeping exact-substring evidence and null fields.
    source_text = scrub_pii(str(row.get("text", "")).strip())
    raw_schema = row.get("schema")
    expected = row.get("expected")
    if not source_text or not isinstance(raw_schema, dict) or not isinstance(expected, dict):
        return None
    props_in = raw_schema.get("properties", {})
    if not isinstance(props_in, dict) or not props_in:
        return None

    props = {}
    fields = {}
    for key, val in expected.items():
        if key not in props_in or isinstance(val, (list, dict)):
            continue
        f_schema = dict(props_in[key]) if isinstance(props_in[key], dict) else {"type": ["string", "null"]}
        ftype = f_schema.get("type")
        if isinstance(ftype, str) and ftype != "null":
            f_schema["type"] = [ftype, "null"]
        elif isinstance(ftype, list) and "null" not in ftype:
            f_schema["type"] = list(ftype) + ["null"]
        props[key] = f_schema

        if val is None:
            fields[key] = {"value": None, "evidence": None}
            continue
        ev = _find_evidence_for_scalar(source_text, val)
        if ev is not None and not isinstance(val, bool):
            fields[key] = {"value": val if not isinstance(val, str) or ev == val else ev, "evidence": ev}
        else:
            fields[key] = {"value": None, "evidence": None}

    if not fields:
        return None
    schema = {"type": "object", "properties": props, "required": list(props.keys()), "additionalProperties": False}
    gold = {"fields": fields}
    if not verify_label(source_text, schema, gold)["ok"]:
        return None
    return {
        "id": f"hf-abr-{idx:05d}",
        "source_id": "abr-6024/schema-json-extractor-synthetic",
        "license": "Apache-2.0",
        "text": source_text,
        "schema": schema,
        "gold": gold,
    }


def fetch_abr_synthetic(eval_texts=(), limit=4000):
    # Sample: Load abr-6024/schema-json-extractor-synthetic train.jsonl from D:/hf-cache/datasets and ground rows.
    from datasets import load_dataset

    assert_trainable_hf_dataset("abr-6024/schema-json-extractor-synthetic")
    ds = load_dataset(
        "abr-6024/schema-json-extractor-synthetic",
        data_files={"train": "train.jsonl"},
        split="train",
        cache_dir=os.environ["HF_DATASETS_CACHE"],
    )
    rows = []
    for idx, row in enumerate(ds):
        if limit is not None and idx >= limit:
            break
        item = build_grounded_example_from_abr_row(row, idx)
        if item is not None:
            rows.append(item)
    clean, removed = remove_eval_overlaps(rows, eval_texts, text_key="text", ngram=13)
    return {"rows": clean, "removed_overlap": removed}
