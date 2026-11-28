"""Sample: Load open Apache-2.0 Hugging Face extraction datasets into D:/hf-cache and merge into S3."""
import json
import os

os.environ.setdefault("HF_HOME", "/mnt/d/hf-cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/d/hf-cache/datasets")

from clairic.data_fetch import require_license
from clairic.decontam import remove_eval_overlaps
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
        item = normalize_hf_text_json_row(row, idx)
        if item["text"] and isinstance(item["raw_output"], dict):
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
