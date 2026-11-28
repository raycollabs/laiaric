"""Sample: Enforce dataset license rules, refuse test-only datasets, and build safe Durai S3 pairs."""
import json
from pathlib import Path

from clairic.data_fetch import sha256_file
from clairic.decontam import remove_eval_overlaps
from clairic.durai_schemas import app_spec_schema
from clairic.scrub import assert_safe_source_path, deduplicate_texts, scrub_pii

TEST_ONLY_DATASETS = frozenset({"paraloq/json_data_extraction"})


def assert_trainable_hf_dataset(repo_id):
    # Sample: Pass paraloq/json_data_extraction -> raise TEST_ONLY_DATASET error. Pass suneeldk/text-json -> ok.
    if str(repo_id).strip() in TEST_ONLY_DATASETS:
        raise ValueError(f"TEST_ONLY_DATASET: {repo_id}")
    return str(repo_id).strip()


def _to_wsl_or_local(raw_path):
    # Sample: Map D:\plans\foo on Linux to /mnt/d/plans/foo if D:\ path does not exist on Posix.
    p = Path(raw_path)
    if p.exists():
        return p
    text = str(raw_path)
    if len(text) >= 2 and text[1] == ":" and text[0].isalpha():
        drive = text[0].lower()
        rest = text[2:].replace("\\", "/").lstrip("/")
        alt = Path(f"/mnt/{drive}/{rest}")
        if alt.exists():
            return alt
    return p


def collect_durai_contract_pairs(contracts_dir):
    # Sample: Read Durai JSON contracts outside Documents and emit Apache-2.0 structured extraction pairs.
    safe_dir = assert_safe_source_path(contracts_dir)
    root = _to_wsl_or_local(safe_dir)
    if not root.exists():
        return []
    pairs = []
    schema = app_spec_schema()
    for path in sorted(root.glob("*.json")):
        assert_safe_source_path(str(path))
        raw = scrub_pii(path.read_text(encoding="utf-8"))
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError:
            continue
        pairs.append(
            {
                "id": f"durai-contract-{path.stem}",
                "source_id": f"durai/{path.name}",
                "license": "Apache-2.0",
                "sha256": sha256_file(path),
                "text": f"Durai contract file {path.name}: {json.dumps(doc, ensure_ascii=False)}",
                "schema": schema,
            }
        )
    return pairs


def prepare_clean_seed_pool(pairs, eval_texts):
    # Sample: Deduplicate seed pairs by MinHash and strip any pair sharing 13-grams with eval_texts.
    deduped = deduplicate_texts(pairs, text_key="text")
    clean, removed = remove_eval_overlaps(deduped, eval_texts, text_key="text", ngram=13)
    return {"pairs": clean, "removed_overlap": removed, "dedup_dropped": len(pairs) - len(deduped)}
