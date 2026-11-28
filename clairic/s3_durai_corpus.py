"""Sample: Enforce dataset license rules, refuse test-only datasets, and mine non-private Durai S3 pairs."""
import json
from pathlib import Path

from clairic.data_fetch import sha256_file
from clairic.decontam import remove_eval_overlaps
from clairic.durai_schemas import app_spec_schema, failure_triage_schema, hillclimb_policy_candidate_schema
from clairic.schema_augment import add_distractor_field, rename_field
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
                "source_id": f"durai/contracts/{path.name}",
                "license": "Apache-2.0",
                "sha256": sha256_file(path),
                "text": f"Durai contract file {path.name}: {json.dumps(doc, ensure_ascii=False)}",
                "schema": schema,
            }
        )
    return pairs


def collect_durai_prompt_pairs(durai_root):
    # Sample: Read Durai prompt samples, kinds, and packs outside Documents into schema-paired rows.
    safe_root = assert_safe_source_path(durai_root)
    root = _to_wsl_or_local(safe_root)
    pairs = []

    samples_file = root / "design/prompt/samples.json"
    if samples_file.is_file():
        assert_safe_source_path(str(samples_file))
        data = json.loads(scrub_pii(samples_file.read_text(encoding="utf-8")))
        digest = sha256_file(samples_file)
        for sample in data.get("samples", []):
            req_text = scrub_pii(str(sample.get("request_text", "")))
            kind_key = str(sample.get("kind_key", "unknown"))
            skey = str(sample.get("sample_key", len(pairs)))
            pairs.append(
                {
                    "id": f"durai-prompt-{skey.lower()}",
                    "source_id": "durai/design/prompt/samples.json",
                    "license": "Apache-2.0",
                    "sha256": digest,
                    "text": f"User prompt ({skey}): {req_text} Mapped kind: {kind_key}.",
                    "schema": app_spec_schema(),
                }
            )
            variant_schema, _ = rename_field(app_spec_schema(), {"fields": {}}, "domain_profile", "prompt_kind")
            variant_schema, _ = add_distractor_field(variant_schema, {"fields": {}}, "reviewer_note")
            pairs.append(
                {
                    "id": f"durai-prompt-var-{skey.lower()}",
                    "source_id": "durai/design/prompt/samples.json",
                    "license": "Apache-2.0",
                    "sha256": digest,
                    "text": f"Durai context + prompt ({skey}): {req_text} Component kind {kind_key}.",
                    "schema": variant_schema,
                }
            )

    kinds_file = root / "design/prompt/kinds.json"
    if kinds_file.is_file():
        assert_safe_source_path(str(kinds_file))
        kdata = json.loads(scrub_pii(kinds_file.read_text(encoding="utf-8")))
        kdigest = sha256_file(kinds_file)
        for item in kdata.get("kinds", []):
            key = str(item.get("kind_key", ""))
            desc = scrub_pii(str(item.get("description", "")))
            pairs.append(
                {
                    "id": f"durai-kind-{key}",
                    "source_id": "durai/design/prompt/kinds.json",
                    "license": "Apache-2.0",
                    "sha256": kdigest,
                    "text": f"Durai kind {key} ({item.get('name', '')}): {desc}",
                    "schema": hillclimb_policy_candidate_schema(),
                }
            )

    packs_dir = root / "packs"
    if packs_dir.is_dir():
        for pack_file in sorted(packs_dir.glob("*.json")):
            assert_safe_source_path(str(pack_file))
            content = scrub_pii(pack_file.read_text(encoding="utf-8"))
            pairs.append(
                {
                    "id": f"durai-pack-{pack_file.stem}",
                    "source_id": f"durai/packs/{pack_file.name}",
                    "license": "Apache-2.0",
                    "sha256": sha256_file(pack_file),
                    "text": f"Durai pack {pack_file.name}: {content[:6000]}",
                    "schema": failure_triage_schema(),
                }
            )
    return pairs


def build_durai_s3_seed_pairs(durai_root):
    # Sample: Combine Durai contracts, prompt samples, kinds, and packs into one S3 seed list.
    root = _to_wsl_or_local(assert_safe_source_path(durai_root))
    pairs = []
    pairs.extend(collect_durai_contract_pairs(str(root / "contracts")))
    pairs.extend(collect_durai_prompt_pairs(str(root)))
    return pairs


def prepare_clean_seed_pool(pairs, eval_texts):
    # Sample: Deduplicate seed pairs by MinHash and strip any pair sharing 13-grams with eval_texts.
    deduped = deduplicate_texts(pairs, text_key="text")
    clean, removed = remove_eval_overlaps(deduped, eval_texts, text_key="text", ngram=13)
    return {"pairs": clean, "removed_overlap": removed, "dedup_dropped": len(pairs) - len(deduped)}
