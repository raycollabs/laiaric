"""Sample: Run Option B local OpenAI-compatible teacher over seed pairs with custom_id resume and verify_label."""
import json
from pathlib import Path

from clairic.label_verify import verify_label
from clairic.serve_local import DEFAULT_SERVER_URL, post_chat_json
from clairic.teacher_batch import build_local_teacher_request, make_custom_id


def run_idempotent_local_labeling(pairs, out_jsonl, rejected_jsonl, server_url=DEFAULT_SERVER_URL, model="local", requester=post_chat_json):
    # Sample: Resume from out_jsonl custom_ids, call local teacher for remaining pairs, verify evidence, and append JSONL.
    out_path = Path(out_jsonl)
    rej_path = Path(rejected_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line).get("custom_id"))
    if rej_path.is_file():
        for line in rej_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line).get("custom_id"))

    skipped_existing = 0
    added_verified = 0
    rejected = 0

    with out_path.open("a", encoding="utf-8") as out_f, rej_path.open("a", encoding="utf-8") as rej_f:
        for pair in pairs:
            cid = make_custom_id(pair["text"], pair["schema"])
            if cid in seen:
                skipped_existing += 1
                continue
            seen.add(cid)
            req = build_local_teacher_request(pair["text"], pair["schema"], model=model)
            try:
                resp = requester(req, url=server_url)
                choice = resp["choices"][0]
                if choice.get("finish_reason") == "length":
                    rej_f.write(json.dumps({"custom_id": cid, "id": pair.get("id"), "reason": "MAX_TOKENS"}) + "\n")
                    rejected += 1
                    continue
                gold = json.loads(choice["message"]["content"])
            except Exception as exc:
                rej_f.write(json.dumps({"custom_id": cid, "id": pair.get("id"), "reason": f"REQUEST_ERROR:{type(exc).__name__}"}) + "\n")
                rejected += 1
                continue

            check = verify_label(pair["text"], pair["schema"], gold)
            if not check["ok"]:
                rej_f.write(json.dumps({"custom_id": cid, "id": pair.get("id"), "reason": ",".join(check["reasons"])}) + "\n")
                rejected += 1
                continue
            row = {"custom_id": cid, "id": pair.get("id"), "text": pair["text"], "schema": pair["schema"], "gold": gold}
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            added_verified += 1

    return {"skipped_existing": skipped_existing, "added_verified": added_verified, "rejected": rejected}
