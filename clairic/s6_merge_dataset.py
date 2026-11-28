"""Sample: Merge verified JSONL datasets, remove 13-gram eval overlap, and export S6 95/5 chat JSONL files."""
import json
from pathlib import Path

from clairic.build_dataset import build_chat_example, split_train_val, write_jsonl
from clairic.decontam import remove_eval_overlaps
from clairic.label_verify import verify_label


def merge_and_export_s6(source_paths, eval_jsonl, output_dir, val_ratio=0.05, ngram=13):
    # Sample: Combine verified JSONL inputs, drop unverified or overlapping rows, and write train.jsonl and val.jsonl.
    eval_rows = [json.loads(line) for line in Path(eval_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_texts = [row["text"] for row in eval_rows]

    all_rows = []
    skipped_invalid = 0
    for path in source_paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            check = verify_label(item["text"], item["schema"], item["gold"])
            if not check["ok"]:
                skipped_invalid += 1
                continue
            all_rows.append(item)

    clean, removed_overlap = remove_eval_overlaps(all_rows, eval_texts, text_key="text", ngram=ngram)
    chats = [build_chat_example(row["text"], row["schema"], row["gold"]) for row in clean]
    train_rows, val_rows = split_train_val(chats, val_ratio=val_ratio)
    out = Path(output_dir)
    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "val.jsonl", val_rows)
    return {
        "total_kept": len(clean),
        "skipped_invalid": skipped_invalid,
        "removed_overlap": removed_overlap,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
    }
