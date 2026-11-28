"""Sample: Format extraction examples into chat messages, mask non-assistant tokens with -100, and split train/val."""
import json
from pathlib import Path
from clairic.teacher_batch import SYSTEM_PROMPT


def build_chat_example(source_text, schema, gold_label):
    # Sample: Pack system rules, user schema/text JSON, and assistant gold JSON into 3 messages.
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"schema": schema, "text": source_text}, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(gold_label, ensure_ascii=False)},
        ]
    }


def mask_assistant_labels(input_ids, assistant_start_index):
    # Sample: Pass ids [10, 11, 12, 13] and assistant_start_index 2. Return [-100, -100, 12, 13].
    return [
        -100 if idx < assistant_start_index else token_id
        for idx, token_id in enumerate(input_ids)
    ]


def split_train_val(rows, val_ratio=0.05):
    # Sample: Pass 20 rows with val_ratio 0.05. Return 19 train rows and 1 val row.
    if not rows:
        return [], []
    val_count = max(1, int(round(len(rows) * val_ratio))) if len(rows) > 1 else 0
    if val_count >= len(rows):
        val_count = len(rows) - 1
    return list(rows[:-val_count]) if val_count else list(rows), list(rows[-val_count:]) if val_count else []


def write_jsonl(path, rows):
    # Sample: Write list of chat example dicts as UTF-8 JSON lines.
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
