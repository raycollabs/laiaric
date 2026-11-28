"""Sample: Build validated DPO chosen/rejected preference pairs for Step S8."""
import json

from clairic.label_verify import verify_label
from clairic.teacher_batch import SYSTEM_PROMPT


def build_dpo_example(source_text, schema, chosen_label, rejected_label):
    # Sample: Verify chosen passes label_verify and rejected fails label_verify. Return DPO prompt/chosen/rejected dict.
    chosen_check = verify_label(source_text, schema, chosen_label)
    if not chosen_check["ok"]:
        raise ValueError(f"DPO_CHOSEN_INVALID: {chosen_check['reasons']}")
    rejected_check = verify_label(source_text, schema, rejected_label)
    if rejected_check["ok"]:
        raise ValueError("DPO_REJECTED_IS_VALID")
    prompt = json.dumps({"system": SYSTEM_PROMPT, "schema": schema, "text": source_text}, ensure_ascii=False)
    return {
        "prompt": prompt,
        "chosen": json.dumps(chosen_label, ensure_ascii=False),
        "rejected": json.dumps(rejected_label, ensure_ascii=False),
        "rejected_reasons": rejected_check["reasons"],
    }
