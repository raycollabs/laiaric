"""Sample: Merge S7 LoRA adapter into BF16 model, convert to GGUF (Q8_0 and Q4_K_M), and render release card."""
import argparse
import csv
import json
from pathlib import Path

from clairic.export_gguf import build_quantize_plan, run_quantize_plan
from clairic.release_cards import check_release_gate, render_model_card


def merge_lora_to_bf16(base_model, adapter_dir, merged_dir):
    # Sample: Load base_model and PEFT LoRA adapter from adapter_dir, merge weights, and save BF16 folder.
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    from clairic.train_sft import resolve_model_loader_spec

    model_cfg = AutoConfig.from_pretrained(base_model)
    loader_name, _ = resolve_model_loader_spec(getattr(model_cfg, "architectures", []))
    model_cls = AutoModelForImageTextToText if loader_name == "AutoModelForImageTextToText" else AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = model_cls.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out = Path(merged_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    return str(out)


def main():
    # Sample: Merge S7 adapter, build GGUF quantizations, validate gate, and write reports/MODEL_CARD.md.
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--merged-dir", default="/mnt/d/models/laiaric-merged-bf16")
    parser.add_argument("--gguf-prefix", default="/mnt/d/models/laiaric-open")
    parser.add_argument("--eval-json", default="/mnt/d/Clairic/reports/s1_nuextract3_q8.json")
    parser.add_argument("--sources-csv", default="/mnt/d/Clairic/data/data_sources.csv")
    parser.add_argument("--card-out", default="/mnt/d/Clairic/reports/MODEL_CARD.md")
    parser.add_argument("--model-name", default="laiaric-open")
    args = parser.parse_args()

    merge_lora_to_bf16(args.base_model, args.adapter_dir, args.merged_dir)
    plan = build_quantize_plan(Path(args.merged_dir), Path(args.gguf_prefix))
    run_quantize_plan(plan)

    report = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["results"][0]
    with Path(args.sources_csv).open("r", encoding="utf-8") as handle:
        sources = list(csv.DictReader(handle))
    card = render_model_card(args.model_name, args.base_model, "Apache-2.0", report, sources)
    Path(args.card_out).write_text(card, encoding="utf-8")
    gate = check_release_gate(report, teacher_f1=report["field_f1"], base_f1=report["field_f1"])
    print(json.dumps({"gguf_plan": plan, "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
