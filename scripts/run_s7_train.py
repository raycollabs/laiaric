"""Sample: Run QLoRA SFT (S7) on validated train/val JSONL files and save adapter weights."""
import argparse
import json
from pathlib import Path

from clairic.train_sft import SftConfig, run_sft, validate_model_limit


def main():
    # Sample: Launch S7 QLoRA training in WSL2 Ubuntu on data/s6_dataset with max_length 2048 and 12B limit check.
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--param-billions", type=float, required=True)
    parser.add_argument("--train-jsonl", default="/mnt/d/Clairic/data/s6_dataset/train.jsonl")
    parser.add_argument("--val-jsonl", default="/mnt/d/Clairic/data/s6_dataset/val.jsonl")
    parser.add_argument("--out-dir", default="/mnt/d/Clairic/outputs/s7_adapter")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    validate_model_limit(args.param_billions, max_billions=12.0)
    cfg = SftConfig(
        base_model=args.base_model,
        max_length=args.max_length,
        num_train_epochs=args.epochs,
    )
    out = run_sft(cfg, Path(args.train_jsonl), Path(args.val_jsonl), Path(args.out_dir), max_steps=args.max_steps)
    print(json.dumps({"adapter_dir": out, "base_model": args.base_model}))


if __name__ == "__main__":
    main()
