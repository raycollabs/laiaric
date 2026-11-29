"""Sample: Run S2 Durai evaluation dataset against running llama-server and save reports."""
import argparse
import json
from pathlib import Path
from clairic.eval_runner import evaluate_dataset, load_s2_jsonl, select_balanced_rows

def main():
    # Sample: Evaluate frozen S2 dataset rows against http://127.0.0.1:18090 and write output JSON.
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-jsonl", default=r"D:\Clairic\data\s2_eval\s2_eval.jsonl")
    parser.add_argument("--server-url", default="http://127.0.0.1:18090/v1/chat/completions")
    parser.add_argument("--per-domain", type=int, default=10)
    parser.add_argument("--out", default=r"D:\Clairic\reports\s10_laiaric_open_q8.json")
    args = parser.parse_args()

    all_rows = load_s2_jsonl(args.eval_jsonl)
    if args.per_domain and args.per_domain > 0:
        rows = select_balanced_rows(all_rows, per_domain=args.per_domain)
    else:
        rows = all_rows

    print(f"Evaluating {len(rows)} rows against {args.server_url}...")
    report = evaluate_dataset(rows, server_url=args.server_url)
    report["model_file"] = "laiaric-open-Q8_0.gguf"
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_payload = {"results": [report]}
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(out_payload, indent=2))

if __name__ == "__main__":
    main()
