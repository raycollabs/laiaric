"""Sample: Run S1 shootout over 1 or more GGUF models with llama-server and write metric report JSON."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.request

from clairic.eval_runner import evaluate_dataset, load_s2_jsonl, select_balanced_rows


def wait_for_health(health_url, proc=None, log_path=None, timeout_seconds=120):
    # Sample: Poll http://127.0.0.1:8080/health up to timeout_seconds until status is ok.
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-1200:] if log_path and Path(log_path).is_file() else ""
            raise RuntimeError(f"SERVER_EXITED({proc.returncode}): {tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "ok":
                    return True
        except Exception:
            time.sleep(1)
    tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-1200:] if log_path and Path(log_path).is_file() else ""
    raise RuntimeError(f"SERVER_NOT_READY: {health_url} {tail}")


def assert_no_running_server():
    # Sample: Refuse launch if another llama-server process is active so GPU memory stays bounded.
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe"], capture_output=True, text=True, check=False)
    if "llama-server.exe" in (out.stdout or ""):
        raise RuntimeError("ACTIVE_LLAMA_SERVER_FOUND: stop existing server before starting S1 model")


def benchmark_gguf(gguf_path, eval_rows, server_bin, port=18090, limit=30, ts="13,10", ctx=8192, reasoning_off=False):
    # Sample: Start 1 llama-server on gguf_path, score limit rows from eval_rows, stop server, and return metrics dict.
    assert_no_running_server()
    cmd = [
        str(server_bin),
        "-m", str(gguf_path),
        "-ngl", "999",
        "-sm", "layer",
        "-mg", "0",
        "-ts", str(ts),
        "-c", str(ctx),
        "-np", "1",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fa", "on",
        "--jinja",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if reasoning_off:
        cmd.extend(["--reasoning", "off"])

    log_path = Path(r"D:\Clairic\reports") / f"llama_server_{port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f)
        try:
            wait_for_health(f"http://127.0.0.1:{port}/health", proc=proc, log_path=log_path, timeout_seconds=120)
            report = evaluate_dataset(
                eval_rows,
                server_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                limit=limit,
            )
            report["model_file"] = Path(gguf_path).name
            return report
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main():
    # Sample: Run S1 shootout on gemma-4-12b-it-Q8_0.gguf over balanced S2 items and save reports/s1_shootout.json.
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", action="append", required=True)
    parser.add_argument("--eval-jsonl", default=r"D:\Clairic\data\s2_eval\s2_eval.jsonl")
    parser.add_argument("--server-bin", default=r"D:\llama-flint\llama-server.exe")
    parser.add_argument("--per-domain", type=int, default=10)
    parser.add_argument("--ts", default="12,10")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--out", default=r"D:\Clairic\reports\s1_shootout.json")
    parser.add_argument("--reasoning-off", action="store_true")
    args = parser.parse_args()

    rows = select_balanced_rows(load_s2_jsonl(args.eval_jsonl), per_domain=args.per_domain)
    results = []
    for index, gguf_path in enumerate(args.gguf):
        metrics = benchmark_gguf(
            gguf_path,
            rows,
            args.server_bin,
            port=18090 + index,
            limit=None,
            ts=args.ts,
            ctx=args.ctx,
            reasoning_off=args.reasoning_off,
        )
        results.append(metrics)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(json.dumps({"results": results}, indent=2))


if __name__ == "__main__":
    main()
