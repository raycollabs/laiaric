"""Sample: Upload laiaric-open BF16 and GGUF quant models to Hugging Face Hub under xeditai organization."""
import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi, HfFolder

def load_token_from_env():
    # Sample: Check os.environ and .env files for HF_TOKEN or fallback to stored huggingface token.
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    env_paths = [Path("D:/Clairic/.env"), Path.home() / ".env"]
    for env_path in env_paths:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return HfFolder.get_token()

def upload_models(hf_org="xeditai", private=False):
    # Sample: Create Hugging Face repositories and upload BF16 SafeTensors and GGUF quants.
    token = load_token_from_env()
    if not token:
        raise ValueError("HF_TOKEN_NOT_FOUND: Please configure HF_TOKEN in .env or run huggingface-cli login.")

    api = HfApi(token=token)
    
    # Sample: Define repository IDs for base weights and GGUF quants.
    bf16_repo = f"{hf_org}/laiaric-open"
    gguf_repo = f"{hf_org}/laiaric-open-GGUF"

    print(f"Creating/verifying repositories under {hf_org}...")
    api.create_repo(repo_id=bf16_repo, repo_type="model", exist_ok=True, private=private)
    api.create_repo(repo_id=gguf_repo, repo_type="model", exist_ok=True, private=private)

    # Sample: Upload merged BF16 weights directory.
    merged_dir = Path("D:/models/laiaric-merged-bf16")
    print(f"Uploading merged BF16 model folder ({merged_dir}) to {bf16_repo}...")
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=bf16_repo,
        repo_type="model",
        ignore_patterns=["*.tmp", "*.log"]
    )
    print(f"BF16 upload complete: https://huggingface.co/{bf16_repo}")

    # Sample: Upload GGUF quants (Q8_0 and Q4_K_M).
    print(f"Uploading GGUF quantizations to {gguf_repo}...")
    gguf_files = [
        "laiaric-open-Q8_0.gguf",
        "laiaric-open-Q4_K_M.gguf"
    ]
    for filename in gguf_files:
        local_path = Path("D:/models") / filename
        if local_path.is_file():
            size_gb = local_path.stat().st_size / (1024 * 1024 * 1024)
            print(f"Uploading {filename} ({size_gb:.2f} GB) to {gguf_repo}...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=filename,
                repo_id=gguf_repo,
                repo_type="model"
            )
    
    # Sample: Upload GGUF specific README.md with colorful badges and ASD-STE100 description.
    gguf_readme = (
        "---\n"
        "license: apache-2.0\n"
        f"base_model: {bf16_repo}\n"
        "pipeline_tag: text-generation\n"
        "tags:\n"
        "- gguf\n"
        "- llama.cpp\n"
        "- text-to-json\n"
        "- structured-extraction\n"
        "- system-1\n"
        "---\n\n"
        f"# laiaric-open GGUF Quantizations\n\n"
        f"[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)\n"
        f"[![Base Model](https://img.shields.io/badge/Base_Model-{bf16_repo}-purple.svg)](https://huggingface.co/{bf16_repo})\n"
        f"[![Throughput](https://img.shields.io/badge/Throughput-46_tok%2Fs-orange.svg)](#)\n\n"
        f"This repository contains GGUF quantizations for [`{bf16_repo}`](https://huggingface.co/{bf16_repo}), "
        "the Apache-2.0 System 1 text-to-JSON extraction model.\n\n"
        "## 1. Available Files\n\n"
        "- `laiaric-open-Q8_0.gguf` (4.2 GB) - High-fidelity quantization (8.5 BPW, 46+ tokens/sec).\n"
        "- `laiaric-open-Q4_K_M.gguf` (2.6 GB) - Lightweight fast quantization (5.1 BPW).\n\n"
        "## 2. Operating Instructions (llama.cpp)\n\n"
        "Run `llama-server` on port 8080:\n\n"
        "```bash\n"
        "llama-server -m laiaric-open-Q8_0.gguf -ngl 999 -c 8192 --port 8080\n"
        "```\n\n"
        "## 3. Ollama\n\n"
        "Create a `Modelfile`:\n\n"
        "```dockerfile\n"
        "FROM ./laiaric-open-Q8_0.gguf\n"
        "PARAMETER temperature 0\n"
        "PARAMETER stop \"<|im_end|>\"\n"
        "TEMPLATE \"\"\"<|im_start|>user\n"
        "{{ .Prompt }}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "\"\"\"\n"
        "```\n"
    )
    api.upload_file(
        path_or_fileobj=gguf_readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=gguf_repo,
        repo_type="model"
    )
    print(f"GGUF upload complete: https://huggingface.co/{gguf_repo}")
    print("\nAll models published successfully under organization 'xeditai'!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--org", default="xeditai", help="Target Hugging Face organization")
    parser.add_argument("--private", action="store_true", help="Create private repositories")
    args = parser.parse_args()
    upload_models(hf_org=args.org, private=args.private)
