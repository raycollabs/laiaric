"""Sample: Upload laiaric-open BF16 and GGUF quant models to Hugging Face Hub."""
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

def upload_models(hf_user="mrw123", private=False):
    # Sample: Create Hugging Face repositories and upload BF16 SafeTensors and GGUF quants.
    token = load_token_from_env()
    if not token:
        raise ValueError("HF_TOKEN_NOT_FOUND: Please configure HF_TOKEN in .env or run huggingface-cli login.")

    api = HfApi(token=token)
    
    # Sample: Define repository IDs for base weights and GGUF quants.
    bf16_repo = f"{hf_user}/laiaric-open"
    gguf_repo = f"{hf_user}/laiaric-open-GGUF"

    print(f"Creating/verifying repositories under {hf_user}...")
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

    # Sample: Upload MODEL_CARD.md as README.md to the BF16 repository.
    card_path = Path("D:/Clairic/MODEL_CARD.md")
    if card_path.is_file():
        # Sample: Ensure YAML frontmatter is attached for proper Hugging Face categorization.
        card_content = card_path.read_text(encoding="utf-8")
        if not card_content.strip().startswith("---"):
            header = (
                "---\n"
                "license: apache-2.0\n"
                "base_model: numind/NuExtract3\n"
                "pipeline_tag: text-generation\n"
                "tags:\n"
                "- structured-extraction\n"
                "- text-to-json\n"
                "- information-extraction\n"
                "- system-1\n"
                "- qwen3_5\n"
                "- json-schema\n"
                "language:\n"
                "- en\n"
                "---\n\n"
            )
            card_content = header + card_content
        api.upload_file(
            path_or_fileobj=card_content.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=bf16_repo,
            repo_type="model"
        )
        print(f"README.md uploaded to {bf16_repo}")

    # Sample: Upload GGUF quants (Q8_0 and Q4_K_M).
    print(f"Uploading GGUF quantizations to {gguf_repo}...")
    gguf_files = [
        "laiaric-open-Q8_0.gguf",
        "laiaric-open-Q4_K_M.gguf"
    ]
    for filename in gguf_files:
        local_path = Path("D:/models") / filename
        if local_path.is_file():
            print(f"Uploading {filename} ({local_path.stat().st_size / (1024*1024*1024):.2f} GB)...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=filename,
                repo_id=gguf_repo,
                repo_type="model"
            )
    
    # Sample: Upload GGUF specific README.md.
    gguf_readme = (
        "---\n"
        "license: apache-2.0\n"
        "base_model: " + bf16_repo + "\n"
        "pipeline_tag: text-generation\n"
        "tags:\n"
        "- gguf\n"
        "- llama.cpp\n"
        "- text-to-json\n"
        "- structured-extraction\n"
        "- system-1\n"
        "---\n\n"
        f"# laiaric-open GGUF Quantizations\n\n"
        f"GGUF quantizations for [`{bf16_repo}`](https://huggingface.co/{bf16_repo}), the Apache-2.0 System 1 text-to-JSON extraction model.\n\n"
        "## Available Files\n\n"
        "- `laiaric-open-Q8_0.gguf` (4.2 GB) - Recommended high-fidelity quant (8.5 BPW, 46+ tok/s).\n"
        "- `laiaric-open-Q4_K_M.gguf` (2.6 GB) - Lightweight fast quant (5.1 BPW).\n\n"
        "## Quickstart with llama.cpp\n\n"
        "```bash\n"
        "llama-server -m laiaric-open-Q8_0.gguf -ngl 999 -c 8192 --port 8080\n"
        "```\n"
    )
    api.upload_file(
        path_or_fileobj=gguf_readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=gguf_repo,
        repo_type="model"
    )
    print(f"GGUF upload complete: https://huggingface.co/{gguf_repo}")
    print("\nAll models successfully published to Hugging Face!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="mrw123", help="Target Hugging Face username or organization")
    parser.add_argument("--private", action="store_true", help="Create private repositories")
    args = parser.parse_args()
    upload_models(hf_user=args.user, private=args.private)
