"""Sample: Update README.md on Hugging Face Hub for xeditai/laiaric-open and GGUF."""
import os
from pathlib import Path
from huggingface_hub import HfApi, get_token

def main():
    # Sample: Read HF_TOKEN safely from .env and upload updated README to both Hugging Face repos.
    token = None
    for p in [Path("D:/Clairic/.env"), Path.home() / ".env"]:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("HF_TOKEN="):
                    token = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
                    break
        if token:
            break
    if not token:
        token = os.environ.get("HF_TOKEN") or get_token()
    
    api = HfApi(token=token)
    card_content = Path("D:/Clairic/MODEL_CARD.md").read_bytes()
    
    print("Updating README.md on xeditai/laiaric-open...")
    api.upload_file(
        path_or_fileobj=card_content,
        path_in_repo="README.md",
        repo_id="xeditai/laiaric-open",
        repo_type="model"
    )
    print("xeditai/laiaric-open README.md updated successfully!")

    gguf_readme = (
        "---\n"
        "license: apache-2.0\n"
        "base_model: xeditai/laiaric-open\n"
        "pipeline_tag: text-generation\n"
        "tags:\n"
        "- gguf\n"
        "- llama.cpp\n"
        "- text-to-json\n"
        "- structured-extraction\n"
        "- system-1\n"
        "---\n\n"
        "# laiaric-open GGUF Quantizations\n\n"
        "[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)\n"
        "[![GitHub Repository](https://img.shields.io/badge/GitHub-raycollabs%2Flaiaric-black?logo=github)](https://github.com/raycollabs/laiaric)\n"
        "[![Base Model](https://img.shields.io/badge/Base_Model-xeditai%2Flaiaric--open-purple.svg)](https://huggingface.co/xeditai/laiaric-open)\n"
        "[![Throughput](https://img.shields.io/badge/Throughput-46_tok%2Fs-orange.svg)](#)\n\n"
        "This repository contains GGUF quantizations for [`xeditai/laiaric-open`](https://huggingface.co/xeditai/laiaric-open), "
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
    print("Updating README.md on xeditai/laiaric-open-GGUF...")
    api.upload_file(
        path_or_fileobj=gguf_readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id="xeditai/laiaric-open-GGUF",
        repo_type="model"
    )
    print("xeditai/laiaric-open-GGUF README.md updated successfully!")

if __name__ == "__main__":
    main()
