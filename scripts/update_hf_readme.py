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

if __name__ == "__main__":
    main()
