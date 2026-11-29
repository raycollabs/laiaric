"""Sample: Verify Hugging Face authentication and organization access safely."""
import os
from pathlib import Path
from huggingface_hub import HfApi

def get_token():
    # Sample: Read HF_TOKEN safely without logging or printing the secret string.
    for p in [Path("D:/Clairic/.env"), Path.home() / ".env"]:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("HF_TOKEN="):
                    return line.strip().split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("HF_TOKEN")

def main():
    # Sample: Check whoami and list organizations for the active token.
    token = get_token()
    if not token:
        print("ERROR: No token found")
        return
    api = HfApi(token=token)
    user_info = api.whoami()
    username = user_info.get("name")
    orgs = [org.get("name") for org in user_info.get("orgs", [])]
    print(f"Authenticated as user: {username}")
    print(f"User organizations: {orgs}")
    can_write_xeditai = "xeditai" in orgs or username == "xeditai"
    print(f"Access to 'xeditai' namespace: {can_write_xeditai}")

if __name__ == "__main__":
    main()
