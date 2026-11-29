"""Sample: Run laiaric-open structured extraction using native Hugging Face transformers."""
import json
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

def main():
    # Sample: Initialize model and tokenizer from Hugging Face repository xeditai/laiaric-open.
    model_id = "xeditai/laiaric-open"
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # Sample: Define schema for extracting software service specifications.
    schema = {
        "type": "object",
        "properties": {
            "service_name": {"type": "string"},
            "version": {"type": "string"},
            "maintainer_email": {"type": "string"},
            "port": {"type": "integer"},
            "database": {"type": "string"},
            "backup_schedule": {"type": ["string", "null"]}
        },
        "required": ["service_name", "version", "maintainer_email", "port", "database", "backup_schedule"]
    }

    # Sample: Provide unstructured document text.
    text = (
        "Project: order-stream-processor\n"
        "Release: v3.1.2\n"
        "Lead: ops@xeditai.internal\n"
        "Listening Port: 8443\n"
        "Storage Engine: PostgreSQL 16\n"
        "Notice: Backup schedules have not been configured yet."
    )

    prompt = json.dumps({"schema": schema, "text": text}, ensure_ascii=False)
    messages = [{"role": "user", "content": prompt}]
    chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)
    print("Extracting structured JSON (System 1 reflex)...")
    outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.0)
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    print("\n--- Extracted JSON Result ---")
    print(response)

if __name__ == "__main__":
    main()
