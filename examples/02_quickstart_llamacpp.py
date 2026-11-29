"""Sample: Query laiaric-open running on local llama-server via OpenAI-compatible endpoint."""
import json
import urllib.request

def main():
    # Sample: Send structured extraction request to local llama-server on port 8080.
    server_url = "http://127.0.0.1:8080/v1/chat/completions"
    
    schema = {
        "type": "object",
        "properties": {
            "invoice_id": {"type": "string"},
            "vendor_name": {"type": "string"},
            "total_due_usd": {"type": "number"},
            "due_date": {"type": "string"},
            "discount_code": {"type": ["string", "null"]}
        },
        "required": ["invoice_id", "vendor_name", "total_due_usd", "due_date", "discount_code"]
    }

    text = (
        "Bill To: XeditAI Corp\n"
        "From: Cloud Infrastructure Supplies LLC\n"
        "Invoice Number: INV-2026-8819\n"
        "Date Due: December 15, 2026\n"
        "Total Amount Payable: $4,820.75 USD"
    )

    envelope_schema = {
        "type": "object",
        "properties": {
            "fields": {
                "type": "object",
                "properties": {
                    k: {
                        "type": "object",
                        "properties": {"value": v, "evidence": {"type": ["string", "null"]}},
                        "required": ["value", "evidence"],
                        "additionalProperties": False
                    }
                    for k, v in schema["properties"].items()
                },
                "required": schema["required"]
            }
        },
        "required": ["fields"]
    }

    payload = {
        "model": "laiaric-open",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Copy values only from the text. Write null when absent. Include exact evidence."},
            {"role": "user", "content": json.dumps({"schema": schema, "text": text})}
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "laiaric_envelope", "strict": True, "schema": envelope_schema}
        }
    }

    req = urllib.request.Request(
        server_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Sending request to {server_url}...")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            timings = data.get("timings", {})
            tps = timings.get("predicted_per_second", "N/A")
            print(f"\nSpeed: {tps} tokens/second")
            print("\nExtracted Envelope:")
            print(json.dumps(json.loads(content), indent=2))
    except Exception as exc:
        print(f"Error querying server (ensure llama-server is running on port 8080): {exc}")

if __name__ == "__main__":
    main()
