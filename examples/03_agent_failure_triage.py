"""Sample: Use laiaric-open as an autonomous agent reflex parser for server failure triage."""
import json
from clairic.serve_local import enrich_extraction

def main():
    # Sample: Demonstrate parsing messy production failure logs into strict action items.
    schema = {
        "type": "object",
        "properties": {
            "fault_domain": {"type": "string"},
            "affected_service": {"type": "string"},
            "error_code": {"type": "integer"},
            "root_cause": {"type": "string"},
            "mitigation": {"type": "string"},
            "pagerduty_escalation": {"type": "boolean"}
        },
        "required": ["fault_domain", "affected_service", "error_code", "root_cause", "mitigation", "pagerduty_escalation"]
    }

    log_dump = (
        "2026-11-29T04:12:08Z [CRITICAL] worker-pool-04 kernel panic: OOMKilled\n"
        "Service checkout-processor terminated with exit code 137.\n"
        "Root cause: Unbounded queue buffer in memory during flash sale.\n"
        "Auto-remediation executed: Spawned container pool with 16GB memory ceiling.\n"
        "PagerDuty alert triggered for tier-1 on-call rotation."
    )

    mock_model_response = {
        "fields": {
            "fault_domain": {"value": "worker-pool-04", "evidence": "worker-pool-04"},
            "affected_service": {"value": "checkout-processor", "evidence": "checkout-processor"},
            "error_code": {"value": 137, "evidence": "137"},
            "root_cause": {"value": "Unbounded queue buffer in memory during flash sale", "evidence": "Unbounded queue buffer in memory during flash sale"},
            "mitigation": {"value": "Spawned container pool with 16GB memory ceiling", "evidence": "Spawned container pool with 16GB memory ceiling"},
            "pagerduty_escalation": {"value": True, "evidence": "PagerDuty alert triggered"}
        }
    }

    enriched = enrich_extraction(log_dump, schema, mock_model_response)
    print("Schema Conformance:", enriched["valid"])
    print("Extracted Spans:")
    for field, span in enriched["spans"].items():
        print(f"  {field}: {span}")

if __name__ == "__main__":
    main()
