"""Sample: Live test of laiaric-open 3-candidate generation."""
import json
from clairic.durai_schemas import app_spec_schema
from clairic.laya_pipeline import generate_three_candidates

def main():
    # Sample: Ask laiaric-open on port 18090 to generate 3 diverse structured candidates for a Durai context.
    durai_context = (
        "User prompt: Build order-stream-service under logistics-fleet.\n"
        "Ontology pack durai-ontology/v6 requires Kafka and PostgreSQL.\n"
        "Risk profile: High throughput failover needed. Reviewer separation required."
    )
    schema = app_spec_schema()
    candidates = generate_three_candidates(
        durai_context=durai_context,
        schema=schema,
        server_url="http://127.0.0.1:18090/v1/chat/completions",
    )
    print("Generated 3 Candidates from laiaric-open:")
    for idx, cand in enumerate(candidates):
        print(f"\n--- Candidate {idx + 1} ---")
        print(f"Valid: {cand['valid']}")
        print(f"Confidence: {cand['confidence']:.4f}")
        print("Fields:")
        for k, v in cand["fields"].items():
            print(f"  {k}: {v.get('value')} (evidence: {v.get('evidence')})")
    
    out_file = "D:/Clairic/reports/laya_three_candidates_live.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2)
    print(f"\nSaved candidates to {out_file}")

if __name__ == "__main__":
    main()
