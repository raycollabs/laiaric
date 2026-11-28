"""Sample: Test 3-candidate generation from Durai context and Laya winner selection end-to-end with mocks."""
import json
import math
import unittest

from clairic.durai_schemas import app_spec_schema
from clairic.laya_pipeline import generate_three_and_select


class TestLayaPipeline(unittest.TestCase):
    def test_generate_three_candidates_and_laya_picks_winner(self):
        # Sample: Request 3 structured candidates from Clairic and let Laya select candidate 1.
        source_text = (
            "User prompt: Create checkout app checkout-v2 under retail-order. "
            "Ontology pack durai-ontology/v4 requires PostgreSQL. "
            "RL options: SINGLE, SUBAGENTS, TEAM."
        )
        schema = app_spec_schema()
        calls = []

        def fake_clairic(payload, url):
            # Sample: Emit distinct strategy values across call 0 (SINGLE), 1 (SUBAGENTS), and 2 (TEAM).
            idx = len(calls)
            calls.append(payload)
            strategy = ["SINGLE", "SUBAGENTS", "TEAM"][idx]
            reply = {
                "fields": {
                    "app_name": {"value": "checkout-v2", "evidence": "checkout-v2"},
                    "domain_profile": {"value": "retail-order", "evidence": "retail-order"},
                    "strategy": {"value": strategy, "evidence": strategy},
                    "ontology_pack_id": {"value": "durai-ontology/v4", "evidence": "durai-ontology/v4"},
                    "requires_postgresql": {"value": True, "evidence": "PostgreSQL"},
                    "primary_risk": {"value": None, "evidence": None},
                }
            }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(reply)},
                        "logprobs": {"content": [{"token": strategy, "logprob": math.log(0.9)}]},
                    }
                ]
            }

        def fake_laya(payload, url):
            # Sample: Select index 1 (SUBAGENTS) for checkout-v2.
            return {"choices": [{"message": {"content": json.dumps({"selected_index": 1, "reason": "Matches API split"})}}]}

        result = generate_three_and_select(
            user_prompt="Create checkout app checkout-v2",
            durai_context=source_text,
            schema=schema,
            clairic_requester=fake_clairic,
            laya_requester=fake_laya,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(result["candidates"]), 3)
        self.assertTrue(all(item["valid"] for item in result["candidates"]))
        self.assertEqual(result["winner_index"], 1)
        self.assertEqual(result["winner"]["fields"]["strategy"]["value"], "SUBAGENTS")


if __name__ == "__main__":
    unittest.main()
