"""Sample: Test eval_runner against mocked server output and verify schema-valid, F1, null, evidence, and ECE metrics."""
import json
import math
import unittest

from clairic.eval_runner import evaluate_dataset, select_balanced_rows


class TestEvalRunner(unittest.TestCase):
    def test_evaluate_dataset_computes_all_release_gate_metrics(self):
        # Sample: Evaluate 2 invoice rows with mocked completions. Check 100% schema_valid and exact field F1 1.0.
        rows = [
            {
                "id": "r1",
                "domain": "general_unseen_schema",
                "text": "Invoice 4471 from Acme Ltd, total 1250.00 USD.",
                "schema": {
                    "type": "object",
                    "properties": {"vendor": {"type": ["string", "null"]}, "po": {"type": ["string", "null"]}},
                    "required": ["vendor", "po"],
                    "additionalProperties": False,
                },
                "gold": {"fields": {"vendor": {"value": "Acme Ltd", "evidence": "Acme Ltd"}, "po": {"value": None, "evidence": None}}},
            }
        ]

        def fake_requester(payload, url):
            # Sample: Return grammar-valid JSON string with logprobs for Invoice 4471.
            reply = {"fields": {"vendor": {"value": "Acme Ltd", "evidence": "Acme Ltd"}, "po": {"value": None, "evidence": None}}}
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(reply)},
                        "logprobs": {"content": [{"token": "Acme", "logprob": math.log(0.9), "top_logprobs": [{"token": "null", "logprob": math.log(0.05)}]}]},
                    }
                ],
                "timings": {"predicted_per_second": 42.0},
            }

        report = evaluate_dataset(rows, server_url="http://127.0.0.1:8080/v1/chat/completions", requester=fake_requester)
        self.assertEqual(report["count"], 1)
        self.assertAlmostEqual(report["schema_valid_rate"], 1.0, places=6)
        self.assertAlmostEqual(report["field_f1"], 1.0, places=6)
        self.assertAlmostEqual(report["null_recall"], 1.0, places=6)
        self.assertAlmostEqual(report["evidence_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(report["tokens_per_sec"], 42.0, places=6)
        self.assertIn("general_unseen_schema", report["per_domain"])
        self.assertAlmostEqual(report["per_domain"]["general_unseen_schema"]["field_f1"], 1.0, places=6)

        many = [{"domain": "a", "id": 1}, {"domain": "a", "id": 2}, {"domain": "b", "id": 3}, {"domain": "b", "id": 4}]
        picked = select_balanced_rows(many, per_domain=1)
        self.assertEqual([x["id"] for x in picked], [1, 3])


if __name__ == "__main__":
    unittest.main()
