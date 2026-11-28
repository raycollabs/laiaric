"""Sample: Test Clairic MCP tool wrapper extract_tool and A2A agent card metadata."""
import json
import math
import unittest

from clairic.mcp_tools import a2a_agent_card, extract_tool


class TestMcpAndA2a(unittest.TestCase):
    def test_extract_tool_and_a2a_card(self):
        # Sample: Call extract_tool on Invoice 4471 with fake llama-server requester and verify A2A card skills.
        text = "Invoice 4471 from Acme Ltd, total 1,250.00 USD."
        schema = {"type": "object", "properties": {"vendor": {"type": ["string", "null"]}}, "required": ["vendor"], "additionalProperties": False}

        def fake_post(payload, url):
            # Sample: Return Acme Ltd extraction JSON and token logprob stream.
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({"fields": {"vendor": {"value": "Acme Ltd", "evidence": "Acme Ltd"}}})},
                        "logprobs": {"content": [{"token": '"Acme', "logprob": math.log(0.95), "top_logprobs": []}]},
                    }
                ]
            }

        out = extract_tool(text, schema, requester=fake_post)
        self.assertTrue(out["valid"])
        self.assertEqual(out["fields"]["vendor"]["value"], "Acme Ltd")
        self.assertEqual(out["spans"]["vendor"], [18, 26])

        card = a2a_agent_card()
        self.assertEqual(card["license"], "Apache-2.0")
        skill_ids = [s["id"] for s in card["skills"]]
        self.assertIn("extract", skill_ids)
        self.assertIn("laya_three_candidates", skill_ids)


if __name__ == "__main__":
    unittest.main()
