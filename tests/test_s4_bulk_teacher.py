"""Sample: Test Option B idempotent local teacher resume loop and verification gate."""
import json
from pathlib import Path
import tempfile
import unittest

from clairic.s4_bulk_teacher import run_idempotent_local_labeling


class TestS4BulkTeacher(unittest.TestCase):
    def test_resumes_by_custom_id_and_filters_unverified_labels(self):
        # Sample: Skip already labeled custom_id p1, keep verified label for p2, and reject hallucinated label for p3.
        schema = {"type": "object", "properties": {"vendor": {"type": ["string", "null"]}}, "required": ["vendor"], "additionalProperties": False}
        pairs = [
            {"id": "p1", "text": "Invoice from Alpha Corp", "schema": schema},
            {"id": "p2", "text": "Invoice from Beta Co", "schema": schema},
            {"id": "p3", "text": "Invoice from Gamma LLC", "schema": schema},
        ]

        from clairic.teacher_batch import make_custom_id
        cid1 = make_custom_id(pairs[0]["text"], schema)
        cid2 = make_custom_id(pairs[1]["text"], schema)

        calls = []

        def fake_requester(payload, url):
            # Sample: Return Beta Co for p2 and hallucinated Delta Inc for p3.
            calls.append(payload)
            if len(calls) == 1:
                reply = {"fields": {"vendor": {"value": "Beta Co", "evidence": "Beta Co"}}}
            else:
                reply = {"fields": {"vendor": {"value": "Delta Inc", "evidence": "Delta Inc"}}}
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(reply)}}]}

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out_jsonl = t / "labeled.jsonl"
            rej_jsonl = t / "rejected.jsonl"
            out_jsonl.write_text(json.dumps({"custom_id": cid1, "id": "p1", "text": pairs[0]["text"], "schema": schema, "gold": {"fields": {"vendor": {"value": "Alpha Corp", "evidence": "Alpha Corp"}}}}) + "\n", encoding="utf-8")

            summary = run_idempotent_local_labeling(pairs, out_jsonl, rej_jsonl, requester=fake_requester)
            self.assertEqual(len(calls), 2)
            self.assertEqual(summary["skipped_existing"], 1)
            self.assertEqual(summary["added_verified"], 1)
            self.assertEqual(summary["rejected"], 1)
            kept_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["custom_id"] for r in kept_rows], [cid1, cid2])


if __name__ == "__main__":
    unittest.main()
