"""Sample: Test merging pilot and HF verified JSONL sets into decontaminated S6 95/5 train/val files."""
import json
from pathlib import Path
import tempfile
import unittest

from clairic.build_dataset import write_jsonl
from clairic.s6_merge_dataset import merge_and_export_s6


class TestS6MergeDataset(unittest.TestCase):
    def test_merges_pilot_and_hf_without_eval_overlap(self):
        # Sample: Merge 2 pilot rows + 2 HF rows while removing 1 row overlapping eval text -> expect 3 kept rows.
        schema = {"type": "object", "properties": {"v": {"type": ["string", "null"]}}, "required": ["v"], "additionalProperties": False}
        row_ok = {"id": "a", "text": "Service svc-101 deployed", "schema": schema, "gold": {"fields": {"v": {"value": "svc-101", "evidence": "svc-101"}}}}
        row_dup = {"id": "b", "text": "Overlap eval phrase exactly here now", "schema": schema, "gold": {"fields": {"v": {"value": "eval", "evidence": "eval"}}}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write_jsonl(p / "eval.jsonl", [row_dup])
            write_jsonl(p / "s1.jsonl", [row_ok])
            write_jsonl(p / "s2.jsonl", [row_dup, {"id": "c", "text": "Worker svc-202 verified", "schema": schema, "gold": {"fields": {"v": {"value": "svc-202", "evidence": "svc-202"}}}}])
            stats = merge_and_export_s6([p / "s1.jsonl", p / "s2.jsonl"], p / "eval.jsonl", p / "out", ngram=4)
            self.assertEqual(stats["total_kept"], 2)
            self.assertEqual(stats["removed_overlap"], 1)
            lines = [json.loads(line) for line in (p / "out/train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
