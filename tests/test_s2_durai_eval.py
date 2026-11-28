"""Sample: Test 300-document S2 Durai eval set builder for 6 domains, 25% null share, safety checks, and SHA-256 hash."""
import json
from pathlib import Path
import tempfile
import unittest

from clairic.durai_schemas import DURAI_DOMAINS
from clairic.label_verify import verify_label
from clairic.s2_durai_seed import build_s2_eval_dataset, write_frozen_s2_eval


class TestS2DuraiEval(unittest.TestCase):
    def test_300_docs_six_domains_null_ratio_and_freeze(self):
        # Sample: Build 300 S2 items. Check 50 items per domain, >=25% null fields, 100% verify_label pass, and frozen hash.
        rows = build_s2_eval_dataset()
        self.assertEqual(len(rows), 300)

        counts = {domain: 0 for domain in DURAI_DOMAINS}
        total_fields = 0
        null_fields = 0
        for row in rows:
            counts[row["domain"]] += 1
            check = verify_label(row["text"], row["schema"], row["gold"])
            self.assertTrue(check["ok"], msg=f"Failed row {row['id']}: {check}")
            for entry in row["gold"]["fields"].values():
                total_fields += 1
                if entry["value"] is None:
                    null_fields += 1

        for domain in DURAI_DOMAINS:
            self.assertEqual(counts[domain], 50)
        self.assertGreaterEqual(null_fields / total_fields, 0.25)

        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_frozen_s2_eval(Path(tmp), rows)
            self.assertEqual(manifest["count"], 300)
            self.assertTrue((Path(tmp) / "s2_eval.jsonl").is_file())
            self.assertTrue((Path(tmp) / "manifest.json").is_file())
            saved = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
