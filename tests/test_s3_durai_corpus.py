"""Sample: Test S3 corpus guardrails rejecting paraloq/json_data_extraction and building decontaminated Durai training pairs."""
import unittest

from clairic.s3_durai_corpus import assert_trainable_hf_dataset, collect_durai_contract_pairs


class TestS3DuraiCorpus(unittest.TestCase):
    def test_research_only_dataset_blocked_and_durai_contracts_mined(self):
        # Sample: Reject paraloq/json_data_extraction for training. Mine non-private Durai contracts into schema pairs.
        with self.assertRaisesRegex(ValueError, r"TEST_ONLY_DATASET"):
            assert_trainable_hf_dataset("paraloq/json_data_extraction")
        pairs = collect_durai_contract_pairs(r"D:\plans\durai-consolidated-20261126\durai\contracts")
        self.assertGreaterEqual(len(pairs), 5)
        for item in pairs:
            self.assertIn("text", item)
            self.assertIn("schema", item)
            self.assertTrue(item["license"])


if __name__ == "__main__":
    unittest.main()
