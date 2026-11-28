"""Sample: Test S3 corpus guardrails rejecting paraloq/json_data_extraction and building decontaminated Durai training pairs."""
import unittest

from clairic.s3_durai_corpus import (
    assert_trainable_hf_dataset,
    build_durai_s3_seed_pairs,
    collect_durai_contract_pairs,
    prepare_clean_seed_pool,
)


class TestS3DuraiCorpus(unittest.TestCase):
    def test_research_only_dataset_blocked_and_durai_corpus_built(self):
        # Sample: Reject paraloq/json_data_extraction. Mine Durai contracts, kinds, and prompt samples into >=20 clean pairs.
        with self.assertRaisesRegex(ValueError, r"TEST_ONLY_DATASET"):
            assert_trainable_hf_dataset("paraloq/json_data_extraction")
        contracts = collect_durai_contract_pairs(r"D:\plans\durai-consolidated-20261126\durai\contracts")
        self.assertGreaterEqual(len(contracts), 5)
        pairs = build_durai_s3_seed_pairs(r"D:\plans\durai-consolidated-20261126\durai")
        self.assertGreaterEqual(len(pairs), 20)
        res = prepare_clean_seed_pool(pairs, eval_texts=["Invoice 4471 from Acme Ltd"])
        self.assertGreaterEqual(len(res["pairs"]), 20)
        for item in res["pairs"]:
            self.assertIn("text", item)
            self.assertIn("schema", item)
            self.assertTrue(item["license"])


if __name__ == "__main__":
    unittest.main()
