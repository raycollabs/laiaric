"""Sample: Test open Hugging Face seed adapter and reject paraloq/json_data_extraction."""
import unittest

from clairic.s3_hf_datasets import OPEN_TRAIN_SOURCES, normalize_hf_text_json_row, validate_train_source_list


class TestS3HfDatasets(unittest.TestCase):
    def test_blocks_research_only_and_normalizes_text_json_row(self):
        # Sample: Validate OPEN_TRAIN_SOURCES passes and paraloq/json_data_extraction fails TEST_ONLY_DATASET.
        self.assertTrue(validate_train_source_list(OPEN_TRAIN_SOURCES))
        with self.assertRaisesRegex(ValueError, r"TEST_ONLY_DATASET"):
            validate_train_source_list([{"repo_id": "paraloq/json_data_extraction", "license": "research-only"}])
        norm = normalize_hf_text_json_row({"input": "Order 9 from Beta Co", "output": "{\"order_id\": 9}"}, idx=0)
        self.assertEqual(norm["id"], "hf-tj-00000")
        self.assertEqual(norm["license"], "Apache-2.0")


if __name__ == "__main__":
    unittest.main()
