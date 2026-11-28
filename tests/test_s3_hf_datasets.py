"""Sample: Test open Hugging Face seed adapter, suneeldk text-json parsing, and hallucination filtering."""
import unittest

from clairic.label_verify import verify_label
from clairic.s3_hf_datasets import (
    OPEN_TRAIN_SOURCES,
    build_grounded_example_from_abr_row,
    build_grounded_example_from_text_json,
    normalize_hf_text_json_row,
    validate_train_source_list,
)


class TestS3HfDatasets(unittest.TestCase):
    def test_blocks_research_only_and_normalizes_text_json_row(self):
        # Sample: Validate OPEN_TRAIN_SOURCES passes and paraloq/json_data_extraction fails TEST_ONLY_DATASET.
        self.assertTrue(validate_train_source_list(OPEN_TRAIN_SOURCES))
        with self.assertRaisesRegex(ValueError, r"TEST_ONLY_DATASET"):
            validate_train_source_list([{"repo_id": "paraloq/json_data_extraction", "license": "research-only"}])
        norm = normalize_hf_text_json_row({"input": "Order 9 from Beta Co", "output": "{\"order_id\": 9}"}, idx=0)
        self.assertEqual(norm["id"], "hf-tj-00000")
        self.assertEqual(norm["license"], "Apache-2.0")

    def test_text_json_parser_cleans_unverified_hallucinations_to_null(self):
        # Sample: Parse Input/Schema/Output bug text where John Doe is absent from text -> converted to null and passes verify_label.
        sample_row = {
            "text": (
                "### Input: My game crashes when I attempt to save after completing level 5.\n"
                "### Schema: {\"reporter\": \"string|null\", \"actual\": \"string\"}\n"
                "### Output: {\"reporter\": \"John Doe\", \"actual\": \"Game crashes\"}"
            )
        }
        ex = build_grounded_example_from_text_json(sample_row, idx=3)
        self.assertIsNotNone(ex)
        check = verify_label(ex["text"], ex["schema"], ex["gold"])
        self.assertTrue(check["ok"])
        self.assertIsNone(ex["gold"]["fields"]["reporter"]["value"])
        self.assertEqual(ex["gold"]["fields"]["actual"]["value"], "game crashes")

    def test_abr_synthetic_grounds_exact_values_and_preserves_nulls(self):
        # Sample: Ground abr-6024 row where product_name=GardenMate hose reel appears and discount=null has null evidence.
        row = {
            "id": "abr-0",
            "text": "I bought the GardenMate hose reel on July 29, 2025 for 213.25 BRL.",
            "schema": {"type": "object", "properties": {"product_name": {"type": ["string", "null"]}, "discount": {"type": ["string", "null"]}}},
            "expected": {"product_name": "GardenMate hose reel", "discount": None},
        }
        ex = build_grounded_example_from_abr_row(row, idx=0)
        self.assertIsNotNone(ex)
        self.assertTrue(verify_label(ex["text"], ex["schema"], ex["gold"])["ok"])
        self.assertIsNone(ex["gold"]["fields"]["discount"]["value"])
        self.assertEqual(ex["gold"]["fields"]["product_name"]["evidence"], "GardenMate hose reel")


if __name__ == "__main__":
    unittest.main()
