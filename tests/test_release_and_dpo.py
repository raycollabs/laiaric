"""Sample: Test DPO preference pair builder (S8) and Apache-2.0 release card renderer (S12)."""
import unittest

from clairic.dpo_pairs import build_dpo_example
from clairic.release_cards import render_model_card


class TestDpoAndRelease(unittest.TestCase):
    def test_dpo_requires_valid_chosen_and_invalid_rejected(self):
        # Sample: Build DPO pair where chosen passes verify_label and rejected fails with EVIDENCE_NOT_FOUND.
        text = "Invoice 4471 from Acme Ltd."
        schema = {"type": "object", "properties": {"vendor": {"type": ["string", "null"]}}, "required": ["vendor"], "additionalProperties": False}
        chosen = {"fields": {"vendor": {"value": "Acme Ltd", "evidence": "Acme Ltd"}}}
        rejected = {"fields": {"vendor": {"value": "Acme Limited", "evidence": "Acme Limited"}}}
        pair = build_dpo_example(text, schema, chosen, rejected)
        self.assertIn("chosen", pair)
        self.assertIn("rejected", pair)
        with self.assertRaisesRegex(ValueError, r"DPO_CHOSEN_INVALID"):
            build_dpo_example(text, schema, rejected, rejected)

    def test_model_card_lists_apache_license_and_sources(self):
        # Sample: Render model card with gemma-4-12b-it, Apache-2.0, F1 0.91, and 1 data source line.
        card = render_model_card(
            model_name="clairic-durai-12b",
            base_model="google/gemma-4-12B-it",
            license_name="Apache-2.0",
            eval_report={"schema_valid_rate": 1.0, "field_f1": 0.91, "null_recall": 0.93, "evidence_accuracy": 0.96, "ece": 0.05, "tokens_per_sec": 38.0},
            sources=[{"source_id": "suneeldk/text-json", "license": "Apache-2.0"}],
        )
        self.assertIn("Apache-2.0", card)
        self.assertIn("suneeldk/text-json", card)
        self.assertIn("0.91", card)


if __name__ == "__main__":
    unittest.main()
