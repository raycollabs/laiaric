"""Sample: Run unit tests for Clairic stages S3 to S11 with invoice and Durai fixtures."""
import math
import unittest

from clairic.data_fetch import require_license
from clairic.decontam import remove_eval_overlaps
from clairic.eval_harness import null_precision_recall
from clairic.label_verify import verify_label
from clairic.schema_augment import rename_field
from clairic.scrub import assert_safe_source_path, scrub_pii
from clairic.serve_local import confidence_from_logprobs, enrich_extraction, find_unique_span, p_null_from_top_logprobs


INVOICE_TEXT = "Invoice 4471 from Acme Ltd, total 1,250.00 USD, due 2026-12-15. Ref: Acme Ltd."


class TestDataFetch(unittest.TestCase):
    def test_license_line_required(self):
        # Sample: Check source invoices_v1 with empty license. Expect ValueError LICENSE_MISSING: invoices_v1.
        with self.assertRaisesRegex(ValueError, r"LICENSE_MISSING: invoices_v1"):
            require_license({"source_id": "invoices_v1", "license": ""})


class TestScrub(unittest.TestCase):
    def test_documents_folder_excluded_and_pii_scrubbed(self):
        # Sample: Pass path C:\Users\rigmain\Documents\note.txt. Expect PRIVATE_PATH_FORBIDDEN error.
        with self.assertRaisesRegex(ValueError, r"PRIVATE_PATH_FORBIDDEN"):
            assert_safe_source_path(r"C:\Users\rigmain\Documents\note.txt")
        cleaned = scrub_pii("Mail dev@acme.example or call 555-123-4567.")
        self.assertNotIn("dev@acme.example", cleaned)
        self.assertNotIn("555-123-4567", cleaned)


class TestSchemaAugment(unittest.TestCase):
    def test_rename_keeps_meaning(self):
        # Sample: Rename due_date to payment_deadline. Check gold value remains 2026-12-15.
        schema = {
            "type": "object",
            "properties": {"vendor": {"type": "string"}, "due_date": {"type": "string"}},
            "required": ["vendor", "due_date"],
        }
        gold = {
            "fields": {
                "vendor": {"value": "Acme Ltd", "evidence": "Acme Ltd"},
                "due_date": {"value": "2026-12-15", "evidence": "2026-12-15"},
            }
        }
        new_schema, new_gold = rename_field(schema, gold, "due_date", "payment_deadline")
        self.assertIn("payment_deadline", new_schema["properties"])
        self.assertNotIn("due_date", new_schema["properties"])
        self.assertEqual(new_gold["fields"]["payment_deadline"]["value"], "2026-12-15")


class TestDecontam(unittest.TestCase):
    def test_eval_overlap_removed(self):
        # Sample: Put Invoice 4471 text in eval and train pools. Expect 1 pair removed.
        eval_docs = ["Invoice 4471 from Acme Ltd, total 1,250.00 USD, due 2026-12-15. Ref: Acme Ltd."]
        train_pairs = [
            {"id": "p1", "text": "Invoice 4471 from Acme Ltd, total 1,250.00 USD, due 2026-12-15. Ref: Acme Ltd."},
            {"id": "p2", "text": "Completely unrelated deployment telemetry event on worker node seven."},
        ]
        kept, removed_count = remove_eval_overlaps(train_pairs, eval_docs, ngram=4)
        self.assertEqual(removed_count, 1)
        self.assertEqual([item["id"] for item in kept], ["p2"])


class TestLabelVerify(unittest.TestCase):
    def test_evidence_must_be_substring(self):
        # Sample: Give vendor evidence Acme Limited for Acme Ltd source. Expect EVIDENCE_NOT_FOUND.
        schema = {
            "type": "object",
            "properties": {"vendor": {"type": ["string", "null"]}},
            "required": ["vendor"],
        }
        label = {"fields": {"vendor": {"value": "Acme Limited", "evidence": "Acme Limited"}}}
        result = verify_label(INVOICE_TEXT, schema, label)
        self.assertFalse(result["ok"])
        self.assertIn("EVIDENCE_NOT_FOUND", result["reasons"])

    def test_null_has_no_evidence(self):
        # Sample: Give po_number value null and evidence 4471. Expect NULL_WITH_EVIDENCE.
        schema = {
            "type": "object",
            "properties": {"po_number": {"type": ["string", "null"]}},
            "required": ["po_number"],
        }
        label = {"fields": {"po_number": {"value": None, "evidence": "4471"}}}
        result = verify_label(INVOICE_TEXT, schema, label)
        self.assertFalse(result["ok"])
        self.assertIn("NULL_WITH_EVIDENCE", result["reasons"])


class TestServeLocal(unittest.TestCase):
    def test_span_unique_match(self):
        # Sample: Match Acme Ltd twice -> None. Match 1,250.00 USD once -> exact index span.
        self.assertIsNone(find_unique_span(INVOICE_TEXT, "Acme Ltd"))
        span = find_unique_span(INVOICE_TEXT, "1,250.00 USD")
        self.assertEqual(span, [34, 46])
        self.assertEqual(INVOICE_TEXT[span[0]:span[1]], "1,250.00 USD")

    def test_confidence_from_logprobs(self):
        # Sample: Average token logprobs -0.1 and -0.3. Expect exp(-0.2) near 0.8187.
        conf = confidence_from_logprobs([-0.1, -0.3])
        self.assertAlmostEqual(conf, math.exp(-0.2), places=6)
        p_null = p_null_from_top_logprobs([{"token": "null", "logprob": math.log(0.25)}, {"token": "\"Acme\"", "logprob": math.log(0.75)}])
        self.assertAlmostEqual(p_null, 0.25, places=6)

        stream = [
            {"token": '{"fields":{"vendor":{"value":', "logprob": -1.0},
            {"token": '"Acme', "logprob": -0.1, "top_logprobs": [{"token": "null", "logprob": math.log(0.05)}]},
            {"token": ' Ltd"', "logprob": -0.3},
            {"token": ',"evidence":"Acme Ltd"}}}', "logprob": -0.9},
        ]
        schema = {"type": "object", "properties": {"vendor": {"type": ["string", "null"]}}, "required": ["vendor"]}
        payload = {"fields": {"vendor": {"value": "Acme Ltd", "evidence": "Acme Ltd"}}}
        res = enrich_extraction(INVOICE_TEXT, schema, payload, token_logprobs=stream)
        self.assertAlmostEqual(res["field_confidences"]["vendor"], math.exp(-0.2), places=6)
        self.assertAlmostEqual(res["field_p_null"]["vendor"], 0.05, places=6)


class TestEvalHarness(unittest.TestCase):
    def test_null_f1_known_case(self):
        # Sample: Check 4 gold nulls with 3 predicted true nulls and 1 false null. Expect precision 0.75 and recall 0.75.
        gold_nulls = [True, True, True, True, False]
        pred_nulls = [True, True, True, False, True]
        metrics = null_precision_recall(gold_nulls, pred_nulls)
        self.assertAlmostEqual(metrics["precision"], 0.75, places=6)
        self.assertAlmostEqual(metrics["recall"], 0.75, places=6)
        self.assertAlmostEqual(metrics["f1"], 0.75, places=6)


if __name__ == "__main__":
    unittest.main()
