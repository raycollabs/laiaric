"""Sample: Test release gate validator checks (F1 delta, null recall, evidence accuracy, ECE, and speed)."""
import unittest

from clairic.release_cards import check_release_gate


class TestReleaseGate(unittest.TestCase):
    def test_release_gate_passes_and_flags_failures(self):
        # Sample: Pass report with F1 0.94 within 5 pts of teacher 0.96 and >=10 pts above base 0.80.
        ok = check_release_gate(
            student={"schema_valid_rate": 1.0, "field_f1": 0.94, "null_recall": 0.92, "evidence_accuracy": 0.97, "ece": 0.08, "tokens_per_sec": 35.0},
            teacher_f1=0.96,
            base_f1=0.80,
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["failed_checks"], [])

        bad = check_release_gate(
            student={"schema_valid_rate": 1.0, "field_f1": 0.85, "null_recall": 0.88, "evidence_accuracy": 0.96, "ece": 0.12, "tokens_per_sec": 20.0},
            teacher_f1=0.96,
            base_f1=0.80,
        )
        self.assertFalse(bad["passed"])
        self.assertIn("null_recall", bad["failed_checks"])
        self.assertIn("ece", bad["failed_checks"])
        self.assertIn("tokens_per_sec", bad["failed_checks"])


if __name__ == "__main__":
    unittest.main()
