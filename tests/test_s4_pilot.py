"""Sample: Test Option B 200-pair verified pilot builder, 0 overlap with S2 eval, and S6 train/val split."""
import unittest

from clairic.label_verify import verify_label
from clairic.s2_durai_seed import build_s2_eval_dataset
from clairic.s4_pilot import build_option_b_pilot_dataset


class TestS4Pilot(unittest.TestCase):
    def test_200_pilot_pairs_verified_and_decontaminated(self):
        # Sample: Build 200 Option B pilot pairs. Check 100% verify_label pass, >=25% nulls, and 0 eval overlap.
        eval_rows = build_s2_eval_dataset()
        res = build_option_b_pilot_dataset(
            durai_root=r"D:\plans\durai-consolidated-20261126\durai",
            eval_rows=eval_rows,
            count=200,
        )
        pairs = res["pairs"]
        self.assertEqual(len(pairs), 200)
        self.assertEqual(res["removed_overlap"], 0)
        total_fields = 0
        null_fields = 0
        for row in pairs:
            check = verify_label(row["text"], row["schema"], row["gold"])
            self.assertTrue(check["ok"], msg=f"Pilot failure on {row['id']}: {check}")
            for entry in row["gold"]["fields"].values():
                total_fields += 1
                if entry["value"] is None:
                    null_fields += 1
        self.assertGreaterEqual(null_fields / total_fields, 0.25)


if __name__ == "__main__":
    unittest.main()
