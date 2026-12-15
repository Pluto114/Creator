"""Synthetic acceptance failures must remain failures or explicit abstentions."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_g2_acceptance_replay as quality  # noqa: E402


def row(recovery, precision, length=1.0, *, applicable=True):
    physical = dict(recovery_fraction=recovery, precision_fraction=precision,
                    total_length_m=length, guarded_gap_false_length_m=0.0)
    return dict(repeat=0, case_id="synthetic", variant="baseline", fraction=0.005,
        common_evaluation=dict(applicable=applicable, physical=physical,
                               false_predicted_length_m=quality.false_length(physical)))


class QualityGates(unittest.TestCase):
    def test_identical_empty_is_protected_but_not_a_recovery_gain(self):
        empty = row(0.0, None, 0.0)
        result = quality.comparison(empty, empty, "common")
        self.assertTrue(quality.protected([result]))
        self.assertFalse(result["recovery_gain"])
        self.assertEqual(result["false_length_delta_m"], 0.0)

    def test_loss_and_invented_length_cannot_average_each_other_away(self):
        control = row(1.0, 1.0)
        lost = quality.comparison(control, row(0.75, 1.0), "common")
        wrong = quality.comparison(control, row(1.0, 0.75), "common")
        self.assertTrue(lost["clean_recovery_loss"])
        self.assertTrue(wrong["false_length_increase"])
        self.assertFalse(quality.protected([lost, wrong]))

    def test_unavailable_comparison_does_not_vacuously_pass(self):
        result = quality.comparison(row(1.0, 1.0, applicable=False), row(1.0, 1.0), "common")
        self.assertFalse(result["available"])
        self.assertFalse(quality.protected([result]))


if __name__ == "__main__":
    unittest.main()
