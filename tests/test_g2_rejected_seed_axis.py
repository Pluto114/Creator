"""Counterexamples for reaching rejected parents without weakening admission."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rejected_seed_axis as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_live_seed_axis import fixture  # noqa: E402


def rejected(seed_x=319.75):
    pre, seeds, actual, context = fixture(seed_x=seed_x, parent_x=319.75)
    pre.pop("axis_admission")
    pre["segments"] = [[[321.25, .5, 1.], [321.25, 4.5, 1.]]]
    pre["selected_readout"]["graph"]["model"]["centroid"][0] = 321.25
    pre["selected_readout"]["rgb_cell_clip"] = dict(segments=copy.deepcopy(pre["segments"]))
    post = method.admission.admit_graph(pre, context)
    return pre, post, seeds, actual, context


def run(values, binding=None):
    pre, post, seeds, actual, context = values
    return method.recover_graph(pre, post, binding=binding or method.input_binding(*values),
        seed_points=seeds, actual_points=actual, local_context=context)


class RejectedSeedContracts(unittest.TestCase):
    def test_rejected_expanded_axis_can_recover_from_real_seed_support_without_mutation(self):
        values = rejected()
        before = canonical_hash(values)
        self.assertEqual(len(values[1]["segments"]), 0)
        result = run(values)
        self.assertEqual(result["rejected_seed_axis"]["status"], "recovered")
        np.testing.assert_allclose(np.asarray(result["segments"])[:, :, 0], 319.75)
        self.assertTrue(result["axis_admission"]["accepted"])
        self.assertEqual(result["axis_admission"]["policy"], method.admission.POLICY)
        self.assertEqual(canonical_hash(values), before)

    def test_contradicted_seed_axis_stays_empty_without_inflating_quantization(self):
        result = run(rejected(seed_x=321.25))
        self.assertFalse(len(result["segments"]))
        self.assertIn(result["rejected_seed_axis"]["status"], ("seed_axis_abstained", "no_rgb_supported_seed_axis"))

    def test_already_admitted_full_stroke_or_unavailable_inputs_are_not_retryable(self):
        original = rejected()
        for issue in ("admitted", "full_stroke", "unavailable", "empty_pre"):
            values = copy.deepcopy(original)
            if issue == "admitted":
                values[1]["axis_admission"]["status"] = "admitted"
            elif issue == "full_stroke":
                values[0]["selected_source"] = "full_stroke"
            elif issue == "unavailable":
                values[1]["state"] = "error"
            else:
                values[0]["segments"] = []
            self.assertFalse(method.eligible(values[1], values[0]))
            with self.assertRaises(ValueError):
                run(values)

    def test_original_parent_and_rejection_must_be_exactly_paired_even_if_rebound(self):
        values = rejected()
        values[0]["segments"][0][1][1] += .1
        with self.assertRaisesRegex(ValueError, "reproduce"):
            run(values)

    def test_changed_camera_band_or_local_assignment_fails_frozen_binding(self):
        original = rejected()
        binding = method.input_binding(*original)
        for field in ("camera", "band", "assignments"):
            values = copy.deepcopy(original)
            if field == "camera":
                values[-1]["views"][0]["K_index"][0, 0] += .1
            elif field == "band":
                values[-1]["views"][0]["left"][0, 0] -= 1
            else:
                values[-1]["association"]["assignments"] = []
            with self.assertRaisesRegex(ValueError, "binding"):
                run(values, binding)

    def test_forged_actual_or_nonmember_seed_rejected_and_budget_errors_propagate(self):
        for index in (2, 3):
            values = list(copy.deepcopy(rejected()))
            values[index][0, 0] += .01
            with self.assertRaises(ValueError):
                run(values)
        with patch.object(method.cells, "clip_segments", side_effect=OverflowError("budget")):
            with self.assertRaisesRegex(OverflowError, "budget"):
                run(rejected())

    def test_finite_gap_is_not_bridged_by_recovery(self):
        values = list(rejected())
        seeds = np.array([[319.75, y, 1.] for y in (.5, .75, 1., 1.25, 3.75, 4., 4.25, 4.5)])
        values[2], values[3] = seeds, seeds.copy()
        old = values[0]["selected_readout"]
        old.update(actual_point_count=len(seeds), actual_points_sha256=canonical_hash(seeds))
        values[1] = method.admission.admit_graph(values[0], values[4])
        result = run(values)
        segments = np.asarray(result["segments"])
        self.assertEqual(len(segments), 2)
        self.assertGreater(segments[1, 0, 1]-segments[0, 1, 1], 1.)


if __name__ == "__main__":
    unittest.main()
