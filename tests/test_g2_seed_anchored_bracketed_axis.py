"""Restore the original RGB-hole rule without changing the selected seed axis."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval import seed_anchored_axis as prior  # noqa: E402
from creator_eval import seed_anchored_bracketed_axis as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def segments(intervals):
    return np.asarray([[[0., a, 0.], [0., b, 0.]] for a, b in intervals])


def source(clipped=((0., 1.), (1.125, 2.)), occupied=((0., 2.),)):
    current = segments(clipped)
    candidate = dict(model=dict(centroid=[0., 0., 0.], direction=[0., 1., 0.]), segments=segments(occupied))
    selected = dict(graph=candidate, source="fixed_seed_expansion")
    return dict(state="complete", segments=current, components=len(current), voxel_size=.25,
        axis_refitted=False, bridged_gap_count=999, bridged_length_m=999.,
        selected_readout=selected, selected_candidate=0, native_segments=[],
        seed_axis=dict(policy=prior.POLICY, status="refit_admitted", seed_axis_fit_calls=1,
                       candidate_graph=copy.deepcopy(candidate)),
        axis_admission=dict(policy=admission.POLICY, status="admitted", accepted=True,
            parent_segments_sha256=canonical_hash(current), parent_segment_count=len(current),
            parent_selected_actual_readout=copy.deepcopy(selected), band_audit=[dict(state="supported")]))


class BracketedSeedAxisContracts(unittest.TestCase):
    def test_original_internal_rgb_hole_and_closed_limit(self):
        for gap in (.125, .25):
            result = method.restore_graph(source(clipped=((0., 1.), (1.+gap, 2.))))
            np.testing.assert_array_equal(result["segments"], segments(((0., 2.),)))
            self.assertEqual(result["bridged_gap_count"], 1)
            self.assertEqual(result["bridged_length_m"], gap)

    def test_positive_3d_gap_is_never_bridged_even_below_one_voxel(self):
        graph = source(occupied=((0., 1.), (1.125, 2.)))
        result = method.restore_graph(graph)
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        self.assertEqual(result["bridged_gap_count"], 0)

    def test_long_rgb_hole_and_outer_endpoints_remain(self):
        graph = source(clipped=((.125, .75), (1.125, 1.875)))
        result = method.restore_graph(graph)
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        self.assertEqual(result["bridged_gap_count"], 0)

    def test_binding_corruption_or_off_axis_geometry_is_rejected(self):
        for case in ("policy", "hash", "model", "occupancy", "acceptance"):
            graph = source()
            if case == "policy":
                graph["seed_axis"]["policy"] = {}
            elif case == "hash":
                graph["axis_admission"]["parent_segments_sha256"] = "wrong"
            elif case == "model":
                graph["selected_readout"]["graph"]["model"]["centroid"][0] = 1.
            elif case == "occupancy":
                graph["seed_axis"]["candidate_graph"]["segments"][0, 0, 0] = 1.
            else:
                graph["axis_admission"]["accepted"] = False
            with self.subTest(case=case), self.assertRaises(ValueError):
                method.restore_graph(graph)

    def test_bypasses_and_empty_refit_preserve_geometry(self):
        for status in ("full_stroke_passthrough", "parent_empty", "refit_abstained", "empty_refit"):
            graph = source()
            graph["seed_axis"].update(status=status, seed_axis_fit_calls=int(status in ("refit_abstained", "empty_refit")))
            if status != "full_stroke_passthrough":
                graph.update(segments=[], components=0)
            result = method.restore_graph(graph)
            self.assertEqual(canonical_hash(result["segments"]), canonical_hash(graph["segments"]))
            self.assertEqual(result["seed_axis_bracketed"]["bridge_calls"], 0)

    def test_rebind_receipt_correct_metadata_preserve_model_and_source(self):
        graph = source()
        original = canonical_hash(graph)
        result = method.restore_graph(graph)
        self.assertEqual(canonical_hash(graph), original)
        self.assertEqual(canonical_hash(result["selected_readout"]), canonical_hash(graph["selected_readout"]))
        self.assertEqual(result["axis_admission"]["band_audit"], graph["axis_admission"]["band_audit"])
        self.assertEqual(result["axis_admission"]["parent_segments_sha256"], canonical_hash(result["segments"]))
        self.assertEqual(result["axis_admission"]["parent_segment_count"], 1)
        self.assertTrue(result["axis_refitted"])
        self.assertEqual(result["previous_rgb_clipped_components"], 2)
        self.assertEqual(result["seed_axis_bracketed"]["new_axis_fits"], 0)
        self.assertEqual(result["seed_axis_bracketed"]["new_admission_calls"], 0)


if __name__ == "__main__":
    unittest.main()
