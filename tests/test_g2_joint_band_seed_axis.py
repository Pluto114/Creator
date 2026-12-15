"""Six new seed-role and two-mapping mechanisms; synthetic evidence only."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import joint_band_seed_axis as joint  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def fixture(*, midpoint=22., seed_x=0., voxel=1., tilt=0.):
    seeds = np.c_[np.full(9, seed_x), np.arange(-4., 5.), np.ones(9)]
    segments = np.asarray([[[0., -3., 1.], [0., -1., 1.]], [[0., 1., 1.], [0., 3., 1.]]])
    graph = dict(state="complete", segments=segments, components=2, voxel_size=voxel,
        origin=[0., 0., 0.], selected_candidate=0, selected_source="fixed_seed_expansion")
    bind_actual(graph, seeds)
    intrinsic = np.asarray([[10., 0., 20.], [0., 10., 50.], [0., 0., 1.]])
    extrinsics = [np.c_[np.eye(3), np.zeros(3)],
        np.asarray([[0., 0., 1., -1.], [0., 1., 0., 0.], [-1., 0., 0., 2.]])]
    bands = []
    for index, extrinsic in enumerate(extrinsics):
        for row in (30, 50, 70):
            mid = midpoint + tilt * (row-50) if index == 0 else 20.
            bands.append(dict(view_id=f"v{index}", row=row, left=mid-3., right=mid+3.,
                quantization_half_width_px=.5, projection=intrinsic @ extrinsic))
    return graph, seeds, bands


def bind_actual(graph, actual):
    graph["selected_readout"] = dict(source="fixed_seed_expansion",
        actual_point_count=len(actual), actual_points_sha256=canonical_hash(actual))


def run(graph, seeds, actual, bands):
    binding = joint.input_binding(graph, {}, seeds, actual, [])
    with patch.object(joint.admission, "quantized_foreground_bands", return_value=bands):
        return joint.refine_graph(graph, binding=binding, context={}, seed_points=seeds,
                                  actual_points=actual, native_segments=[])


class JointBandSeedAxisTests(unittest.TestCase):
    def test_seed_subset_original_source_and_input_binding_are_checked_without_order_assumption(self):
        graph, seeds, bands = fixture()
        original = run(graph, seeds, seeds, bands)
        permuted = np.repeat(seeds[::-1], 2, axis=0)
        reordered = run(graph, permuted, seeds, bands)
        self.assertEqual(original["joint_band_seed_axis"]["candidate_model"],
                         reordered["joint_band_seed_axis"]["candidate_model"])
        self.assertNotEqual(original["joint_band_seed_axis"]["input_binding"]["seed_points_sha256"],
                            reordered["joint_band_seed_axis"]["input_binding"]["seed_points_sha256"])
        changed = seeds.copy()
        changed[0, 0] = 100.
        with self.assertRaisesRegex(ValueError, "contained in selected actual"):
            run(graph, changed, seeds, bands)
        binding = joint.input_binding(graph, {}, seeds, seeds, [])
        with self.assertRaisesRegex(ValueError, "binding differs"):
            joint.refine_graph(graph, binding=binding, context={}, seed_points=changed,
                               actual_points=seeds, native_segments=[])
        graph["selected_readout"]["source"] = "full_stroke"
        with self.assertRaisesRegex(ValueError, "fixed-seed-expansion"):
            run(graph, seeds, seeds, bands)
        bind_actual(graph, seeds)
        graph["selected_readout"]["actual_points_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "selected original support"):
            run(graph, seeds, seeds, bands)

    def test_expanded_actual_contamination_never_rotates_or_translates_the_seed_fit(self):
        graph, seeds, bands = fixture(tilt=.03)
        first = run(graph, seeds, seeds, bands)
        pollution = np.c_[np.linspace(2., 7., 25), np.linspace(-20., 20., 25), np.full(25, 4.)]
        actual = np.r_[seeds, pollution]
        bind_actual(graph, actual)
        second = run(graph, seeds, actual, bands)
        for field in ("before_loss", "after_loss", "candidate_model"):
            self.assertEqual(first["joint_band_seed_axis"][field], second["joint_band_seed_axis"][field])
        self.assertGreater(first["joint_band_seed_axis"]["after_loss"]["seed_voxel_mse"], 0.)
        self.assertLess(first["joint_band_seed_axis"]["after_loss"]["objective"],
                        first["joint_band_seed_axis"]["before_loss"]["objective"])
        self.assertFalse(second["joint_band_seed_axis"]["seed_support"]["expanded_actual_points_in_fit"])
        for name in joint.VARIANTS:
            np.testing.assert_array_equal(first["variants"][name]["segments"], second["variants"][name]["segments"])

    def test_rigid_mapping_preserves_lengths_gaps_and_parent_identity_while_projection_contracts(self):
        graph, _, _ = fixture()
        original = graph["segments"]
        center, direction, _ = joint.previous._parameterization(original)
        new_direction = np.asarray([.2, 1., 0.])
        new_direction /= np.linalg.norm(new_direction)
        model = dict(centroid=center + [.1, 0., 0.], direction=new_direction)
        rigid, rigid_note = joint._map_rigid_endpoints(original, model, center, direction, 1.)
        projected, projected_note = joint.previous._map_endpoints(original, model, direction, 1.)
        self.assertTrue(rigid_note["passed"] and projected_note["passed"])
        before = np.linalg.norm(original[:, 1] - original[:, 0], axis=1)
        np.testing.assert_allclose(np.linalg.norm(rigid[:, 1] - rigid[:, 0], axis=1), before, rtol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(projected[:, 1] - projected[:, 0], axis=1),
                                   before * abs(direction @ new_direction), rtol=1e-14)
        gap = np.linalg.norm(original[1, 0] - original[0, 1])
        self.assertAlmostEqual(np.linalg.norm(rigid[1, 0] - rigid[0, 1]), gap)
        self.assertAlmostEqual(np.linalg.norm(projected[1, 0] - projected[0, 1]), gap * abs(direction @ new_direction))
        self.assertEqual([row["parent_segment_index"] for row in rigid_note["parent_endpoint_mapping"]], [0, 1])
        reversed_parent = original.copy()
        reversed_parent[1] = reversed_parent[1, ::-1]
        reversed_rigid, _ = joint._map_rigid_endpoints(reversed_parent, model, center, direction, 1.)
        np.testing.assert_array_equal(reversed_rigid[1], rigid[1, ::-1])

    def test_two_predeclared_variants_share_exactly_one_new_fit_and_bound_receipt(self):
        graph, seeds, bands = fixture(tilt=.03)
        with patch.object(joint, "least_squares", wraps=joint.least_squares) as solver:
            result = run(graph, seeds, seeds, bands)
        self.assertEqual(solver.call_count, 1)
        shared = result["joint_band_seed_axis"]
        self.assertEqual(shared["fresh_fit_calls"], 1)
        self.assertEqual(shared["status"], "candidate_fitted")
        self.assertEqual(tuple(result["variants"]), joint.VARIANTS)
        for name, variant in result["variants"].items():
            note = variant["joint_band_seed_axis"]
            self.assertEqual(note["status"], "candidate_accepted")
            self.assertEqual(note["shared_fit_receipt_sha256"], canonical_hash(shared))
            self.assertEqual(note["output_segments_sha256"], canonical_hash(variant["segments"]))
            self.assertEqual(variant["model"], shared["candidate_model"])
            self.assertEqual(variant["components"], graph["components"])
            self.assertEqual(shared["output_segments_sha256"][name], note["output_segments_sha256"])
        self.assertFalse(np.array_equal(result["variants"]["seed_projected"]["segments"],
                                        result["variants"]["seed_rigid"]["segments"]))

    def test_guard_failures_and_solver_failures_preserve_both_original_variants(self):
        graph, seeds, bands = fixture(midpoint=40., seed_x=2., voxel=.1)
        result = run(graph, seeds, seeds, bands)
        for variant in result["variants"].values():
            self.assertEqual(variant["joint_band_seed_axis"]["status"], "guard_rejected")
            self.assertIn("endpoint_displacement_exceeds_one_voxel",
                          variant["joint_band_seed_axis"]["finite_guard"]["reasons"])
            np.testing.assert_array_equal(variant["segments"], graph["segments"])
        graph, seeds, bands = fixture()
        with patch.object(joint, "least_squares", side_effect=RuntimeError("synthetic solver failure")):
            failed = run(graph, seeds, seeds, bands)
        self.assertEqual(failed["joint_band_seed_axis"]["fresh_fit_calls"], 1)
        for variant in failed["variants"].values():
            self.assertEqual(variant["joint_band_seed_axis"]["status"], "optimization_failed")
            np.testing.assert_array_equal(variant["segments"], graph["segments"])
        horizontal = copy.deepcopy(bands)
        horizontal[0]["projection"] = np.asarray([[0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]])
        unresolved = run(graph, seeds, seeds, horizontal)
        self.assertEqual(unresolved["joint_band_seed_axis"]["reason"], "parent_projection_unresolved")
        self.assertEqual(unresolved["joint_band_seed_axis"]["fresh_fit_calls"], 0)

    def test_missing_seed_actual_insufficient_seed_and_degenerate_parent_do_not_create_fit(self):
        graph, seeds, bands = fixture()
        for seed_input, actual_input, reason in (
                (None, seeds, "seed_or_actual_points_unavailable"),
                (seeds, None, "seed_or_actual_points_unavailable"),
                (seeds[:2], seeds, "insufficient_original_seed_voxels")):
            with patch.object(joint, "least_squares") as solver:
                result = run(graph, seed_input, actual_input, bands)
            self.assertEqual(solver.call_count, 0)
            self.assertEqual(result["joint_band_seed_axis"]["reason"], reason)
            for variant in result["variants"].values():
                self.assertEqual(variant["joint_band_seed_axis"]["status"], "not_applicable")
                np.testing.assert_array_equal(variant["segments"], graph["segments"])
        graph["segments"][0, 1] = graph["segments"][0, 0]
        with self.assertRaisesRegex(ValueError, "Nondegenerate"):
            run(graph, seeds, seeds, bands)


if __name__ == "__main__":
    unittest.main()
