"""Six multiview-fitting mechanisms using small synthetic five-view contexts."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import joint_multiview_seed_axis as joint  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def fixture(*, marked_center=22., extra_center=24., seed_x=0., voxel=1.):
    seeds = np.c_[np.full(9, seed_x), np.arange(-4., 5.), np.ones(9)]
    segments = np.asarray([[[0., -3., 1.], [0., -1., 1.]], [[0., 1., 1.], [0., 3., 1.]]])
    graph = dict(state="complete", segments=segments, components=2, voxel_size=voxel,
        origin=[0., 0., 0.], selected_candidate=0, selected_source="fixed_seed_expansion",
        selected_readout=dict(source="fixed_seed_expansion", actual_point_count=len(seeds),
                              actual_points_sha256=canonical_hash(seeds)))
    intrinsic = np.asarray([[10., 0., 20.], [0., 10., 50.], [0., 0., 1.]])
    extrinsics = [np.c_[np.eye(3), np.zeros(3)],
        np.asarray([[0., 0., 1., -1.], [0., 1., 0., 0.], [-1., 0., 0., 2.]])]
    views, frames, memberships, anchors = [], [], [], []
    for index in range(5):
        view_id, sha = f"v{index}", str(index) * 64
        left, right = np.full((100, 2), np.nan), np.full((100, 2), np.nan)
        members = np.zeros((100, 2, 1), bool)
        mid = 20. if index % 2 else marked_center if index == 0 else extra_center
        rows = []
        for y in (30, 50, 70):
            left[y, 0], right[y, 0] = mid-3., mid+3.
            members[y, 0, 0] = True
            rows.append(dict(y=y, status="observed", candidates=[dict(
                left_edge=dict(x=mid-3.), right_edge=dict(x=mid+3.), quantization_half_width_px=.5)]))
            if index < 2:
                anchors.append(dict(view_id=view_id, rgb_sha256=sha,
                    xy=[mid, y], uncertainty_xy_px=[0., 0.]))
        views.append(dict(view_id=view_id, K_index=intrinsic.copy(),
            world_to_camera_cv=extrinsics[index % 2].copy(), left=left, right=right, size_wh=[100, 100]))
        frames.append(dict(view_id=view_id, rgb_sha256=sha, size_wh=[100, 100],
            observations=dict(pixel_convention=joint.admission.POLICY["pixel_convention"], rows=rows)))
        memberships.append(members)
    context = dict(views=views, raw_frames=frames, row_members=memberships,
        association=dict(anchors=anchors, fallback_to_raw_union=False, assignments=[[[0] for _ in range(5)]]))
    return graph, seeds, context


def run(graph, seeds, context):
    return joint.refine_graph(graph, binding=joint.input_binding(graph, context, seeds, seeds, []),
        context=context, seed_points=seeds, actual_points=seeds, native_segments=[])


def extra_pair(context, view_index, row_index, left, right, *, first_member=True):
    row = context["raw_frames"][view_index]["observations"]["rows"][row_index]
    row["status"] = "ambiguous"
    row["candidates"].append(dict(left_edge=dict(x=left), right_edge=dict(x=right), quantization_half_width_px=.5))
    y = row["y"]
    context["views"][view_index]["left"][y, 1] = left
    context["views"][view_index]["right"][y, 1] = right
    context["row_members"][view_index][y, 0, 0] = first_member
    context["row_members"][view_index][y, 1, 0] = True


class JointMultiviewSeedAxisTests(unittest.TestCase):
    def test_nonmarked_consensus_changes_the_new_fit_directly_and_rigid_mapping_keeps_intervals(self):
        graph, seeds, context = fixture()
        with patch.object(joint, "least_squares", wraps=joint.least_squares) as solver:
            result = run(graph, seeds, context)
        self.assertEqual(solver.call_count, 1)
        note = result["joint_multiview_seed_axis"]
        self.assertEqual(note["status"], "candidate_accepted")
        self.assertEqual(note["band_evidence"]["added_nonmarked_view_ids"], ["v2", "v3", "v4"])
        self.assertEqual(note["band_evidence"]["fit_band_count"], 15)
        self.assertEqual(note["quantized_guard"]["scope"], "original_marked_bands_only")
        self.assertFalse(note["policy"]["extra_view_pareto_or_postfit_admission"])
        self.assertLess(note["after_loss"]["objective"], note["before_loss"]["objective"])
        _, _, different_extra_evidence = fixture(extra_center=20.)
        other = run(graph, seeds, different_extra_evidence)
        self.assertGreater(result["model"]["centroid"][0], other["model"]["centroid"][0])
        np.testing.assert_allclose(np.linalg.norm(result["segments"][:, 1] - result["segments"][:, 0], axis=1),
            np.linalg.norm(graph["segments"][:, 1] - graph["segments"][:, 0], axis=1), rtol=1e-14)
        self.assertEqual(result["components"], 2)
        self.assertAlmostEqual(np.linalg.norm(result["segments"][1, 0] - result["segments"][0, 1]), 2.)

    def test_duplicate_raw_bands_and_marks_do_not_reweight_and_each_view_has_equal_mass(self):
        graph, seeds, context = fixture()
        _, original_bands, evidence = joint.fixed_multiview_bands(context)
        repeated = copy.deepcopy(context)
        repeated["association"]["anchors"] += copy.deepcopy(repeated["association"]["anchors"])
        row = repeated["raw_frames"][2]["observations"]["rows"][0]
        pair = row["candidates"][0]
        extra_pair(repeated, 2, 0, pair["left_edge"]["x"], pair["right_edge"]["x"])
        _, repeated_bands, repeated_evidence = joint.fixed_multiview_bands(repeated)
        self.assertEqual(evidence["fit_band_count"], repeated_evidence["fit_band_count"])
        self.assertEqual([joint._identity(band) for band in original_bands],
                         [joint._identity(band) for band in repeated_bands])
        model = dict(centroid=np.asarray([0., 0., 1.]), direction=np.asarray([0., 1., 0.]))
        base = joint.previous._loss(joint.numeric._residuals(model, original_bands, seeds, 1.), len(original_bands))
        one_view_band = next(band for band in original_bands if band["view_id"] == "v2")
        more_rows = original_bands + [dict(one_view_band, row=y) for y in (35, 40, 45, 55, 60, 65)]
        more = joint.previous._loss(joint.numeric._residuals(model, more_rows, seeds, 1.), len(more_rows))
        self.assertAlmostEqual(base["objective"], more["objective"])
        duplicate = joint.previous._loss(joint.numeric._residuals(model, repeated_bands, seeds, 1.), len(repeated_bands))
        self.assertEqual(base, duplicate)
        self.assertEqual(graph["segments"].shape, (2, 2, 3))

    def test_conflicting_marked_consensus_row_excludes_only_the_added_identity(self):
        _, _, context = fixture()
        extra_pair(context, 0, 0, 34., 40., first_member=False)
        marked, fit_bands, evidence = joint.fixed_multiview_bands(context)
        conflicts = evidence["excluded_marked_consensus_conflicts"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual((conflicts[0]["view_id"], conflicts[0]["row"]), ("v0", 30))
        self.assertEqual(conflicts[0]["excluded_consensus_identity"], (34., 40., .5))
        marked_ids, fit_ids = set(map(joint._identity, marked)), set(map(joint._identity, fit_bands))
        self.assertTrue(marked_ids <= fit_ids)
        self.assertIn(("v0", 30, 19., 25., .5), fit_ids)
        self.assertNotIn(("v0", 30, 34., 40., .5), fit_ids)
        self.assertEqual(evidence["added_nonmarked_view_ids"], ["v2", "v3", "v4"])

    def test_missing_unknown_absent_and_ambiguous_extra_rows_add_no_negative_evidence(self):
        graph, seeds, context = fixture()
        for index, row in enumerate(context["raw_frames"][2]["observations"]["rows"]):
            row["status"] = "absent" if index == 1 else "unknown"
            row["candidates"] = []
        context["row_members"][3][:] = False
        for row_index in range(3):
            extra_pair(context, 4, row_index, 40., 46.)
        with patch.object(joint, "least_squares") as solver:
            result = run(graph, seeds, context)
        self.assertEqual(solver.call_count, 0)
        note = result["joint_multiview_seed_axis"]
        self.assertEqual(note["status"], "not_applicable")
        self.assertEqual(note["reason"], "no_added_consensus_band_in_nonmarked_view")
        self.assertEqual(note["band_evidence"]["fit_band_count"], 6)
        self.assertEqual(note["fresh_fit_calls"], 0)
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        inventories = {view["view_id"]: view["state_counts"] for view in note["band_evidence"]["consensus_inventory"]}
        self.assertEqual(inventories["v2"]["unknown"], 2)
        self.assertEqual(inventories["v3"]["missing_assignment_support"], 3)
        self.assertEqual(inventories["v4"]["ambiguous_band_identity"], 3)

    def test_fixed_five_view_context_input_binding_and_seed_subset_are_enforced(self):
        graph, seeds, context = fixture()
        binding = joint.input_binding(graph, context, seeds, seeds, [])
        changed = copy.deepcopy(context)
        changed["row_members"][2][30, 0, 0] = False
        with self.assertRaisesRegex(ValueError, "binding differs"):
            joint.refine_graph(graph, binding=binding, context=changed, seed_points=seeds,
                actual_points=seeds, native_segments=[])
        changed = copy.deepcopy(context)
        changed["views"].pop()
        changed["raw_frames"].pop()
        changed["row_members"].pop()
        changed["association"]["assignments"][0].pop()
        with self.assertRaisesRegex(ValueError, "Five ordered distinct"):
            run(graph, seeds, changed)
        invalid_seed = seeds.copy()
        invalid_seed[0, 0] = 2.
        with self.assertRaisesRegex(ValueError, "contained in selected actual"):
            joint.refine_graph(graph, binding=joint.input_binding(graph, context, invalid_seed, seeds, []),
                context=context, seed_points=invalid_seed, actual_points=seeds, native_segments=[])
        missing = joint.refine_graph(graph, binding=joint.input_binding(graph, context, None, seeds, []),
            context=context, seed_points=None, actual_points=seeds, native_segments=[])
        self.assertEqual(missing["joint_multiview_seed_axis"]["reason"], "seed_or_actual_points_unavailable")

    def test_original_guards_and_numerical_failures_remain_explicit(self):
        graph, seeds, context = fixture(marked_center=25., extra_center=25., seed_x=.5, voxel=.01)
        result = run(graph, seeds, context)
        note = result["joint_multiview_seed_axis"]
        self.assertEqual(note["status"], "guard_rejected")
        self.assertIn("endpoint_displacement_exceeds_one_voxel", note["finite_guard"]["reasons"])
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        graph, seeds, context = fixture()
        with patch.object(joint, "least_squares", side_effect=RuntimeError("synthetic solver failure")):
            failed = run(graph, seeds, context)
        self.assertEqual(failed["joint_multiview_seed_axis"]["status"], "optimization_failed")
        self.assertEqual(failed["joint_multiview_seed_axis"]["fresh_fit_calls"], 1)
        np.testing.assert_array_equal(failed["segments"], graph["segments"])
        context["views"][2]["world_to_camera_cv"] = np.asarray(
            [[0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]])
        unresolved = run(graph, seeds, context)
        self.assertEqual(unresolved["joint_multiview_seed_axis"]["reason"], "parent_fit_band_projection_unresolved")
        self.assertEqual(unresolved["joint_multiview_seed_axis"]["fresh_fit_calls"], 0)


if __name__ == "__main__":
    unittest.main()
