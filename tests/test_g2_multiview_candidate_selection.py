"""Candidate-independent consensus, Pareto veto and exact fallback contracts."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import multiview_candidate_selection as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def context():
    views, frames, members = [], [], []
    for index in range(5):
        name = "v" + str(index)
        left, right = np.full((5, 1), np.nan), np.full((5, 1), np.nan)
        left[1:4], right[1:4] = 4., 6.
        membership = np.zeros((5, 1, 1), bool)
        membership[1:4] = True
        observations = dict(pixel_convention=method.admission.POLICY["pixel_convention"], rows=[
            dict(y=y, status="observed", candidates=[dict(left_edge=dict(x=4.), right_edge=dict(x=6.),
                quantization_half_width_px=.5)]) for y in range(1, 4)])
        frames.append(dict(view_id=name, rgb_sha256="1" * 64, size_wh=[12, 5], observations=observations))
        views.append(dict(view_id=name, K_index=np.array([[1., 0., 5.], [0., 1., 0.], [0., 0., 1.]]),
            world_to_camera_cv=np.c_[np.eye(3), np.zeros(3)], size_wh=[12, 5], left=left, right=right))
        members.append(membership)
    return dict(views=views, raw_frames=frames, row_members=members, sha256="synthetic",
        association=dict(fallback_to_raw_union=False, assignments=[[[0] for _ in range(5)]],
            anchors=[dict(view_id=name, xy=[5., 2.], uncertainty_xy_px=[0., 0.], rgb_sha256="1" * 64)
                     for name in ("v0", "v1")]))


def fixture(ctx=None, original_x=.8, seed_x=0., legacy_choice="original", seed_interval=(.1, 9.9)):
    ctx = context() if ctx is None else ctx
    measured = method.admission.quantized_foreground_bands(ctx)

    def graph(x, interval):
        segments = np.array([[[x, interval[0], 1.], [x, interval[1], 1.]]])
        model = dict(centroid=[x, 0., 1.], direction=[0., 1., 0.], perpendicular_rmse=.01)
        selected = dict(graph=dict(model=model), rgb_cell_clip=dict(segments=segments.copy()))
        return dict(state="complete", segments=segments, voxel_size=1., origin=[0., 0., 0.], selected_readout=selected,
            axis_admission=dict(policy=method.admission.POLICY, accepted=True, status="admitted",
                band_audit=method.admission.axis_band_audit(model, measured), parent_segments_sha256=canonical_hash(segments),
                parent_selected_actual_readout=copy.deepcopy(selected)))

    original, seed = graph(original_x, (0., 10.)), graph(seed_x, seed_interval)
    pair = {}
    for name, value in (("original", original), ("seed", seed)):
        rank = method.margin.legacy.rank(value)
        pair[name] = dict(full_graph_sha256=canonical_hash(value), segments=copy.deepcopy(value["segments"]),
            prebridge_segments=copy.deepcopy(value["selected_readout"]["rgb_cell_clip"]["segments"]),
            model=copy.deepcopy(value["selected_readout"]["graph"]["model"]), rank=(rank[0], rank[1], 999., rank[2], rank[4]))
    legacy = copy.deepcopy(original if legacy_choice == "original" else seed)
    legacy["seed_axis_selection"] = dict(policy=copy.deepcopy(method.margin.legacy.POLICY), selected_candidate=legacy_choice)
    legacy["unrecognized_source_metadata"] = {"preserve": True}
    return original, pair, ctx, legacy


def select(args):
    return method.select_saved(*args, binding=method.input_binding(*args))


def extra_band(ctx, right_edge=9.):
    for view, frame in zip(ctx["views"], ctx["raw_frames"]):
        view["left"] = np.c_[view["left"], view["left"]]
        view["right"] = np.c_[view["right"], view["right"]]
        view["left"][1:4, 1], view["right"][1:4, 1] = right_edge - 2., right_edge
        for row in frame["observations"]["rows"]:
            row["status"] = "ambiguous"
            row["candidates"].append(dict(left_edge=dict(x=right_edge-2.), right_edge=dict(x=right_edge), quantization_half_width_px=.5))
    ctx["row_members"] = [np.tile(value, (1, 2, 2)) for value in ctx["row_members"]]


class MultiviewSelectionTests(unittest.TestCase):
    def test_five_view_dominance_switches_and_binds_unchanged_geometry(self):
        args = fixture()
        before = method.input_binding(*args)
        result = select(args)
        receipt = result["multiview_candidate_selection"]
        self.assertEqual(receipt["decision"]["selected_candidate"], "seed")
        self.assertEqual([v["consensus_rows"] for v in receipt["consensus_evidence"]["views"]], [3]*5)
        np.testing.assert_array_equal(result["segments"], args[1]["seed"]["segments"])
        self.assertEqual(before, method.input_binding(*args))
        self.assertEqual(receipt["fresh_fit_calls"], 0)

    def test_one_extra_view_disagrees_despite_anchor_improvement(self):
        ctx = context()
        ctx["views"][4]["left"][1:4], ctx["views"][4]["right"][1:4] = 5., 7.
        for row in ctx["raw_frames"][4]["observations"]["rows"]:
            row["candidates"][0]["left_edge"]["x"] = 5.
            row["candidates"][0]["right_edge"]["x"] = 7.
        args = fixture(ctx)
        result = select(args)
        receipt = result.pop("multiview_candidate_selection")
        self.assertIn("view_metric_regression:v4", receipt["decision"]["reasons"])
        self.assertEqual(canonical_hash(result), canonical_hash(args[3]))

    def test_missing_one_view_cannot_be_hidden_by_other_four(self):
        ctx = context()
        ctx["association"]["assignments"][0][4] = []
        result = select(fixture(ctx))["multiview_candidate_selection"]
        self.assertEqual(result["consensus_evidence"]["views"][4]["consensus_rows"], 0)
        self.assertFalse(result["decision"]["switched"])

    def test_ambiguous_disjoint_bands_are_not_chosen_per_candidate(self):
        ctx = context()
        extra_band(ctx)
        for assignment in ctx["association"]["assignments"]:
            assignment[:] = [[0, 1] for _ in range(5)]
        result = select(fixture(ctx))["multiview_candidate_selection"]
        self.assertTrue(all(view["consensus_rows"] == 0 and view["ambiguous_rows"] == 3
                            for view in result["consensus_evidence"]["views"]))
        self.assertFalse(result["decision"]["switched"])

    def test_every_assignment_must_agree_and_identical_duplicates_count_once(self):
        ctx = context()
        extra_band(ctx)
        for members in ctx["row_members"]:
            members[:, 0, 1] = False
            members[:, 1, 0] = False
        ctx["association"]["assignments"] = [[[0] for _ in range(5)], [[1] for _ in range(5)]]
        self.assertEqual(len(method.consensus_bands(ctx)["bands"]), 0)
        duplicate = context()
        extra_band(duplicate, right_edge=6.)
        self.assertEqual(len(method.consensus_bands(duplicate)["bands"]), 15)

    def test_unresolved_extra_view_retains_legacy(self):
        ctx = context()
        ctx["views"][4]["world_to_camera_cv"] = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.]])
        result = select(fixture(ctx))["multiview_candidate_selection"]
        self.assertTrue(result["candidate_view_metrics"]["original"]["v4"]["unresolved"])
        self.assertFalse(result["decision"]["switched"])

    def test_finite_guard_and_raw_leading_rank_remain_vetoes(self):
        args = fixture(seed_interval=(4., 6.))
        result = select(args)
        receipt = result.pop("multiview_candidate_selection")
        self.assertIn("existing_finite_guard_failed", receipt["decision"]["reasons"])
        self.assertEqual(canonical_hash(result), canonical_hash(args[3]))
        available = select(fixture())["multiview_candidate_selection"]["candidate_view_metrics"]
        note = method.decision(available, "original", {"v0", "v1"}, {"original": (0., 0.), "seed": (.1, 0.)}, True)
        self.assertIn("original_anchor_raw_leading_rank_worse", note["reasons"])

    def test_strict_nonanchor_gain_required_and_tie_retains_legacy_seed(self):
        args = fixture(original_x=0., seed_x=0., legacy_choice="seed", seed_interval=(0., 10.))
        result = select(args)
        receipt = result.pop("multiview_candidate_selection")
        self.assertEqual(receipt["decision"]["selected_candidate"], "seed")
        self.assertIn("no_strict_nonanchor_view_improvement", receipt["decision"]["reasons"])
        self.assertEqual(canonical_hash(result), canonical_hash(args[3]))

    def test_challenger_can_be_original_not_only_seed(self):
        receipt = select(fixture(original_x=0., seed_x=.8, legacy_choice="seed"))["multiview_candidate_selection"]
        self.assertTrue(receipt["decision"]["switched"])
        self.assertEqual(receipt["decision"]["selected_candidate"], "original")

    def test_contradiction_count_is_not_averaged_away(self):
        metrics = select(fixture())["multiview_candidate_selection"]["candidate_view_metrics"]
        metrics["seed"]["v4"]["contradicted_rows"] = 1
        note = method.decision(metrics, "original", {"v0", "v1"}, {"original": (0., 0.), "seed": (0., 0.)}, True)
        self.assertIn("view_metric_regression:v4", note["reasons"])

    def test_bad_binding_quantization_membership_or_raw_band_raises(self):
        args = fixture()
        binding = method.input_binding(*args)
        binding["candidate_pair_sha256"] = "changed"
        with self.assertRaises(ValueError):
            method.select_saved(*args, binding=binding)
        for change in (lambda c: c["association"]["assignments"][0].__setitem__(4, [999]),
                       lambda c: c["raw_frames"][0]["observations"]["rows"][0]["candidates"][0].update(quantization_half_width_px=1.),
                       lambda c: c["views"][2]["left"].__setitem__((1, 0), 3.)):
            ctx = context()
            change(ctx)
            with self.assertRaises(ValueError):
                method.consensus_bands(ctx)


if __name__ == "__main__":
    unittest.main()
