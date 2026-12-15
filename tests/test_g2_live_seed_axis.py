"""Live composition contracts with real clipping, fitting and admission."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import live_seed_axis as live  # noqa: E402
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_seed_anchored_axis import bound_parent  # noqa: E402


def fixture(seed_x=319.75, parent_x=320.75, source="fixed_seed_expansion"):
    graph, seeds, actual, context = bound_parent(seed_x, source)
    view = copy.deepcopy(context["views"][0])
    view["view_id"] = "2"
    context["views"].append(view)
    frame = copy.deepcopy(context["raw_frames"][0])
    frame.update(view_id="2", rgb_sha256="2" * 64)
    context["raw_frames"].append(frame)
    context["row_members"] = [np.ones((6, 1, 1), bool) for _ in range(3)]
    context["association"]["assignments"] = [((0,), (0,), (0,))]
    context["sha256"] = canonical_hash(context["association"])
    graph["chain_context_sha256"] = context["sha256"]
    graph["segments"] = [[[parent_x, .5, 1.], [parent_x, 4.5, 1.]]]
    readout = graph["selected_readout"]
    readout["graph"]["model"].update(centroid=[parent_x, 0., 1.], perpendicular_rmse=.01)
    readout["rgb_cell_clip"] = dict(segments=copy.deepcopy(graph["segments"]))
    graph = admission.admit_graph(graph, context)
    return graph, seeds, actual, context


def run_fixture(values, binding=None):
    graph, seeds, actual, context = values
    if binding is None:
        binding = live.input_binding(*values)
    return live.refine_graph(graph, binding=binding, seed_points=seeds,
        actual_points=actual, local_context=context)


class LiveSeedAxisContracts(unittest.TestCase):
    def test_real_three_stage_composition_selects_better_marked_axis_without_input_mutation(self):
        values = fixture()
        before = canonical_hash(values)
        result = run_fixture(values)
        self.assertEqual(result["seed_axis_selection"]["selected_candidate"], "seed")
        np.testing.assert_allclose(np.asarray(result["segments"])[:, :, 0], 319.75)
        receipt = result["live_seed_axis"]
        for field in ("seed_axis_fit_calls", "rgb_clip_calls", "admission_calls", "bridge_calls", "selection_calls"):
            self.assertEqual(receipt[field], 1)
        self.assertFalse(receipt["cached_seed_candidates"])
        self.assertEqual(canonical_hash(values), before)

    def test_better_original_is_retained_after_seed_is_actually_computed(self):
        values = fixture(seed_x=320.75, parent_x=319.5)
        result = run_fixture(values)
        self.assertEqual(result["seed_axis_selection"]["status"], "original_selected")
        self.assertEqual(result["live_seed_axis"]["seed_axis_fit_calls"], 1)
        np.testing.assert_array_equal(result["segments"], values[0]["segments"])

    def test_failed_seed_admission_is_a_normal_abstention_not_execution_failure(self):
        values = fixture(seed_x=321.25, parent_x=319.5)
        result = run_fixture(values)
        self.assertEqual(result["seed_axis_selection"]["status"], "original_retained_seed_unavailable")
        self.assertEqual(result["live_seed_axis"]["seed_status"], "refit_abstained")
        np.testing.assert_array_equal(result["segments"], values[0]["segments"])

    def test_passthrough_never_fits_and_failed_parent_cannot_report_success(self):
        graphs = [fixture(source="full_stroke")[0], dict(state="complete", segments=[], components=0)]
        with patch.object(live.anchored, "anchored_axis", side_effect=AssertionError("unexpected fit")):
            for graph in graphs:
                result = live.refine_graph(graph, binding=live.input_binding(graph))
                self.assertEqual(result["live_seed_axis"]["seed_axis_fit_calls"], 0)
                np.testing.assert_array_equal(result["segments"], graph["segments"])
            error = dict(state="error", segments=[], reason="upstream_failure")
            with self.assertRaises(ValueError):
                live.refine_graph(error, binding=live.input_binding(error))

    def test_changed_input_binding_rejects_before_any_fit_including_camera_and_assignments(self):
        original = fixture()
        binding = live.input_binding(*original)
        for problem in ("parent", "seeds", "actual", "camera", "assignments"):
            values = copy.deepcopy(original)
            if problem == "parent":
                values[0]["segments"][0][0][0] += .01
            elif problem in ("seeds", "actual"):
                values[1 if problem == "seeds" else 2][0, 0] += .01
            elif problem == "camera":
                values[3]["views"][0]["K_index"][0, 0] += .01
            else:
                values[3]["association"]["assignments"] = []
            with self.subTest(problem=problem), patch.object(live.anchored, "anchored_axis",
                    side_effect=AssertionError("must reject before fit")), self.assertRaises(ValueError):
                run_fixture(values, binding)

    def test_rebound_invalid_seed_membership_and_missing_inputs_still_reject(self):
        values = list(fixture())
        values[1] = values[1].copy()
        values[1][0, 0] += .001
        with self.assertRaises(ValueError):
            run_fixture(values)
        graph = fixture()[0]
        with self.assertRaises(ValueError):
            live.refine_graph(graph, binding=live.input_binding(graph))

    def test_clip_budget_failure_propagates_instead_of_silently_returning_original(self):
        with patch.object(live.anchored.cells, "clip_segments", side_effect=OverflowError("budget")):
            with self.assertRaisesRegex(OverflowError, "budget"):
                run_fixture(fixture())

    def test_absent_band_nan_slots_are_bound_without_becoming_measured_support(self):
        values = fixture()
        values[3]["views"][2]["left"][0, 0] = np.nan
        values[3]["views"][2]["right"][0, 0] = np.nan
        binding = live.input_binding(*values)
        self.assertEqual(len(binding["local_context_content_sha256"]), 64)
        values[3]["views"][2]["left"][0, 0] = 318.5
        with self.assertRaises(ValueError):
            run_fixture(values, binding)


if __name__ == "__main__":
    unittest.main()
