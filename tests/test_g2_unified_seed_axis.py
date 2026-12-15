"""Branch identity and failure contracts for the unified normal-input entry."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import unified_seed_axis as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_live_seed_axis import fixture  # noqa: E402
from test_g2_rejected_seed_axis import rejected  # noqa: E402


def admitted(source="fixed_seed_expansion"):
    graph, seeds, actual, context = fixture()
    pre = copy.deepcopy(graph)
    pre.pop("axis_admission")
    pre["selected_source"] = pre["selected_readout"]["source"] = source
    graph = method.admission.admit_graph(pre, context)
    return graph, pre, seeds, actual, context


def rejected_values():
    pre, graph, seeds, actual, context = rejected()
    return graph, pre, seeds, actual, context


def compute(values, binding=None):
    graph, pre, seeds, actual, context = values
    return method.refine_graph(graph, binding=binding or method.input_binding(*values),
        pre_admission_graph=pre, seed_points=seeds, actual_points=actual, local_context=context)


class UnifiedSeedContracts(unittest.TestCase):
    def test_admitted_route_exact_child_graph_and_no_input_mutation(self):
        values = admitted()
        graph, pre, *support = values
        before = canonical_hash(values)
        expected = method.live.refine_graph(graph, binding=method.live.input_binding(graph, *support),
            seed_points=support[0], actual_points=support[1], local_context=support[2])
        with patch.object(method.rejected, "recover_graph", side_effect=AssertionError("wrong branch")):
            result = compute(values)
        self.assertEqual(method.route(graph, pre), "admitted_seed")
        self.assertEqual(canonical_hash(result), canonical_hash(expected))
        self.assertEqual(canonical_hash(values), before)

    def test_rejected_route_exact_child_graph_and_no_live_fallback(self):
        values = rejected_values()
        graph, pre, seeds, actual, context = values
        expected = method.rejected.recover_graph(pre, graph,
            binding=method.rejected.input_binding(pre, graph, seeds, actual, context),
            seed_points=seeds, actual_points=actual, local_context=context)
        with patch.object(method.live, "refine_graph", side_effect=AssertionError("wrong branch")):
            result = compute(values)
        self.assertEqual(method.route(graph, pre), "rejected_seed")
        self.assertEqual(canonical_hash(result), canonical_hash(expected))

    def test_full_stroke_and_empty_passthrough_preserve_live_receipt(self):
        graph, pre, _, _, context = admitted("full_stroke")
        empty_pre = copy.deepcopy(pre)
        empty_pre["segments"] = []
        empty = method.admission.admit_graph(empty_pre, context)
        for graph, pre in ((graph, pre), (empty, empty_pre)):
            with patch.object(method.live.anchored, "anchored_axis", side_effect=AssertionError("unused fit")):
                result = compute((graph, pre, None, None, None))
            self.assertEqual(method.route(graph, pre), "passthrough")
            self.assertEqual(result["live_seed_axis"]["seed_axis_fit_calls"], 0)
            expected = method.live.refine_graph(graph, binding=method.live.input_binding(graph))
            self.assertEqual(canonical_hash(result), canonical_hash(expected))

    def test_missing_failed_or_already_admitted_pregraph_is_invalid(self):
        values = admitted()
        for pre in (None, dict(state="error", segments=[]), values[0]):
            with self.assertRaises(ValueError):
                method.route(values[0], pre)
        graph = copy.deepcopy(values[0])
        graph["state"] = "error"
        with self.assertRaises(ValueError):
            method.route(graph, values[1])

    def test_frozen_pregraph_context_and_route_tampering_is_rejected(self):
        original = admitted()
        binding = method.input_binding(*original)
        for field in ("pre", "context", "route"):
            values, bound = copy.deepcopy(original), copy.deepcopy(binding)
            if field == "pre":
                values[1]["reason"] = "changed"
            elif field == "context":
                values[4]["association"]["assignments"] = []
            else:
                bound["route"] = "passthrough"
            with self.assertRaises(ValueError):
                compute(values, bound)

    def test_rebound_wrong_prepost_pair_and_hidden_rejection_are_rejected(self):
        values = admitted()
        values[1]["selected_readout"]["actual_points_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "readout"):
            compute(values)
        values = rejected_values()
        values[0]["axis_admission"]["status"] = "parent_empty"
        with self.assertRaisesRegex(ValueError, "status"):
            compute(values)

    def test_rebound_passthrough_cannot_hide_rejection_or_change_readout(self):
        values = list(rejected_values())
        values[1]["selected_source"] = values[1]["selected_readout"]["source"] = "full_stroke"
        values[2:] = [None, None, None]
        with self.assertRaisesRegex(ValueError, "readout"):
            compute(values)
        values = list(admitted("full_stroke"))
        values[1]["selected_readout"]["actual_points_sha256"] = "0" * 64
        values[2:] = [None, None, None]
        with self.assertRaisesRegex(ValueError, "readout"):
            compute(values)

    def test_both_fit_routes_require_support_and_passthrough_forbids_it(self):
        for original in (admitted(), rejected_values()):
            for index in (2, 3, 4):
                values = list(original)
                values[index] = None
                with self.assertRaisesRegex(ValueError, "required"):
                    compute(values)
        with self.assertRaisesRegex(ValueError, "unused"):
            compute(admitted("full_stroke"))

    def test_child_error_propagates_without_trying_other_algorithm(self):
        with patch.object(method.rejected, "recover_graph", side_effect=OverflowError("budget")):
            with patch.object(method.live, "refine_graph", side_effect=AssertionError("fallback")):
                with self.assertRaisesRegex(OverflowError, "budget"):
                    compute(rejected_values())


if __name__ == "__main__":
    unittest.main()
