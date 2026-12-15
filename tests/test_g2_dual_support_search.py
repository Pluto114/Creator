"""Actual geometry contracts plus isolated exact-state traversal counterexamples."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_dual_support_search as search  # noqa: E402
from creator_eval import rod_joint_raw_association as joint  # noqa: E402
from creator_eval.line_controls import LineFitDegenerate  # noqa: E402
from creator_eval.rod_evidence import DEFAULT_CONFIG  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402
from test_g2_joint_raw_association import IMAGE_CONFIG, fixture, support  # noqa: E402
from test_rod_candidate_association import settings  # noqa: E402


def run(hypothesis, views, observations, **options):
    return search.search_source(hypothesis, views, observations, settings(), DEFAULT_CONFIG,
                                IMAGE_CONFIG, **options)


def key(number):
    return ((0, ((number, 0),)),)


def graph_evaluator(graph):
    def evaluate(state):
        projected, local = graph[state]
        return dict(projected_raw_assignment=projected, local_raw_assignment=local,
                    solution=dict(raw_assignment=state) if projected == local == state else None,
                    one_step_terminal_state="synthetic_graph_only", one_step_receipt=None)
    return evaluate


class DualSupportSearchContracts(unittest.TestCase):
    def test_actual_gap_geometry_both_fixed_points_and_unchanged_inputs(self):
        family, views, raw, _ = fixture(gap=True, fifth_view=True, supporting=[0, 1, 2, 3])
        original = family["selected"]
        before = _sha256((original, views, raw))
        result = run(original, views, raw)
        self.assertEqual(_sha256((original, views, raw)), before)
        self.assertEqual(_sha256(result["source_original"]), _sha256(original))
        self.assertTrue(result["search_complete"])
        self.assertFalse(result["budget_exhausted"])
        self.assertFalse(result["publication_allowed"])
        self.assertEqual(result["counts"], dict(local_image_tls_calls=4, multiview_fit_calls=1,
            expanded_states=1, discovered_states=1, solution_count=1, frontier_states=0))
        terminal = result["solutions"][0]
        self.assertEqual(terminal["raw_assignment"], result["initial_raw_assignment"])
        self.assertEqual([v for v, _ in terminal["raw_assignment"]], [0, 1, 2, 3])
        for v, pairs in terminal["raw_assignment"]:
            projected = terminal["projected_lines"][v]
            local = terminal["candidates"][v]["line"]
            self.assertEqual(joint._pairs(support(projected, raw[v])), pairs)
            self.assertEqual(joint._pairs(support(local, raw[v])), pairs)
            self.assertLessEqual(terminal["residuals"][v], settings()["reprojection_threshold_px"])
        self.assertTrue(np.isfinite(terminal["model"]["anchor"]).all())

    def test_actual_two_original_sources_remain_distinct_and_retained(self):
        family, views, raw, _ = fixture(selected=(0, 1))
        originals = [family["selected"], family["alternatives"][0]]
        results = [run(original, views, raw) for original in originals]
        self.assertTrue(all(r["search_complete"] and len(r["solutions"]) == 1 for r in results))
        self.assertNotEqual(results[0]["solutions"][0]["raw_assignment"],
                            results[1]["solutions"][0]["raw_assignment"])
        self.assertNotEqual(_sha256(results[0]["solutions"][0]["model"]),
                            _sha256(results[1]["solutions"][0]["model"]))
        for original, result in zip(originals, results):
            self.assertEqual(_sha256(result["source_original"]), _sha256(original))

    def test_local_escape_from_projected_trap_retains_all_fixed_points(self):
        a, b, c, d = map(key, range(4))
        graph = {a: (a, b), b: (c, d), c: (c, c), d: (d, d)}
        result = search._explore(a, graph_evaluator(graph), 32)
        self.assertTrue(result["search_complete"])
        self.assertFalse(result["budget_exhausted"])
        self.assertEqual([r["raw_assignment"] for r in result["nodes"]], [a, b, c, d])
        self.assertEqual([r["raw_assignment"] for r in result["solutions"]], [c, d])
        self.assertEqual(result["expanded_states"], 4)
        self.assertFalse(result["nodes"][0]["successors"][0]["newly_discovered"])
        self.assertTrue(result["nodes"][0]["successors"][1]["newly_discovered"])

    def test_budget_after_first_solution_keeps_pending_frontier(self):
        a, b, c, d = map(key, range(4))
        result = search._explore(a, graph_evaluator({a: (a, b), b: (c, d), c: (c, c), d: (d, d)}), 3)
        self.assertFalse(result["search_complete"])
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual([r["raw_assignment"] for r in result["solutions"]], [c])
        self.assertEqual(result["frontier"], [dict(node_ordinal=3, raw_assignment=d)])

    def test_invalid_projected_successor_does_not_remove_available_local_branch(self):
        a, b, invalid = map(key, range(3))
        result = search._explore(a, graph_evaluator({a: (invalid, b), invalid: (None, None), b: (b, b)}), 32)
        self.assertTrue(result["search_complete"])
        self.assertEqual([r["raw_assignment"] for r in result["solutions"]], [b])
        self.assertEqual([r["raw_assignment"] for r in result["nodes"]], [a, invalid, b])

    def test_real_multiview_degeneracy_keeps_local_successor_receipt(self):
        family, views, raw, _ = fixture()
        with patch.object(joint, "fit_multiview_line", side_effect=LineFitDegenerate("synthetic_plane_failure")):
            result = run(family["selected"], views, raw)
        self.assertEqual(len(result["nodes"]), 1)
        node = result["nodes"][0]
        self.assertEqual(node["one_step_terminal_state"], "degenerate")
        self.assertIsNone(node["projected_raw_assignment"])
        self.assertEqual(node["local_raw_assignment"], result["initial_raw_assignment"])
        self.assertTrue(result["search_complete"])
        self.assertEqual(result["solutions"], [])
        self.assertEqual(result["counts"]["local_image_tls_calls"], 4)
        self.assertEqual(result["counts"]["multiview_fit_calls"], 1)

    def test_unexpected_execution_errors_propagate(self):
        family, views, raw, _ = fixture()
        with patch.object(joint, "_fit_tls", side_effect=RuntimeError("unexpected_failure")):
            with self.assertRaisesRegex(RuntimeError, "unexpected_failure"):
                run(family["selected"], views, raw)

    def test_invalid_raw_binding_and_budget_rejected_before_search(self):
        family, views, raw, _ = fixture()
        with self.assertRaises(ValueError):
            run(family["selected"], views, raw, maximum_expanded_states=True)
        changed = copy.deepcopy(views)
        changed[0]["candidates"][0]["row_matches"] = changed[0]["candidates"][0]["row_matches"][:-1]
        with self.assertRaisesRegex(ValueError, "detached"):
            run(family["selected"], changed, raw)


if __name__ == "__main__":
    unittest.main()
