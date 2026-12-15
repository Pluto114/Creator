"""Ten analytic contracts; these do not certify physical rod identity."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval.rod_candidate_pool import enumerate_image_line_pool  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from creator_eval.rod_multiview_candidates import _as_line, _support  # noqa: E402
from creator_eval.rod_self_consistent_pool import refine_pool, refine_support  # noqa: E402
from test_rod_candidate_pool import candidate, config, ragged_fixture  # noqa: E402


def settings(**changes):
    return dict(minimum_rows=2, minimum_y_span=20., inlier_distance_px=1., **changes)


def raw_rows(values):
    return {"rows": [{"y": y, "candidates": [candidate(x) for x in xs]} for y, xs in values]}


def source_candidate(raw, slope, intercept, policy):
    """A supplied analytic line, not a claim about historical RANSAC execution."""
    rows = [(i, r) for i, r in enumerate(raw["rows"]) if r["candidates"]]
    matches = _support(rows, slope, intercept, policy["inlier_distance_px"])
    return dict(line=_as_line(slope, intercept), slope=slope, intercept=intercept,
        row_matches=matches, support_rows=len(matches),
        residual_median_px=float(np.median([m[2] for m in matches])),
        width_median_px=4., width_p10_px=4., width_p90_px=4., enclosing_wider_row_fraction=0.)


def cycle_fixture():
    # Small analytic kernel fixture, outside the real minimum-52/span-150 policy.
    raw = raw_rows([(-1., [-2.]), (1., [2.]), (.5, [-12.])])
    policy = dict(minimum_rows=2, minimum_y_span=2., inlier_distance_px=7.)
    source = source_candidate(raw, 0., -4., policy)
    return raw, policy, {"candidates": [source]}


class SelfConsistentPoolContracts(unittest.TestCase):
    def test_exact_line_fixed_point_reproduces_centers_without_mutating_inputs(self):
        raw, policy = raw_rows([(y, [100 + .1*y]) for y in range(0, 201, 20)]), settings()
        pool = {"candidates": [source_candidate(raw, .1, 100., policy)]}
        before = canonical_hash((pool, raw, policy))
        result = refine_pool(pool, raw, policy)
        self.assertTrue(result["normalization_complete"])
        line = result["pool"]["candidates"][0]
        np.testing.assert_allclose([line["slope"], line["intercept"]], [.1, 100.], atol=1e-12, rtol=0)
        self.assertEqual(result["trajectories"][0]["iterations"], 1)
        self.assertEqual(canonical_hash((pool, raw, policy)), before)

    def test_inclusive_threshold_and_missing_rows_in_first_rematch(self):
        raw = raw_rows([(0, [100.]), (20, [100.]), (40, []), (60, [100.]),
            (80, [101.]), (100, [np.nextafter(101., np.inf)])])
        initial = [(0, 0), (1, 0), (3, 0)]
        result = refine_support(raw, initial, settings(), maximum_iterations=1)
        self.assertEqual(result["state"], "iteration_limit")
        self.assertEqual(result["trace"][0]["output_pairs_sha256"],
            canonical_hash([(0, 0), (1, 0), (3, 0), (4, 0)]))

    def test_vertical_ols_two_cycle_cannot_be_promoted_as_a_fixed_point(self):
        raw, policy, pool = cycle_fixture()
        # OLS(S12)=x=2y -> S123; OLS(S123)=x=-4 -> S12.
        self.assertEqual([(i, j) for i, j, _ in source_candidate(raw, 2., 0., policy)["row_matches"]],
            [(0, 0), (1, 0), (2, 0)])
        self.assertEqual([(i, j) for i, j, _ in pool["candidates"][0]["row_matches"]], [(0, 0), (1, 0)])
        result = refine_pool(pool, raw, policy)
        # Orthogonal TLS reaches a horizontal minimizer, unsupported by x(y).
        self.assertFalse(result["normalization_complete"])
        self.assertEqual(result["unresolved_sources"][0]["state"], "degenerate")
        self.assertEqual(canonical_hash(result["pool"]["candidates"]), canonical_hash(pool["candidates"]))

    def test_iteration_cap_retains_rival_and_never_claims_convergence(self):
        raw, policy, pool = cycle_fixture()
        result = refine_pool(pool, raw, policy, maximum_iterations=1)
        self.assertEqual(result["unresolved_sources"][0]["state"], "iteration_limit")
        self.assertFalse(result["pool"]["normalization_complete"])
        self.assertEqual(result["lineage"][0]["source_indices"], [0])
        self.assertEqual(canonical_hash(pool["candidates"]), canonical_hash(result["pool"]["candidates"]))

    def test_insufficient_count_and_span_are_explicit_nonconvergence_states(self):
        raw = raw_rows([(0, [0]), (20, [0]), (40, [10])])
        result = refine_support(raw, [(0, 0), (1, 0), (2, 0)],
            dict(minimum_rows=3, minimum_y_span=20., inlier_distance_px=2.))
        self.assertEqual(result["state"], "insufficient_support")
        self.assertNotIn("row_matches", result)
        result = refine_support(raw, [(0, 0), (1, 0)],
            dict(minimum_rows=2, minimum_y_span=30., inlier_distance_px=2.))
        self.assertEqual(result["state"], "insufficient_y_span")

    def test_nearby_parallel_rods_remain_distinct_even_below_old_geometric_dedup_distance(self):
        raw = raw_rows([(y, [100., 100.25]) for y in range(0, 201, 20)])
        policy = dict(minimum_rows=2, minimum_y_span=20., inlier_distance_px=.05)
        pool = {"candidates": [source_candidate(raw, 0., x, policy) for x in (100., 100.25)]}
        result = refine_pool(pool, raw, policy)
        self.assertTrue(result["normalization_complete"])
        self.assertEqual(len(result["pool"]["candidates"]), 2)
        self.assertEqual({tuple(m[1] for m in c["row_matches"]) for c in result["pool"]["candidates"]},
            {(0,)*11, (1,)*11})

    def test_equal_center_tie_keeps_raw_pair_and_all_converging_source_indices(self):
        raw = raw_rows([(y, [100., 100.]) for y in range(0, 201, 20)])
        for row in raw["rows"]:
            row["candidates"][1] = candidate(100., 8.)
        policy = settings()
        pool = {"candidates": [source_candidate(raw, 0., x, policy) for x in (100., 100.01)]}
        result = refine_pool(pool, raw, policy)
        self.assertEqual(len(result["pool"]["candidates"]), 1)
        self.assertEqual(result["lineage"][0]["source_indices"], [0, 1])
        self.assertEqual(len(result["trajectories"]), 2)
        self.assertTrue(all(m[1] == 0 for m in result["pool"]["candidates"][0]["row_matches"]))
        self.assertEqual(result["pool"]["candidates"][0]["width_median_px"], 4.)

    def test_gap_missing_endpoints_and_far_observation_are_not_filled_or_trimmed(self):
        raw = raw_rows([(y, [] if y in (0, 120, 140, 160, 280) else [100.]) for y in range(0, 281, 20)]
            + [(500, [100.])])
        policy = settings()
        pool = {"candidates": [source_candidate(raw, 0., 100., policy)]}
        result = refine_pool(pool, raw, policy)
        matched = result["pool"]["candidates"][0]["row_matches"]
        ys = [raw["rows"][ri]["y"] for ri, _, _ in matched]
        self.assertTrue(all(y not in ys for y in (0, 120, 140, 160, 280)))
        self.assertIn(500, ys)
        self.assertNotIn("segments", result["pool"])
        self.assertFalse(result["policy"]["finite_extents_used"])

    def test_invalid_binding_duplicate_rows_and_invalid_budget_fail_loudly(self):
        raw, policy = raw_rows([(0, [100.]), (20, [100.]), (40, [100.])]), settings()
        source = {"candidates": [source_candidate(raw, 0., 100., policy)]}
        for mutation in ("line", "pair", "duplicate", "budget"):
            pool, budget = copy.deepcopy(source), 32
            if mutation == "line":
                pool["candidates"][0]["line"][2] += 1.
            elif mutation == "pair":
                pool["candidates"][0]["row_matches"][0] = (False, 0, 0.)
            elif mutation == "duplicate":
                pool["candidates"][0]["row_matches"].append(pool["candidates"][0]["row_matches"][0])
            else:
                budget = True
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                refine_pool(pool, raw, policy, maximum_iterations=budget)

    def test_noisy_multi_candidate_trajectories_preserve_sources_and_decrease_objective(self):
        raw, policy = ragged_fixture(), config(trials=64)
        source = enumerate_image_line_pool(raw, policy, require_refit_support=True)
        result = refine_pool(source, raw, policy)
        self.assertEqual(sorted(i for item in result["lineage"] for i in item["source_indices"]),
            list(range(len(source["candidates"]))))
        self.assertGreater(result["counts"]["converged_sources"], 0)
        for trajectory in result["trajectories"]:
            costs = [row["truncated_orthogonal_cost"] for row in trajectory["trace"]]
            self.assertTrue(all(b <= a + 1e-10 for a, b in zip(costs, costs[1:])))
            if trajectory["state"] == "converged":
                last = trajectory["trace"][-1]
                self.assertEqual(last["input_pairs_sha256"], last["output_pairs_sha256"])


if __name__ == "__main__":
    unittest.main()
