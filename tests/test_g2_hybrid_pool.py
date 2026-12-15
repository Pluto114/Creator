"""Six targeted source-accounting and native-competitor contracts."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_hybrid_pool import build_hybrid_pool  # noqa: E402
from creator_eval.rod_self_consistent_pool import refine_pool  # noqa: E402
from test_g2_all_assignment_identity import overlapping_finite_fixture  # noqa: E402
from test_g2_self_consistent_pool import cycle_fixture, source_candidate  # noqa: E402


def mixed():
    raw, policy, source = cycle_fixture()
    from test_rod_candidate_pool import candidate
    for row in raw["rows"]:
        row["candidates"].append(candidate(1000.))
    source["candidates"].append(source_candidate(raw, 0., 1000., policy))
    return refine_pool(source, raw, policy), source, raw, policy


class HybridPoolContracts(unittest.TestCase):
    def test_mixed_family_preserves_all_candidates_order_and_false_normalization(self):
        args = mixed()
        before = canonical_hash(args)
        result = build_hybrid_pool(*args)
        self.assertTrue(result["family_source_accounting_complete"])
        self.assertFalse(result["normalization_complete"])
        self.assertFalse(result["pool"]["normalization_complete"])
        self.assertNotIn("search_complete", result)
        self.assertNotIn("search_complete", result["pool"])
        self.assertEqual(result["counts"], dict(source_candidates=2, resolved_sources=1,
            fallback_sources=1, family_candidates=2))
        self.assertEqual(canonical_hash(result["pool"]["candidates"]), canonical_hash(args[0]["pool"]["candidates"]))
        result["pool"]["candidates"][0]["slope"] += 1.
        self.assertEqual(canonical_hash(args), before)

    def test_dropped_or_duplicated_sources_cannot_be_marked_accounted(self):
        for mutation in ("drop", "duplicate"):
            refinement, source, raw, policy = mixed()
            if mutation == "drop":
                refinement["pool"]["candidates"].pop()
                refinement["lineage"].pop()
            else:
                refinement["lineage"][0]["source_indices"] *= 2
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                build_hybrid_pool(refinement, source, raw, policy)

    def test_fallback_tampering_rehashing_or_completion_relabelling_is_rejected(self):
        for mutation in ("fallback", "flag", "state"):
            refinement, source, raw, policy = mixed()
            entry = next(e for e in refinement["lineage"] if e["state"] != "converged")
            if mutation == "fallback":
                candidate = refinement["pool"]["candidates"][entry["candidate_index"]]
                candidate["intercept"] += .1
                entry["candidate_sha256"] = canonical_hash(candidate)
            elif mutation == "flag":
                refinement["normalization_complete"] = refinement["pool"]["normalization_complete"] = True
            else:
                entry["state"] = "converged"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                build_hybrid_pool(refinement, source, raw, policy)

    def test_wrong_original_pool_observations_or_configuration_is_rejected(self):
        for mutation in ("source", "raw", "config"):
            refinement, source, raw, policy = mixed()
            if mutation == "source":
                source["candidates"][0]["width_median_px"] += 1.
            elif mutation == "raw":
                raw["rows"][0]["candidates"][0]["center_x"] += 1.
            else:
                policy["inlier_distance_px"] += 1.
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                build_hybrid_pool(refinement, source, raw, policy)

    def test_iteration_limit_remains_distinct_from_family_and_search_completion(self):
        raw, policy, source = cycle_fixture()
        refinement = refine_pool(source, raw, policy, maximum_iterations=1)
        self.assertEqual(refinement["unresolved_sources"][0]["state"], "iteration_limit")
        result = build_hybrid_pool(refinement, source, raw, policy)
        self.assertTrue(result["family_source_accounting_complete"])
        self.assertFalse(result["normalization_complete"])
        self.assertEqual(result["unresolved_sources"], refinement["unresolved_sources"])
        self.assertEqual(canonical_hash(result["pool"]["candidates"]), canonical_hash(source["candidates"]))

    def test_explicit_fallback_neighbor_remains_a_real_finite_identity_competitor(self):
        views, observations, marks = overlapping_finite_fixture()
        indices = [[], []]
        policy = dict(minimum_rows=2, minimum_y_span=20., inlier_distance_px=1.)
        for view, raw in zip(views, observations):
            sources = [source_candidate(raw, 0., -c["line"][2], policy) for c in view["candidates"]]
            for c in sources:
                c.update(width_median_px=8., width_p10_px=8., width_p90_px=8.)
            source = dict(candidates=sources)
            refinement = refine_pool(source, raw, policy)
            # Unit-only process-status fixture: actual finite geometry below is
            # rebuilt. This does not claim a real TLS budget failure on these rods.
            entry = next(e for e in refinement["lineage"] if e["source_indices"] == [1])
            entry["state"] = "iteration_limit"
            entry["candidate_sha256"] = canonical_hash(sources[1])
            refinement["pool"]["candidates"][entry["candidate_index"]] = copy.deepcopy(sources[1])
            trajectory = next(t for t in refinement["trajectories"] if t["source_index"] == 1)
            trajectory["state"] = "iteration_limit"
            refinement["unresolved_sources"] = [dict(source_index=1, state="iteration_limit",
                source_candidate_sha256=canonical_hash(sources[1]))]
            refinement["normalization_complete"] = refinement["pool"]["normalization_complete"] = False
            refinement["counts"].update(converged_sources=1, unresolved_sources=1)
            family = build_hybrid_pool(refinement, source, raw, policy)
            view["candidates"] = family["pool"]["candidates"]
            for ci in (0, 1):
                indices[ci].append(next(e["candidate_index"] for e in family["lineage"] if ci in e["source_indices"]))
        hypotheses = [dict(supporting_views=list(range(len(views))),
            matches=[dict(candidate_index=i) for i in per_view]) for per_view in indices]
        association = dict(state="ambiguous", search_complete=True, selected=hypotheses[0], alternatives=[hypotheses[1]])
        bundle = build_anchor_proposals(association, views, observations, None)
        self.assertTrue(all(p["finite"]["state"] == "accepted" for p in bundle["proposals"]))
        result = select_stroke_identity(bundle, views, observations, marks)
        self.assertEqual(result["state"], "unresolved")
        self.assertEqual(result["possible_count"], 2)
        self.assertIsNone(result["selected_ordinal"])
        bundle["search_complete"] = False
        self.assertEqual(select_stroke_identity(bundle, views, observations, marks)["reason"],
            "incomplete_retained_candidate_search")


if __name__ == "__main__":
    unittest.main()
