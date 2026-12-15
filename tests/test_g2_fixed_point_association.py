"""Independent fixed-point and fallback contracts on analytic image pools."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g2_fixed_point_stage as stage  # noqa: E402
from creator_eval import rod_fixed_point_association as fixed  # noqa: E402
from creator_eval.line_controls import LineFitDegenerate  # noqa: E402
from creator_eval.rod_all_assignment_association import (  # noqa: E402
    assignment_key,
    associate_all_assignments,
)
from creator_eval.rod_candidate_association import _CachedViewMatcher  # noqa: E402
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_cylinder_gate import refit_hypothesis  # noqa: E402
from creator_eval.rod_evidence import DEFAULT_CONFIG  # noqa: E402
from test_g2_evidence_dominance_identity import real_subset_fixture  # noqa: E402
from test_rod_candidate_association import canonical, settings, views_for_lines  # noqa: E402


def retained(association):
    selected = association["selected"]
    return ([selected] if selected is not None else []) + association["alternatives"]


def hypothesis(candidate, *, supporting=range(5), token="source"):
    """A valid source; scripted refits below control only subsequent transitions."""
    indices = [candidate] * 5 if isinstance(candidate, int) else list(candidate)
    supporting = list(supporting)
    matches = [dict(candidate_index=ci, residual_px=.1 if vi in supporting else 2.,
                    projected_line=[1., 0., -100.]) for vi, ci in enumerate(indices)]
    return dict(model=dict(anchor=[0., 0., 6.], direction=[0., 1., 0.]), matches=matches,
                supporting_views=supporting, support_view_count=len(supporting),
                residual_median_px=.1, opaque_source_token=token)


def source_for(*hypotheses, complete=True):
    return dict(state="ambiguous" if len(hypotheses) > 1 or not complete else "accepted",
                reason="analytic_source", selected=hypotheses[0] if hypotheses else None,
                alternatives=list(hypotheses[1:]), search_complete=complete,
                attempted_combination_count=10, total_combination_count=10,
                retention_policy=dict(analytic_fixture=True))


def scripted_refine(source, transition, *, maximum_iterations=32):
    """Exercise real validation, iteration, retention and lineage with exact maps."""
    views = views_for_lines((0., .1, .2))

    def refit(current, bound_views, extent_config):
        spec = transition(assignment_key(current))
        if isinstance(spec, Exception):
            raise spec
        indices, residuals = spec
        result = copy.deepcopy(current)
        result["model"] = dict(anchor=[.25, 0., 6.], direction=[0., 1., 0.],
                               next_indices=indices, next_residuals=residuals)
        return result

    class Matcher:
        def __init__(self, view):
            self.vi = int(view["view_id"])

        def match(self, model):
            return dict(candidate_index=model["next_indices"][self.vi],
                        residual_px=model["next_residuals"][self.vi],
                        projected_line=np.array([1., 0., -100.]))

    with patch.object(fixed, "refit_hypothesis", side_effect=refit), \
            patch.object(fixed, "_CachedViewMatcher", Matcher):
        return fixed.refine_association(source, views, settings(), DEFAULT_CONFIG,
                                        maximum_iterations=maximum_iterations)


class FixedPointAssociationContracts(unittest.TestCase):
    def assert_original_fallback(self, source, result, reason):
        self.assertFalse(result["normalization_complete"])
        self.assertEqual(result["association"]["state"], "ambiguous")
        self.assertEqual(result["association"]["search_complete"], source["search_complete"])
        self.assertEqual(canonical(retained(result["association"])), canonical(retained(source)))
        self.assertEqual(result["counts"]["fallback_reasons"], {reason: len(retained(source))})
        for ordinal, trajectory in enumerate(result["trajectories"]):
            self.assertEqual(trajectory["terminal_state"], reason)
            self.assertFalse(trajectory["normalization_complete"])
            self.assertEqual(canonical(trajectory["source_hypothesis"]), canonical(retained(source)[ordinal]))
            self.assertEqual(canonical(trajectory["terminal_hypothesis"]), canonical(retained(source)[ordinal]))

    def test_real_final_model_is_all_support_fit_and_rematch_fixed_point(self):
        for homogeneous in (False, True):
            with self.subTest(homogeneous=homogeneous):
                views = views_for_lines((.1,), homogeneous=homogeneous, noise_seed=7)
                config = settings()
                source = associate_all_assignments(views, config)
                before = canonical((source, views, config, DEFAULT_CONFIG))
                result = fixed.refine_association(source, views, config, DEFAULT_CONFIG)
                self.assertTrue(result["normalization_complete"])
                self.assertEqual(result["association"]["state"], "accepted")
                for final in retained(result["association"]):
                    refitted = refit_hypothesis(final, views, DEFAULT_CONFIG)
                    self.assertEqual(canonical(final["model"]), canonical(refitted["model"]))
                    matches = [_CachedViewMatcher(view).match(final["model"]) for view in views]
                    support = [vi for vi, match in enumerate(matches)
                               if match["residual_px"] <= config["reprojection_threshold_px"]]
                    rematched = dict(matches=matches, supporting_views=support)
                    self.assertEqual(assignment_key(final), assignment_key(rematched))
                    self.assertEqual(canonical(final["matches"]), canonical(matches))
                    self.assertEqual(final["final_fit_views"], final["supporting_views"])
                self.assertEqual(canonical((source, views, config, DEFAULT_CONFIG)), before)

    def test_distinct_sources_merge_only_at_proven_exact_final_assignment(self):
        source = source_for(hypothesis(0, token="a"), hypothesis(1, token="b"))
        before = canonical(source)
        result = scripted_refine(source, lambda key: ([2] * 5, [.1] * 5))
        self.assertTrue(result["normalization_complete"])
        self.assertEqual(result["counts"]["converged_source_count"], 2)
        self.assertEqual(result["counts"]["converged_alias_count"], 1)
        self.assertEqual(result["counts"]["output_hypothesis_count"], 1)
        self.assertEqual([row["output_ordinal"] for row in result["lineage"]], [0, 0])
        self.assertEqual(assignment_key(result["association"]["selected"]), tuple((i, 2) for i in range(5)))
        self.assertEqual([len(row["steps"]) for row in result["trajectories"]], [2, 2])
        for ordinal, row in enumerate(result["trajectories"]):
            self.assertEqual(canonical(row["source_hypothesis"]), canonical(retained(source)[ordinal]))
            self.assertEqual(row["terminal_state"], "fixed_point")
            self.assertEqual(row["steps"][-1]["fit_assignment"], row["steps"][-1]["next_assignment"])
        self.assertEqual(canonical(source), before)

    def test_real_neighbor_rods_below_old_dedup_distance_stay_distinct(self):
        # At depth 6 with focal length 300, separation .008 projects to .4 pixels.
        views, config = views_for_lines((0., .008)), settings()
        source = associate_all_assignments(views, config)
        result = fixed.refine_association(source, views, config, DEFAULT_CONFIG)
        final_keys = {assignment_key(h) for h in retained(result["association"])}
        for ci in (0, 1):
            self.assertIn(tuple((vi, ci) for vi in range(5)), final_keys)
        self.assertEqual(result["association"]["state"], "ambiguous")
        self.assertFalse(result["policy"]["physical_uniqueness_claimed"])
        self.assertFalse(result["policy"]["downstream_cylinder_trim_fixed_point_claimed"])

    def test_cycle_keeps_each_original_source_and_complete_lineage(self):
        source = source_for(hypothesis(0, token="a"), hypothesis(1, token="b"))
        result = scripted_refine(source, lambda key: ([1 - key[0][1]] * 5, [.1] * 5))
        self.assert_original_fallback(source, result, "cycle")
        self.assertEqual([row["output_ordinal"] for row in result["lineage"]], [0, 1])
        self.assertEqual([len(row["steps"]) for row in result["trajectories"]], [2, 2])

    def test_iteration_budget_does_not_publish_unverified_last_transition(self):
        source = source_for(hypothesis(0))
        result = scripted_refine(source, lambda key: ([1] * 5, [.1] * 5), maximum_iterations=1)
        self.assert_original_fallback(source, result, "iteration_budget_exhausted")
        self.assertEqual(result["counts"]["fit_attempt_count"], 1)
        self.assertEqual(result["trajectories"][0]["steps"][0]["next_assignment"], tuple((i, 1) for i in range(5)))

    def test_degenerate_fit_and_nonfinite_rematch_preserve_original(self):
        problems = (LineFitDegenerate("analytic_parallel_planes"),
                    np.linalg.LinAlgError("analytic_singular"),
                    ([0] * 5, [.1] * 4 + [float("nan")]))
        for problem in problems:
            with self.subTest(problem=str(problem)):
                source = source_for(hypothesis(0))
                result = scripted_refine(source, lambda key: problem)
                self.assert_original_fallback(source, result, "degenerate")

    def test_any_lost_support_falls_back_even_when_minimum_still_holds(self):
        for residuals, reason in (([.1] * 4 + [2.], "support_shrink"),
                                  ([.1] * 3 + [2.] * 2, "insufficient_support")):
            with self.subTest(reason=reason):
                source = source_for(hypothesis(0))
                result = scripted_refine(source, lambda key: ([0] * 5, residuals))
                self.assert_original_fallback(source, result, reason)

    def test_added_support_requires_another_refit_before_convergence(self):
        source = source_for(hypothesis(0, supporting=range(4)))
        result = scripted_refine(source, lambda key: ([0] * 5, [.1] * 5))
        self.assertTrue(result["normalization_complete"])
        steps = result["trajectories"][0]["steps"]
        self.assertEqual([len(step["fit_assignment"]) for step in steps], [4, 5])
        self.assertEqual(len(result["association"]["selected"]["final_fit_views"]), 5)

    def test_incomplete_seed_search_never_upgrades_after_convergence(self):
        source = source_for(hypothesis(0), complete=False)
        result = scripted_refine(source, lambda key: ([0] * 5, [.1] * 5))
        self.assertTrue(result["normalization_complete"])
        self.assertFalse(result["association"]["search_complete"])
        self.assertEqual(result["association"]["state"], "ambiguous")
        self.assertEqual(result["association"]["reason"], "search_budget_exhausted")

    def test_stage_blocks_supported_identity_when_normalization_is_incomplete(self):
        bundle, views, observations, marks = real_subset_fixture()
        self.assertTrue(bundle["search_complete"])
        expected = select_stroke_identity(bundle, views, observations, marks)
        self.assertEqual(expected["state"], "accepted")
        before = canonical((bundle, views, observations, marks))
        result = stage.gated_identity(bundle, views, observations, marks, False)
        self.assertEqual(result["state"], "unresolved")
        self.assertEqual(result["reason"], "assignment_normalization_incomplete")
        self.assertIsNone(result["selected_ordinal"])
        self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))
        self.assertFalse(result["assignment_normalization_complete"])
        self.assertEqual(canonical(result["pre_normalization_gate_decision"]),
                         canonical({key: expected[key] for key in ("state", "reason", "selected_ordinal", "segments")}))
        self.assertEqual(canonical((bundle, views, observations, marks)), before)

    def test_stage_keeps_exact_identity_selection_when_normalization_is_complete(self):
        bundle, views, observations, marks = real_subset_fixture()
        expected = select_stroke_identity(bundle, views, observations, marks)
        result = stage.gated_identity(bundle, views, observations, marks, True)
        self.assertEqual(expected["state"], "accepted")
        self.assertTrue(result.pop("assignment_normalization_complete"))
        self.assertEqual(canonical(result), canonical(expected))

    def test_invalid_source_bindings_fail_before_refinement(self):
        invalid = []
        mismatch = source_for(hypothesis(0))
        mismatch["selected"]["supporting_views"] = [0, 1, 2, 3]
        mismatch["selected"]["support_view_count"] = 4
        invalid.append(mismatch)
        duplicate = source_for(hypothesis(0), hypothesis(0))
        invalid.append(duplicate)
        out_of_pool = source_for(hypothesis(3))
        invalid.append(out_of_pool)
        for source in invalid:
            with self.subTest(source=source["selected"]["supporting_views"]):
                with self.assertRaises(ValueError):
                    scripted_refine(source, lambda key: ([0] * 5, [.1] * 5))
        for maximum in (0, -1, True, 1.5):
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                scripted_refine(source_for(hypothesis(0)), lambda key: ([0] * 5, [.1] * 5),
                                 maximum_iterations=maximum)


if __name__ == "__main__":
    unittest.main()
