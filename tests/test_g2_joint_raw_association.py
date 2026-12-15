"""Synthetic contracts for joint raw-pair generation, never physical identity."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_joint_raw_association as joint  # noqa: E402
from creator_eval.line_controls import LineFitDegenerate  # noqa: E402
from creator_eval.rod_candidate_association import _CachedViewMatcher  # noqa: E402
from creator_eval.rod_candidate_pool import _PackedRows  # noqa: E402
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_cylinder_gate import refit_hypothesis  # noqa: E402
from creator_eval.rod_evidence import DEFAULT_CONFIG  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_multiview_candidates import _project_world_line  # noqa: E402
from test_g2_all_assignment_identity import overlapping_finite_fixture  # noqa: E402
from test_g2_self_consistent_pool import source_candidate  # noqa: E402
from test_rod_candidate_association import settings as association_settings  # noqa: E402

IMAGE_CONFIG = dict(minimum_rows=12, minimum_y_span=50., inlier_distance_px=1.)


def hypotheses(association):
    return ([association["selected"]] if association["selected"] is not None else []) + association["alternatives"]


def pairs(matches):
    return tuple((int(ri), int(ci)) for ri, ci, _ in matches)


def support(line, observations):
    rows = [(ri, row) for ri, row in enumerate(observations["rows"]) if row["candidates"]]
    packed = _PackedRows(rows)
    line = np.asarray(line, float)
    return packed.support(float(-line[1] / line[0]), float(-line[2] / line[0]), IMAGE_CONFIG["inlier_distance_px"])


def fixture(*, selected=(0,), gap=False, alias=False, supporting=None, fifth_view=False):
    """Actual synthetic cameras/raw measurements; no recorded research inputs."""
    views, observations, marks = overlapping_finite_fixture()
    if fifth_view:
        extra_view, extra_raw = copy.deepcopy(views[-1]), copy.deepcopy(observations[-1])
        extra_view.update(view_id="4", rgb_sha256="4" * 64)
        extra_view["world_to_camera_cv"][0][3] = -1.5
        for candidate in extra_view["candidates"]:
            candidate["line"][2] += 10.
        for row in extra_raw["rows"]:
            row["guide_x"] -= 10.
            for pair in row["candidates"]:
                pair["center_x"] -= 10.
                pair["left_edge"]["x"] -= 10.
                pair["right_edge"]["x"] -= 10.
        views.append(extra_view)
        observations.append(extra_raw)
    if gap:
        for raw in observations:
            for ri, row in enumerate(raw["rows"]):
                if ri in (0, 60) or 22 <= ri <= 38:
                    row["candidates"] = []
                    row.update(status="unknown", reason="analytic_occlusion_or_missing_measurement")
                else:
                    # Varying measured width is not a constant-radius cylinder claim.
                    for pair in row["candidates"]:
                        width = 4. + 2. * (ri % 3)
                        pair.update(width=width, left_edge={"x": pair["center_x"] - width / 2},
                                    right_edge={"x": pair["center_x"] + width / 2})
    for view, raw in zip(views, observations):
        view["candidates"] = [source_candidate(raw, 0., -candidate["line"][2], IMAGE_CONFIG)
                              for candidate in view["candidates"]]
        if alias:
            view["candidates"].append(source_candidate(raw, 0., -view["candidates"][0]["line"][2] + .01,
                                                       IMAGE_CONFIG))
        for candidate in view["candidates"]:
            widths = [raw["rows"][ri]["candidates"][ci]["width"] for ri, ci, _ in candidate["row_matches"]]
            candidate.update(width_median_px=float(np.median(widths)),
                             width_p10_px=float(np.quantile(widths, .1)),
                             width_p90_px=float(np.quantile(widths, .9)))
    indices = list(range(len(views))) if supporting is None else list(supporting)
    sources = []
    for ordinal, ci in enumerate(selected):
        source = dict(matches=[dict(candidate_index=ci) for _ in views], supporting_views=indices,
                      support_view_count=len(indices), residual_median_px=0.,
                      source_fit_views=indices[:3], source_candidate_indices=[ci] * 3,
                      opaque_source_token="analytic-source-" + str(ordinal))
        source = refit_hypothesis(source, views, DEFAULT_CONFIG)
        source["matches"] = [_CachedViewMatcher(view).match(source["model"]) for view in views]
        for vi in indices:
            assert source["matches"][vi]["candidate_index"] == ci
        for vi in set(range(len(views))) - set(indices):
            source["matches"][vi]["residual_px"] = 2.
        sources.append(source)
    association = dict(state="ambiguous" if len(sources) > 1 else "accepted", reason="synthetic_sources",
                       selected=sources[0], alternatives=sources[1:], search_complete=True,
                       retention_policy=dict(scope="analytic_fixture"))
    return association, views, observations, marks


def refine(source, views, observations, *, maximum_iterations=32, image_config=None, association_config=None):
    return joint.refine_association(source, views, observations,
                                    association_settings() if association_config is None else association_config, DEFAULT_CONFIG,
                                    IMAGE_CONFIG if image_config is None else image_config,
                                    maximum_iterations=maximum_iterations)


class JointRawAssociationContracts(unittest.TestCase):
    def assert_fallback(self, source, views, result, terminal_state):
        self.assertFalse(result["normalization_complete"])
        self.assertEqual(result["association"]["state"], "ambiguous")
        self.assertEqual(result["association"]["search_complete"], source["search_complete"])
        self.assertEqual(canonical_hash(hypotheses(result["association"])), canonical_hash(hypotheses(source)))
        self.assertEqual(canonical_hash(result["views"]), canonical_hash(views))
        self.assertEqual(result["counts"]["appended_candidate_count"], 0)
        self.assertEqual(result["counts"]["fallback_reasons"], {terminal_state: len(hypotheses(source))})
        for ordinal, row in enumerate(result["trajectories"]):
            self.assertEqual(row["terminal_state"], terminal_state)
            self.assertEqual(row["source_sha256"], _sha256(hypotheses(source)[ordinal]))
            self.assertEqual(canonical_hash(row["terminal_hypothesis"]), canonical_hash(row["source_hypothesis"]))

    def test_real_terminal_has_both_fixed_points_bound_models_and_immutable_prefixes(self):
        source, views, raw, _ = fixture()
        before = canonical_hash((source, views, raw, IMAGE_CONFIG, DEFAULT_CONFIG))
        result = refine(source, views, raw)
        self.assertTrue(result["normalization_complete"])
        self.assertEqual(result["counts"]["appended_candidates_by_view"], [1] * 4)
        self.assertEqual(result["source_sha256"], _sha256(source))
        self.assertEqual(result["output_views_sha256"], _sha256(result["views"]))
        final = result["association"]["selected"]
        self.assertEqual(final["source_fit_views"], source["selected"]["source_fit_views"])
        self.assertEqual(final["source_candidate_indices"], source["selected"]["source_candidate_indices"])
        self.assertEqual(final["final_fit_views"], source["selected"]["supporting_views"])
        for vi, (original, derived) in enumerate(zip(views, result["views"])):
            size = len(original["candidates"])
            self.assertEqual(canonical_hash(derived["candidates"][:size]), canonical_hash(original["candidates"]))
            self.assertEqual(result["original_view_prefix_sha256"][vi], _sha256(original["candidates"]))
            ci = final["matches"][vi]["candidate_index"]
            self.assertGreaterEqual(ci, size)
            candidate = derived["candidates"][ci]
            self.assertEqual(pairs(candidate["row_matches"]), pairs(support(candidate["line"], raw[vi])))
            projected = _project_world_line(final["model"], derived)
            self.assertEqual(pairs(candidate["row_matches"]), pairs(support(projected, raw[vi])))
            self.assertLessEqual(final["matches"][vi]["residual_px"], association_settings()["reprojection_threshold_px"])
        fitted = refit_hypothesis(final, result["views"], DEFAULT_CONFIG)
        self.assertEqual(canonical_hash(fitted["model"]), canonical_hash(final["model"]))
        self.assertEqual(canonical_hash((source, views, raw, IMAGE_CONFIG, DEFAULT_CONFIG)), before)
        result["views"][0]["candidates"][0]["line"][2] += 1.
        self.assertEqual(canonical_hash((source, views, raw, IMAGE_CONFIG, DEFAULT_CONFIG)), before)

    def test_distinct_source_aliases_keep_exact_lineage_and_share_derived_indices(self):
        source, views, raw, _ = fixture(selected=(0, 2), alias=True)
        result = refine(source, views, raw)
        self.assertTrue(result["normalization_complete"])
        self.assertEqual(result["counts"]["converged_source_count"], 2)
        self.assertEqual(result["counts"]["converged_alias_count"], 1)
        self.assertEqual(result["counts"]["output_hypothesis_count"], 1)
        self.assertEqual(result["counts"]["appended_candidates_by_view"], [1] * 4)
        self.assertEqual([row["output_ordinal"] for row in result["lineage"]], [0, 0])
        for ordinal, row in enumerate(result["trajectories"]):
            self.assertEqual(canonical_hash(row["source_hypothesis"]), canonical_hash(hypotheses(source)[ordinal]))
            self.assertEqual(row["source_sha256"], _sha256(hypotheses(source)[ordinal]))
            self.assertEqual(row["steps"][-1]["input_raw_assignment"], row["steps"][-1]["output_raw_assignment"])
        self.assertEqual(result["lineage"][0]["final_raw_assignment"], result["lineage"][1]["final_raw_assignment"])

    def test_nearby_distinct_rods_stay_competitors_after_real_finite_identity(self):
        source, views, raw, marks = fixture(selected=(0, 1))
        result = refine(source, views, raw)
        self.assertTrue(result["normalization_complete"])
        self.assertEqual(result["counts"]["output_hypothesis_count"], 2)
        self.assertEqual(result["counts"]["appended_candidates_by_view"], [2] * 4)
        bundle = build_anchor_proposals(result["association"], result["views"], raw, DEFAULT_CONFIG)
        decision = select_stroke_identity(bundle, result["views"], raw, marks)
        self.assertEqual(decision["state"], "unresolved")
        self.assertEqual(decision["supported_count"], 2)
        self.assertEqual(len(decision["segments"]), 0)
        self.assertFalse(result["policy"]["physical_uniqueness_claimed"])
        self.assertFalse(result["policy"]["cylinder_model_used"])

    def test_cycle_and_budget_preserve_every_original_source(self):
        def switched_projection(model, view):
            changed = copy.deepcopy(model)
            changed["anchor"][0] = .02 if model["anchor"][0] < .01 else 0.
            return _project_world_line(changed, view)

        for budget, expected in ((1, "iteration_budget_exhausted"), (32, "cycle")):
            with self.subTest(budget=budget):
                source, views, raw, _ = fixture(selected=(0, 1))
                with patch.object(joint, "_project_world_line", side_effect=switched_projection):
                    result = refine(source, views, raw, maximum_iterations=budget)
                self.assert_fallback(source, views, result, expected)
                self.assertEqual([row["output_ordinal"] for row in result["lineage"]], [0, 1])
        source, views, raw, _ = fixture(selected=(0, 1))

        def mixed_projection(model, view):
            if model["anchor"][0] < .01:
                return _project_world_line(model, view)
            return np.array([1., 0., -1000.])

        with patch.object(joint, "_project_world_line", side_effect=mixed_projection):
            mixed = refine(source, views, raw)
        self.assertFalse(mixed["normalization_complete"])
        self.assertEqual(mixed["association"]["state"], "ambiguous")
        self.assertEqual(mixed["counts"]["converged_source_count"], 1)
        self.assertEqual(mixed["counts"]["fallback_source_count"], 1)
        self.assertEqual(canonical_hash(mixed["association"]["alternatives"][0]),
                         canonical_hash(source["alternatives"][0]))

    def test_stable_projected_raw_pairs_cannot_hide_unstable_local_tls_pairs(self):
        source, views, raw, _ = fixture()
        for view, observation in zip(views, raw):
            base = -view["candidates"][0]["line"][2]
            for ri, row in enumerate(observation["rows"]):
                centers = [base + (.49 if ri <= 30 else -.49), base + (.51 if ri == 0 else 4.)]
                row["candidates"] = [dict(center_x=x, width=4., left_edge={"x": x-2.},
                                           right_edge={"x": x+2.}) for x in centers]
            view["candidates"] = [source_candidate(observation, 0., base, IMAGE_CONFIG)]
        with patch.object(joint, "_project_world_line", side_effect=lambda model, view: view["candidates"][0]["line"]):
            result = refine(source, views, raw)
        self.assert_fallback(source, views, result, "image_fixed_point_mismatch")
        last = result["trajectories"][0]["steps"][-1]
        self.assertEqual(last["input_raw_assignment"], last["output_raw_assignment"])
        self.assertEqual(last["failing_views"], list(range(4)))

    def test_original_support_views_stay_fixed_when_other_views_have_good_raw_evidence(self):
        source, views, raw, _ = fixture(fifth_view=True, supporting=range(4))
        result = refine(source, views, raw)
        self.assertTrue(result["normalization_complete"])
        self.assertEqual(result["association"]["selected"]["supporting_views"], [0, 1, 2, 3])
        self.assertEqual(result["counts"]["appended_candidates_by_view"], [1, 1, 1, 1, 0])
        outside = result["association"]["selected"]["matches"][4]
        self.assertEqual(outside["state"], "outside_frozen_support")
        self.assertIsNone(outside["candidate_index"])
        self.assertIsNone(outside["residual_px"])

    def test_lost_rows_span_or_original_reprojection_gate_keep_source(self):
        for change, expected in (("all", "insufficient_support"), ("span", "insufficient_y_span"),
                                 ("residual", "reprojection_threshold_exceeded")):
            with self.subTest(change=change):
                source, views, raw, _ = fixture()

                def projection(model, view):
                    base = -view["candidates"][0]["line"][2]
                    if change == "all":
                        return np.array([1., 0., -base - 1000.])
                    if change == "residual":
                        return np.array([1., 0., -(base - .2)])
                    return np.array([1., -.1, -(base - 10.)]) / np.hypot(1., .1)

                with patch.object(joint, "_project_world_line", side_effect=projection):
                    config = association_settings(reprojection_threshold_px=.1 if change == "residual" else 1.)
                    result = refine(source, views, raw, association_config=config)
                self.assert_fallback(source, views, result, expected)
                if change == "residual":
                    self.assertEqual(result["trajectories"][0]["steps"][-1]["failing_views"], list(range(4)))
                else:
                    self.assertEqual(result["trajectories"][0]["steps"][-1]["failing_view"], 0)

    def test_degenerate_local_or_multiview_fit_retains_source(self):
        for field, error in (("_fit_tls", ValueError("nonunique_orthogonal_line")),
                             ("fit_multiview_line", LineFitDegenerate("analytic_parallel_planes"))):
            with self.subTest(field=field):
                source, views, raw, _ = fixture()
                with patch.object(joint, field, side_effect=error):
                    result = refine(source, views, raw)
                self.assert_fallback(source, views, result, "degenerate")
        for field, value in (("_fit_tls", (1e13, 0.)),
                             ("_project_world_line", np.array([1e-13, 1., 0.]))):
            with self.subTest(near_horizontal=field):
                source, views, raw, _ = fixture()
                with patch.object(joint, field, return_value=value):
                    result = refine(source, views, raw)
                self.assert_fallback(source, views, result, "degenerate")

    def test_missing_endpoints_occlusion_gap_and_variable_width_are_preserved(self):
        source, views, raw, _ = fixture(gap=True)
        before = canonical_hash(raw)
        result = refine(source, views, raw)
        self.assertTrue(result["normalization_complete"])
        final = result["association"]["selected"]
        absent = {0, 60, *range(22, 39)}
        for vi, view in enumerate(result["views"]):
            candidate = view["candidates"][final["matches"][vi]["candidate_index"]]
            matched = {ri for ri, _, _ in candidate["row_matches"]}
            self.assertFalse(absent & matched)
            self.assertLess(candidate["width_p10_px"], candidate["width_p90_px"])
        bundle = build_anchor_proposals(result["association"], result["views"], raw, DEFAULT_CONFIG)
        finite = bundle["proposals"][0]["finite"]
        self.assertEqual(finite["state"], "accepted")
        self.assertEqual(len(finite["segments"]), 2)
        self.assertEqual(canonical_hash(raw), before)

    def test_incomplete_source_search_and_detached_raw_pairs_do_not_publish(self):
        source, views, raw, _ = fixture()
        source["search_complete"] = False
        result = refine(source, views, raw)
        self.assertTrue(result["normalization_complete"])
        self.assertFalse(result["association"]["search_complete"])
        self.assertEqual(result["association"]["state"], "ambiguous")
        for mutation in ("pair", "duplicate_row", "view_order", "budget"):
            with self.subTest(mutation=mutation):
                source, views, raw, _ = fixture()
                budget = 32
                if mutation == "pair":
                    views[0]["candidates"][0]["row_matches"][0] = (0, 1, 0.)
                elif mutation == "duplicate_row":
                    views[0]["candidates"][0]["row_matches"].append(views[0]["candidates"][0]["row_matches"][0])
                elif mutation == "view_order":
                    views[1]["view_id"] = views[0]["view_id"]
                else:
                    budget = True
                with self.assertRaises(ValueError):
                    refine(source, views, raw, maximum_iterations=budget)


if __name__ == "__main__":
    unittest.main()
