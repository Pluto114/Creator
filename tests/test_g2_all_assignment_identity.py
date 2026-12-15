"""Eight analytic contracts for retaining all original-search assignments."""

import copy
import itertools
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_all_assignment_association as expanded  # noqa: E402
from creator_eval import rod_candidate_association as legacy  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_stroke_identity import select_stroke_identity  # noqa: E402
from test_g2_native_stroke_identity import stroke_fixture  # noqa: E402
from test_rod_candidate_association import canonical, settings, views_for_lines  # noqa: E402


def hypotheses(result):
    return ([result["selected"]] if result["selected"] is not None else []) + result["alternatives"]


def keys(result):
    return {expanded.assignment_key(h) for h in hypotheses(result)}


def scripted_search(module, specs, config=None):
    """Control fits/matches only: real validation, enumeration, budgets and retention."""
    counter = itertools.count()

    def fit(*args):
        seed = next(counter)
        return dict(anchor=[seed, 0., 5.], direction=[0., 1., 0.], seed=seed)

    class Matcher:
        def __init__(self, view):
            self.vi = int(view["view_id"])

        def match(self, model):
            spec = specs[model["seed"] % len(specs)]
            return dict(candidate_index=spec["indices"][self.vi],
                residual_px=spec.get("residuals", [.1] * 5)[self.vi],
                projected_line=np.array([1., 0., -100. - spec["x"]]))

    function = (module.associate_all_assignments if module is expanded
                else module.associate_multiview_lines_cached)
    with patch.object(module, "fit_multiview_line", side_effect=fit), \
            patch.object(module, "_CachedViewMatcher", Matcher):
        return function(views_for_lines((0., .1)), settings() if config is None else config)


def overlapping_finite_fixture():
    """Two real rods 0.4 image pixels apart; measured bands overlap the same marks."""
    _, views, observations, marks = stroke_fixture(two_rods=True, ys=(80, 120))
    for view, observation in zip(views, observations):
        camera_x = -view["world_to_camera_cv"][0][3]
        for ci, world_x in enumerate((0., .02)):
            image_x = 100 + 20 * (world_x - camera_x)
            view["candidates"][ci] = dict(line=[1., 0., -image_x],
                row_matches=[[ri, ci, 0.] for ri in range(61)])
            for row in observation["rows"]:
                row["guide_x"] = image_x
                row["candidates"][ci] = dict(center_x=image_x, width=8.,
                    left_edge={"x": image_x - 4.}, right_edge={"x": image_x + 4.})
    return views, observations, marks


class AllAssignmentIdentityContracts(unittest.TestCase):
    def test_close_projected_lines_do_not_merge_different_assignments(self):
        specs = [dict(indices=[0] * 5, x=0.), dict(indices=[1] * 5, x=.1)]
        old, new = [scripted_search(module, specs) for module in (legacy, expanded)]
        self.assertEqual(len(keys(old)), 1)
        self.assertEqual(keys(new), {tuple((i, ci) for i in range(5)) for ci in (0, 1)})
        self.assertEqual(new["state"], "ambiguous")
        self.assertTrue(new["search_complete"])

    def test_low_support_rival_and_distinct_support_set_are_retained(self):
        for candidate in (0, 1):
            with self.subTest(candidate=candidate):
                specs = [dict(indices=[0] * 5, x=0.),
                         dict(indices=[candidate] * 5, x=10., residuals=[.2] * 4 + [3.])]
                old, new = [scripted_search(module, specs) for module in (legacy, expanded)]
                self.assertEqual(len(keys(old)), 1)  # Four views fall below the old 0.9 * 5 filter.
                self.assertEqual(keys(new), {tuple((i, 0) for i in range(5)),
                                            tuple((i, candidate) for i in range(4))})
                self.assertEqual([h["support_view_count"] for h in hypotheses(new)], [5, 4])

    def test_same_assignment_ignores_seed_model_and_unsupported_matches(self):
        specs = [dict(indices=[0] * 5, x=0., residuals=[.3] * 4 + [2.]),
                 dict(indices=[0] * 4 + [1], x=10., residuals=[.1] * 4 + [3.]),
                 dict(indices=[0] * 5, x=20., residuals=[.1] * 4 + [4.])]
        result = scripted_search(expanded, specs)
        self.assertEqual(keys(result), {tuple((i, 0) for i in range(4))})
        self.assertEqual(result["state"], "accepted")
        self.assertEqual(result["generated_hypothesis_count"], 80)
        self.assertEqual(result["selected"]["model"]["seed"], 1)
        self.assertEqual(result["selected"]["source_candidate_indices"], [0, 0, 1])
        # Stable ranking keeps the first equal-residual representative, not the last seed.
        self.assertEqual(result["exact_assignment_duplicates"], 79)

    def test_budgets_count_original_work_before_dedup_and_incomplete_cannot_publish(self):
        specs = [dict(indices=[0] * 5, x=0.)]
        for field in ("maximum_fit_attempts", "maximum_hypotheses"):
            with self.subTest(field=field):
                config = settings(**{field: 3})
                old, new = [scripted_search(module, specs, config) for module in (legacy, expanded)]
                for result in (old, new):
                    self.assertEqual(result["attempted_combination_count"], 3)
                    self.assertEqual(result["generated_hypothesis_count"], 3)
                    self.assertFalse(result["search_complete"])
                    self.assertEqual(result["state"], "ambiguous")
                bundle, views, observations, marks = stroke_fixture()
                bundle["search_complete"] = new["search_complete"]
                identity = select_stroke_identity(bundle, views, observations, marks)
                self.assertEqual(identity["state"], "unresolved")
                self.assertEqual(len(identity["segments"]), 0)
        exact = scripted_search(expanded, specs, settings(maximum_fit_attempts=80, maximum_hypotheses=80))
        self.assertTrue(exact["search_complete"])
        self.assertEqual(exact["attempted_combination_count"], 80)

    def test_real_geometry_preserves_original_enumeration_and_inputs(self):
        for offsets in ((.1,), (-.15, .2)):
            with self.subTest(offsets=offsets):
                views, config = views_for_lines(offsets), settings()
                before = canonical((views, config))
                old = legacy.associate_multiview_lines_cached(views, config)
                new = expanded.associate_all_assignments(views, config)
                expected_attempts = 10 * len(offsets) ** 3
                self.assertEqual(new["attempted_combination_count"], expected_attempts)
                self.assertEqual(new["total_combination_count"], expected_attempts)
                for field in ("attempted_combination_count", "generated_hypothesis_count", "search_complete"):
                    self.assertEqual(new[field], old[field])
                self.assertEqual(canonical((views, config)), before)
                self.assertTrue(keys(old) <= keys(new))
                for ci in range(len(offsets)):
                    self.assertIn(tuple((i, ci) for i in range(5)), keys(new))
                if len(offsets) == 1:
                    self.assertEqual(new["generated_hypothesis_count"], 10)
                    np.testing.assert_allclose(new["selected"]["model"]["anchor"][[0, 2]], [.1, 6.], atol=1e-10)

    def test_every_old_stored_assignment_remains_when_filters_disagree(self):
        specs = [dict(indices=[0] * 5, x=0.),
                 dict(indices=[1] * 5, x=.1),
                 dict(indices=[0, 1, 0, 1, 0], x=10., residuals=[.2] * 5),
                 dict(indices=[1, 0, 1, 0, 1], x=20., residuals=[.3] * 4 + [2.])]
        old, new = [scripted_search(module, specs) for module in (legacy, expanded)]
        self.assertEqual(len(keys(old)), 2)
        self.assertEqual(len(keys(new)), 4)
        self.assertLess(keys(old), keys(new))
        self.assertEqual(expanded.assignment_key(old["selected"]), expanded.assignment_key(new["selected"]))

    def test_additional_real_finite_competitor_removes_previous_unique_identity(self):
        views, observations, marks = overlapping_finite_fixture()
        before = canonical((views, observations, marks))
        decisions = []
        for function in (legacy.associate_multiview_lines_cached, expanded.associate_all_assignments):
            association = function(views, settings())
            self.assertTrue(association["search_complete"])
            bundle = build_anchor_proposals(association, views, observations, None)
            decisions.append(select_stroke_identity(bundle, views, observations, marks))
        old, new = decisions
        self.assertEqual(old["state"], "accepted")
        self.assertEqual(new["state"], "unresolved")
        self.assertGreaterEqual(new["supported_count"], 2)
        self.assertEqual(len(new["segments"]), 0)
        self.assertEqual(canonical((views, observations, marks)), before)

    def test_empty_or_degenerate_seed_families_do_not_fabricate_assignments(self):
        degenerate = views_for_lines()
        for view in degenerate:
            view["world_to_camera_cv"] = degenerate[0]["world_to_camera_cv"].copy()
            view["candidates"] = copy.deepcopy(degenerate[0]["candidates"])
        for views, attempts in (([], 0), (views_for_lines(()), 0), (degenerate, 10)):
            with self.subTest(attempts=attempts, views=len(views)):
                old = legacy.associate_multiview_lines_cached(views, settings())
                new = expanded.associate_all_assignments(views, settings())
                self.assertEqual(new["state"], "rejected")
                self.assertTrue(new["search_complete"])
                self.assertEqual(new["attempted_combination_count"], attempts)
                self.assertEqual(new["generated_hypothesis_count"], 0)
                self.assertEqual(new["generated_hypothesis_count"], old["generated_hypothesis_count"])
                self.assertEqual(keys(new), set())


if __name__ == "__main__":
    unittest.main()
