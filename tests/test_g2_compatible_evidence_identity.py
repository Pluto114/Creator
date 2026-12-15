"""Six selector contracts; geometry mutations below are explicitly unit-only."""

import copy
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_stroke_identity import (
    select_stroke_identity as original_identity,  # noqa: E402
)
from test_g2_evidence_dominance_identity import hypothesis, real_subset_fixture  # noqa: E402
from test_rod_candidate_association import canonical  # noqa: E402


def six_view_chain():
    """Build genuine finite fits, then unit-only perturb geometry for the guard."""
    _, views, raw, marks = real_subset_fixture()
    view, observation = copy.deepcopy(views[-1]), copy.deepcopy(raw[-1])
    view.update(view_id="5", rgb_sha256="5" * 64)
    view["world_to_camera_cv"][0][3] = -2.2
    for ci, world_x in enumerate((0., .02)):
        image_x = 100 + 20 * (world_x - 2.2)
        view["candidates"][ci]["line"] = [1., 0., -image_x]
        for row in observation["rows"]:
            row["candidates"][ci].update(center_x=image_x,
                left_edge={"x": image_x - 4.}, right_edge={"x": image_x + 4.})
    views.append(view)
    raw.append(observation)
    association = dict(state="ambiguous", search_complete=True,
        selected=hypothesis(views, 0, list(range(4))),
        alternatives=[hypothesis(views, 0, list(range(n))) for n in (5, 6)])
    bundle = build_anchor_proposals(association, views, raw, None)
    for ordinal, proposal in enumerate(bundle["proposals"]):
        assert proposal["finite"]["state"] == "accepted"
        # This is not a new accepted finite execution: deliberately perturb only
        # selector input geometry to make A->B and B->C, but not A->C.
        segments = np.asarray(proposal["finite"]["segments"], float).copy()
        segments[:, :, 0] += ordinal * .75 * proposal["finite"]["evidence"]["step"]
        proposal["finite"]["segments"] = segments
    return bundle, views, raw, marks


class CompatibleEvidenceIdentityContracts(unittest.TestCase):
    def assert_empty(self, result, state="unresolved"):
        self.assertEqual(result["state"], state)
        self.assertIsNone(result["selected_ordinal"])
        self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))

    def test_real_whole_view_extension_keeps_unknown_audit_and_inputs(self):
        bundle, views, raw, marks = real_subset_fixture()
        before = canonical((bundle, views, raw, marks))
        old = original_identity(bundle, views, raw, marks)
        self.assert_empty(old)
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assertEqual((result["state"], result["selected_ordinal"]), ("accepted", 0))
        self.assertEqual(result["direct_covering_ordinals"], [0])
        self.assertEqual(canonical(result["proposal_audit"]), canonical(old["proposal_audit"]))
        self.assertEqual([p["state"] for p in result["proposal_audit"]], ["supported", "unresolved"])
        cover = next(a for a in result["compatibility_audit"] if a["partial_ordinal"] == 1)
        self.assertTrue(cover["compatible"])
        self.assertEqual(cover["added_fit_views"], [3])
        np.testing.assert_array_equal(result["segments"], bundle["proposals"][0]["finite"]["segments"])
        result["segments"][0][0][0] += 1.
        self.assertEqual(canonical((bundle, views, raw, marks)), before)

    def test_unit_only_pairwise_geometry_chain_cannot_cover_transitively(self):
        bundle, views, raw, marks = six_view_chain()
        for order in itertools.permutations(bundle["proposals"]):
            with self.subTest(order=[p["ordinal"] for p in order]):
                bundle["proposals"] = list(order)
                result = select_stroke_identity(bundle, views, raw, marks)
                self.assert_empty(result)
                audit = {(a["partial_ordinal"], a["covering_ordinal"]): a
                    for a in result["compatibility_audit"]}
                self.assertTrue(audit[(0, 1)]["compatible"])
                self.assertTrue(audit[(1, 2)]["compatible"])
                self.assertFalse(audit[(0, 2)]["compatible"])
                self.assertIn("finite_geometry_exceeds_original_grid_step", audit[(0, 2)]["failures"])
                self.assertEqual(result["direct_covering_ordinals"], [])

    def test_unit_only_displacement_and_component_changes_block_coverage(self):
        source = real_subset_fixture()
        for problem in ("displacement", "component_count"):
            with self.subTest(problem=problem):
                bundle, views, raw, marks = copy.deepcopy(source)
                finite = bundle["proposals"][0]["finite"]
                segments = np.asarray(finite["segments"], float).copy()
                if problem == "displacement":
                    segments[:, :, 0] += 2. * finite["evidence"]["step"]
                    finite["segments"] = segments
                    reason = "finite_geometry_exceeds_original_grid_step"
                else:
                    first, last = segments[0]
                    delta = last - first
                    finite["segments"] = np.array([[first, first + .4 * delta],
                        [first + .6 * delta, last]])
                    reason = "changed_finite_component_count"
                # Artificial mutations exercise only the selector's rejection
                # contract; they do not count as upstream accepted finite fits.
                result = select_stroke_identity(bundle, views, raw, marks)
                self.assert_empty(result)
                cover = next(a for a in result["compatibility_audit"] if a["partial_ordinal"] == 1)
                self.assertIn(reason, cover["failures"])

    def test_equal_tokens_remain_rivals_even_when_geometry_is_equal(self):
        bundle, views, raw, marks = real_subset_fixture()
        rival = copy.deepcopy(bundle["proposals"][0])
        rival["ordinal"] = 7
        bundle["proposals"] = [bundle["proposals"][0], rival]
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result)
        self.assertEqual(result["supported_count"], 2)
        self.assertTrue(all(a["failures"] == ["not_strict_raw_subset"]
            for a in result["compatibility_audit"]))

    def test_incomplete_search_and_unknown_only_candidate_cannot_publish(self):
        bundle, views, raw, marks = real_subset_fixture()
        bundle["search_complete"] = False
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result)
        self.assertEqual(result["reason"], "incomplete_retained_candidate_search")
        bundle["search_complete"] = True
        bundle["proposals"] = [bundle["proposals"][1]]
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result)
        self.assertEqual(result["proposal_audit"][0]["state"], "unresolved")
        self.assertEqual(result["direct_covering_ordinals"], [])

    def test_detached_selection_or_grid_or_disabled_gate_is_invalid(self):
        source = real_subset_fixture()
        for problem in ("candidate", "row_binding", "step", "gate"):
            with self.subTest(problem=problem):
                bundle, views, raw, marks = copy.deepcopy(source)
                proposal = bundle["proposals"][0]
                finite = proposal["finite"]
                if problem == "candidate":
                    proposal["hypothesis"]["matches"][1]["candidate_index"] = 1
                elif problem == "row_binding":
                    views[1]["candidates"][0]["row_matches"].pop()
                elif problem == "step":
                    finite["evidence"]["step"] *= 2.
                else:
                    finite["ablations"]["geometric_gate"] = False
                with self.assertRaises(ValueError):
                    select_stroke_identity(bundle, views, raw, marks)


if __name__ == "__main__":
    unittest.main()
