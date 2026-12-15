"""Six small RGB-stroke proposal counterexamples; no saved data or model runs."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_chain_support as chain  # noqa: E402
from creator_eval import rgb_stroke_seeded_chain_support as seeded  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_rgb_chain_support import fixture  # noqa: E402


def five_views(xs=(0.,)):
    frames, cameras = fixture(xs)
    frame, camera = copy.deepcopy(frames[-1]), copy.deepcopy(cameras[-1])
    frame["view_id"] = camera["view_id"] = "4"
    # Move the fifth camera from x=.9 to x=1.5; the rods remain at z=3.
    camera["world_to_camera_cv"][0][3] = -1.5
    for candidate in frame["pool"]["candidates"]:
        candidate["line"][2] += 20.
    for row in frame["observations"]["rows"]:
        for band in row["candidates"]:
            band["center_x"] -= 20.
            band["left_edge"]["x"] -= 20.
            band["right_edge"]["x"] -= 20.
    frame["pool_sha256"] = canonical_hash(frame["pool"])
    frame["observation_sha256"] = canonical_hash(frame["observations"])
    return frames + [frame], cameras + [camera]


def stroke_marks(frames):
    return [dict(view_id=frame["view_id"], rgb_sha256=frame["rgb_sha256"],
                 xy=[-frame["pool"]["candidates"][0]["line"][2], y],
                 uncertainty_xy_px=[.5, .5])
            for frame in (frames[0], frames[3]) for y in (100., 120.)]


def association_inputs(frames, cameras):
    lines = [np.asarray([c["line"] for c in frame["pool"]["candidates"]], float).reshape(-1, 3)
             for frame in frames]
    projections = [np.asarray(camera["K_index"]) @ np.asarray(camera["world_to_camera_cv"])
                   for camera in cameras]
    return lines, projections, [np.linspace(60., 140., 9) for _ in frames]


class SeededSearchCounterexamples(unittest.TestCase):
    def test_marked_rod_keeps_full_five_view_matching_and_four_view_requirement(self):
        frames, cameras = five_views((-.3, .3))
        marks = stroke_marks(frames)
        before = canonical_hash(dict(frames=frames, cameras=cameras, marks=marks))
        context = seeded.build_context(frames, cameras, marks)
        association = context["association"]
        self.assertEqual(association["seed_indices"], [[0], [], [], [0], []])
        self.assertEqual(association["pool_counts"], [2] * 5)
        self.assertEqual(association["assignments"], [((0,),) * 5])
        self.assertEqual(association["raw_pair_count"], 40)
        self.assertEqual(association["seed_pair_count"], 1)
        self.assertEqual([rows.shape[2] for rows in context["row_members"]], [2] * 5)
        np.testing.assert_array_equal(
            chain.chain_support_mask([[-.3, 0., 3.], [.3, 0., 3.]], context), [True, False])
        self.assertEqual(canonical_hash(dict(frames=frames, cameras=cameras, marks=marks)), before)
        # Two marked views plus one unmarked view cannot satisfy the original four-view gate.
        for index in (2, 4):
            frames[index]["pool"]["candidates"] = []
            frames[index]["pool_sha256"] = canonical_hash(frames[index]["pool"])
        insufficient = seeded.build_context(frames, cameras, marks)
        self.assertEqual(insufficient["association"]["policy"]["minimum_chain_views"], 4)
        self.assertEqual(insufficient["association"]["assignments"], [])
        self.assertFalse(chain.chain_support_mask([[-.3, 0., 3.]], insufficient)[0])

    def test_every_mark_in_a_view_must_support_the_same_seed_candidate(self):
        frames, cameras = five_views((-.3, .3))
        marks = stroke_marks(frames)
        # The first mark supports rod 0, but the later mark supports the adjacent rod.
        marks[-1]["xy"][0] = -frames[3]["pool"]["candidates"][1]["line"][2]
        context = seeded.build_context(frames, cameras, marks)
        association = context["association"]
        self.assertEqual(association["seed_indices"], [[0], [], [], [], []])
        self.assertEqual(association["seed_pair_count"], 0)
        self.assertEqual(association["assignments"], [])
        np.testing.assert_array_equal(
            chain.chain_support_mask([[-.3, 0., 3.], [.3, 0., 3.]], context), [False, False])

    def test_unknown_or_partly_covered_mark_never_becomes_positive_seed_support(self):
        for kind in ("unobserved_row", "uncertainty_exceeds_band"):
            frames, cameras = five_views()
            marks = stroke_marks(frames)
            if kind == "unobserved_row":
                row = next(row for row in frames[3]["observations"]["rows"] if row["y"] == 120)
                row.update(status="unknown", candidates=[])
                frames[3]["observation_sha256"] = canonical_hash(frames[3]["observations"])
            else:
                marks[-1]["uncertainty_xy_px"] = [2., .5]
            with self.subTest(kind=kind):
                context = seeded.build_context(frames, cameras, marks)
                association = context["association"]
                audit = association["seed_selection_audit"][3]["marks"][-1]
                self.assertEqual(audit["candidate_states"], ["unresolved"])
                self.assertEqual(association["seed_indices"][3], [])
                self.assertEqual(association["positive_support_state"], "unresolved")
                self.assertFalse(chain.chain_support_mask([[0., 0., 3.]], context)[0])

    def test_empty_pools_are_complete_empty_proposals_without_positive_or_identity_claim(self):
        frames, cameras = five_views()
        marks = stroke_marks(frames)
        for frame in frames:
            frame["pool"]["candidates"] = []
            frame["pool_sha256"] = canonical_hash(frame["pool"])
        context = seeded.build_context(frames, cameras, marks)
        association = context["association"]
        self.assertTrue(association["search_complete"])
        self.assertFalse(association["fallback_to_raw_union"])
        self.assertFalse(association["target_identity_confirmed"])
        self.assertFalse(association["equivalent_to_all_pair_search"])
        self.assertEqual(association["seed_pair_count"], 0)
        self.assertEqual(association["assignments"], [])
        self.assertEqual(association["identity_state"], "unresolved")
        self.assertEqual(association["positive_support_state"], "unresolved")
        self.assertFalse(chain.chain_support_mask([[0., 0., 3.]], context)[0])

    def test_unchanged_budget_applies_to_seed_pairs_and_never_accepts_partial_overflow(self):
        frames, cameras = five_views()
        lines, projections, ys = association_inputs(frames, cameras)
        lines[0] = np.repeat(lines[0], 708, axis=0)
        lines[1] = np.repeat(lines[1], 708, axis=0)
        policy = dict(chain.DEFAULTS)
        self.assertEqual(policy["maximum_pairs"], 500000)
        selected = seeded.associate_seeded(lines, projections, ys, policy, [[0], [0], [], [], []])
        self.assertGreater(selected["raw_pair_count"], 500000)
        self.assertEqual(selected["attempted_pairs"], 1)
        self.assertTrue(selected["search_complete"])
        self.assertEqual(selected["chain_count"], 1)
        overflow = seeded.associate_seeded(
            lines, projections, ys, policy, [list(range(708)), list(range(708)), [], [], []])
        self.assertEqual(overflow["reason"], "seed_pair_budget_exceeded")
        self.assertEqual(overflow["seed_pair_count"], 501264)
        self.assertEqual(overflow["attempted_pairs"], 0)
        self.assertEqual(overflow["assignments"], [])
        self.assertFalse(overflow["search_complete"])
        self.assertTrue(overflow["fallback_to_raw_union"])
        self.assertEqual(policy, chain.DEFAULTS)

    def test_degenerate_seed_planes_do_not_invent_a_three_dimensional_chain(self):
        frames, cameras = five_views()
        lines, projections, ys = association_inputs(frames, cameras)
        lines[3] = lines[0].copy()
        projections[3] = projections[0].copy()
        before = [value.copy() for value in lines + projections]
        result = seeded.associate_seeded(lines, projections, ys, None, [[0], [], [], [0], []])
        self.assertEqual(result["attempted_pairs"], 1)
        self.assertEqual(result["nondegenerate_pairs"], 0)
        self.assertEqual(result["assignments"], [])
        self.assertTrue(result["search_complete"])
        self.assertFalse(result["fallback_to_raw_union"])
        for expected, actual in zip(before, lines + projections):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
