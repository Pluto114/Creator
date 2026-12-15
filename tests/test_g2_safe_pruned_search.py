"""Eight small full-pair pruning checks; no saved inputs, GT, or inference."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_chain_support as chain  # noqa: E402
from creator_eval import rgb_safe_pruned_chain_support as safe  # noqa: E402
from creator_eval import rgb_stroke_chain_support as original  # noqa: E402
from creator_eval import rgb_stroke_seeded_chain_support as narrow  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_seeded_search import association_inputs, five_views, stroke_marks  # noqa: E402


def noisy_marked_views():
    frames, cameras = five_views()
    order = [1, 0, 3, 2, 4]
    frames, cameras = [frames[i] for i in order], [cameras[i] for i in order]
    for index, (frame, camera) in enumerate(zip(frames, cameras)):
        frame["view_id"] = camera["view_id"] = str(index)
    marks = stroke_marks(frames)
    # Marked cameras at x=-.3,+.3 have line errors +1,-1 px, still within the
    # original 1.2 px measured-row membership threshold. Unmarked lines are exact.
    for index, error in ((0, 1.), (3, -1.)):
        frames[index]["pool"]["candidates"][0]["line"][2] -= error
        frames[index]["pool_sha256"] = canonical_hash(frames[index]["pool"])
    return frames, cameras, marks


def supported_reference(lines, projections, ys, policy, supported, marked):
    result = chain._associate(lines, projections, ys, policy)
    if not result["search_complete"]:
        raise AssertionError("The exhaustive oracle must have sufficient budget")
    return sorted(signature for signature in result["assignments"]
                  if all(set(signature[view]) & set(supported[view]) for view in marked))


class SafePrunedSearchCounterexamples(unittest.TestCase):
    def test_original_unmarked_pair_recovers_chain_that_narrow_marked_seed_misses(self):
        frames, cameras, marks = noisy_marked_views()
        expected = original.build_context(frames, cameras, marks)
        omitted = narrow.build_context(frames, cameras, marks)
        retained = safe.build_context(frames, cameras, marks)
        self.assertEqual(expected["association"]["assignments"], [((0,),) * 5])
        self.assertEqual(omitted["association"]["assignments"], [])
        self.assertEqual(retained["association"]["assignments"], expected["association"]["assignments"])
        self.assertEqual(retained["association"]["attempted_pairs"], 10)
        self.assertGreater(retained["association"]["gate_rejected_pairs"], 0)
        self.assertTrue(chain.chain_support_mask([[0., 0., 3.]], retained)[0])

    def test_positive_assignments_preserve_neighbors_duplicates_and_original_inputs(self):
        for rods in ((-.3, .3), (0., 0.)):
            frames, cameras = five_views(rods)
            marks = stroke_marks(frames)
            before = canonical_hash(dict(frames=frames, cameras=cameras, marks=marks))
            with self.subTest(rods=rods):
                expected = original.build_context(frames, cameras, marks)
                actual = safe.build_context(frames, cameras, marks)
                self.assertEqual(actual["association"]["assignments"], expected["association"]["assignments"])
                self.assertEqual([r.shape[2] for r in actual["row_members"]], [2] * 5)
                for old_rows, new_rows in zip(expected["row_members"], actual["row_members"]):
                    np.testing.assert_array_equal(new_rows, old_rows)
                np.testing.assert_array_equal(
                    chain.chain_support_mask([[-.3, 0., 3.], [.3, 0., 3.], [0., 0., 3.]], actual),
                    chain.chain_support_mask([[-.3, 0., 3.], [.3, 0., 3.], [0., 0., 3.]], expected))
                if rods == (0., 0.):
                    self.assertEqual(actual["association"]["assignments"], [((0, 1),) * 5])
                self.assertEqual(canonical_hash(dict(frames=frames, cameras=cameras, marks=marks)), before)

    def test_gate_requires_same_candidate_across_every_mark_not_per_mark_union(self):
        frames, cameras = five_views((-.3, .3))
        marks = stroke_marks(frames)
        marks[-1]["xy"][0] = -frames[3]["pool"]["candidates"][1]["line"][2]
        expected = original.build_context(frames, cameras, marks)
        actual = safe.build_context(frames, cameras, marks)
        self.assertEqual(expected["association"]["assignments"], [])
        self.assertEqual(actual["association"]["assignments"], [])
        self.assertEqual(actual["association"]["supported_indices"][3], [])
        self.assertEqual(actual["association"]["full_match_pairs"], 0)
        self.assertTrue(actual["association"]["search_complete"])
        self.assertFalse(chain.chain_support_mask([[-.3, 0., 3.], [.3, 0., 3.]], actual).any())

    def test_unknown_marks_and_empty_pools_stay_unresolved_without_raw_fallback(self):
        for kind in ("unknown", "empty"):
            frames, cameras = five_views()
            marks = stroke_marks(frames)
            if kind == "unknown":
                marks[-1]["uncertainty_xy_px"] = [2., .5]
            else:
                for frame in frames:
                    frame["pool"]["candidates"] = []
                    frame["pool_sha256"] = canonical_hash(frame["pool"])
            with self.subTest(kind=kind):
                expected = original.build_context(frames, cameras, marks)
                actual = safe.build_context(frames, cameras, marks)
                self.assertEqual(actual["association"]["assignments"], expected["association"]["assignments"])
                self.assertEqual(actual["association"]["assignments"], [])
                self.assertEqual(actual["association"]["positive_support_state"], "unresolved")
                self.assertFalse(actual["association"]["target_identity_confirmed"])
                self.assertFalse(actual["association"]["fallback_to_raw_union"])
                self.assertEqual(actual["association"]["full_match_pairs"], 0)

    def test_gate_matches_original_median_nine_boundaries_and_keeps_full_signatures(self):
        frames, cameras = five_views()
        base_lines, projections, ys = association_inputs(frames, cameras)
        for offset in (1.5 - 1e-7, 1.5, 1.5 + 1e-7):
            lines = [line.copy() for line in base_lines]
            shifted = lines[0][0] + [0., 0., -offset]
            tilted = lines[0][0] + [0., .01, -1.]
            lines[0] = np.vstack((shifted, lines[0], tilted))
            supported = [[0, 2], [], [], [0], []]
            with self.subTest(offset=offset):
                expected = supported_reference(lines, projections, ys, chain.DEFAULTS, supported, [0, 3])
                actual = safe.associate_pruned(lines, projections, ys, None, supported, [0, 3])
                self.assertEqual(actual["assignments"], expected)
                self.assertTrue(actual["search_complete"])
                self.assertTrue(expected)
                # The supported subset is only a gate, never a replacement matching pool.
                self.assertTrue(any(1 in signature[0] for signature in actual["assignments"]))

    def test_enumeration_limit_is_explicit_and_legacy_pair_budget_is_only_reference(self):
        frames, cameras = five_views()
        lines, projections, ys = association_inputs(frames, cameras)
        supported = [[0], [], [], [0], []]
        self.assertEqual(safe.EXECUTION_DEFAULTS,
                         dict(maximum_enumerated_pairs=1000000, maximum_full_match_pairs=500000))
        legacy_small = {**chain.DEFAULTS, "maximum_pairs": 1}
        self.assertEqual(chain._associate(lines, projections, ys, legacy_small)["reason"], "pair_budget_exceeded")
        completed = safe.associate_pruned(lines, projections, ys, legacy_small, supported, [0, 3])
        self.assertTrue(completed["search_complete"])
        self.assertEqual(completed["raw_pair_count"], 10)
        self.assertEqual(completed["policy"]["maximum_pairs"], 1)
        self.assertFalse(completed["equivalent_legacy_budget_behavior"])
        stopped = safe.associate_pruned(lines, projections, ys, None, supported, [0, 3],
            dict(maximum_enumerated_pairs=9, maximum_full_match_pairs=500000))
        self.assertEqual(stopped["reason"], "enumeration_budget_exceeded")
        self.assertEqual(stopped["attempted_pairs"], 0)
        self.assertEqual(stopped["assignments"], [])
        self.assertFalse(stopped["search_complete"])
        self.assertTrue(stopped["fallback_to_raw_union"])

    def test_full_matching_and_survivor_chain_limits_discard_partial_assignments(self):
        frames, cameras = five_views((-.3, .3))
        lines, projections, ys = association_inputs(frames, cameras)
        supported = [[0, 1], [], [], [0, 1], []]
        full = safe.associate_pruned(lines, projections, ys, None, supported, [0, 3],
            dict(maximum_enumerated_pairs=1000000, maximum_full_match_pairs=1))
        chains = safe.associate_pruned(lines, projections, ys,
            {**chain.DEFAULTS, "maximum_chains": 1}, supported, [0, 3])
        for result, reason in ((full, "full_match_budget_exceeded"), (chains, "chain_budget_exceeded")):
            with self.subTest(reason=reason):
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["assignments"], [])
                self.assertFalse(result["search_complete"])
                self.assertTrue(result["fallback_to_raw_union"])

    def test_degenerate_planes_and_batching_do_not_create_or_drop_positive_chains(self):
        frames, cameras, marks = noisy_marked_views()
        for size in (1, 7, 512):
            policy = {**chain.DEFAULTS, "batch_size": size}
            with self.subTest(batch_size=size):
                expected = original.build_context(frames, cameras, marks, policy)
                actual = safe.build_context(frames, cameras, marks, policy)
                self.assertEqual(actual["association"]["assignments"], expected["association"]["assignments"])
        lines, projections, ys = association_inputs(*five_views())
        lines = [lines[0].copy() for _ in lines]
        projections = [projections[0].copy() for _ in projections]
        before = copy.deepcopy(lines + projections)
        result = safe.associate_pruned(lines, projections, ys, None, [[0], [], [], [0], []], [0, 3])
        self.assertEqual(result["attempted_pairs"], 10)
        self.assertEqual(result["nondegenerate_pairs"], 0)
        self.assertEqual(result["full_match_pairs"], 0)
        self.assertEqual(result["assignments"], [])
        self.assertTrue(result["search_complete"])
        for value, previous in zip(lines + projections, before):
            np.testing.assert_array_equal(value, previous)


if __name__ == "__main__":
    unittest.main()
