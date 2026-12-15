"""Focused contracts for seed-only fitting with unchanged actual occupancy."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval import seed_anchored_axis as anchored  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_mark_admission import parent_graph  # noqa: E402
from test_g2_quantized_band_admission import raw_context  # noqa: E402

VOXEL = .0625
ORIGIN = np.zeros(3)


def line(ys, x=0., z=0.):
    ys = np.asarray(ys, float)
    return np.c_[np.full(len(ys), x), ys, np.full(len(ys), z)]


def seeded_line():
    return line(np.arange(8) / 8)


def bound_parent(seed_x=319.75, source="fixed_seed_expansion", compact=True):
    context = raw_context()
    context["association"].update(fallback_to_raw_union=False, assignments=[((0,), (0,))])
    context["sha256"] = canonical_hash(context["association"])
    seeds = line(np.arange(9) / 2 + .5, x=seed_x, z=1.)
    actual = np.concatenate((seeds, line(np.arange(9) / 2 + .5, x=319.5, z=1.)))
    graph = parent_graph(compact=compact)
    graph.update(selected_source=source, voxel_size=.25, origin=[0., 0., 0.],
        chain_context_sha256=context["sha256"])
    selected = graph["selected_readout"] if compact else graph["readouts"][0]
    selected.update(source=source, actual_point_count=len(actual),
        actual_points_sha256=canonical_hash(actual), support_set_sha256="bound-original-seeds")
    return admission.admit_graph(graph, context), seeds, actual, context


def unchanged_clip(segments, context, minimum_length):
    # Used only by graph/admission contracts, not by geometric support tests.
    return dict(segments=np.asarray(segments).copy())


class SeedAnchoredAxisContracts(unittest.TestCase):
    def test_expanded_mass_and_order_cannot_rotate_or_translate_original_seed_axis(self):
        seeds = seeded_line()
        before = seeds.copy()
        reference = anchored.anchored_axis(seeds, seeds, VOXEL, ORIGIN)
        neighbor = line(np.linspace(-2., 3., 201), x=.10)
        actual = np.concatenate((neighbor, seeds, neighbor[::-1]))
        original_actual = actual.copy()
        result = anchored.anchored_axis(seeds, actual, VOXEL, ORIGIN)
        np.testing.assert_array_equal(result["model"]["centroid"], reference["model"]["centroid"])
        np.testing.assert_array_equal(result["model"]["direction"], reference["model"]["direction"])
        self.assertEqual(result["model"]["point_count"], len(seeds))
        np.testing.assert_array_equal(result["model"]["direction"], [0., 1., 0.])
        np.testing.assert_array_equal(seeds, before)
        np.testing.assert_array_equal(actual, original_actual)

    def test_distant_finite_fragment_is_retained_without_requiring_a_seed_inside_it(self):
        seeds = seeded_line()
        far_fragment = line([4., 4.125, 4.25])
        result = anchored.anchored_axis(seeds, np.concatenate((seeds, far_fragment)), VOXEL, ORIGIN)
        self.assertEqual(result["components"], 2)
        np.testing.assert_allclose(result["segments"][1], [[0., 3.9375, 0.], [0., 4.25, 0.]], atol=1e-14)
        self.assertGreater(result["segments"][1, 0, 1], seeds[:, 1].max())
        self.assertEqual(result["segments"][0, 0, 1], seeds[:, 1].min())
        self.assertEqual(result["segments"][-1, 1, 1], far_fragment[:, 1].max())

    def test_positive_unobserved_gap_remains_between_two_seed_supported_fragments(self):
        seeds = np.concatenate((seeded_line(), line(np.arange(8) / 8 + 3.)))
        result = anchored.anchored_axis(seeds, seeds, VOXEL, ORIGIN)
        self.assertEqual(result["components"], 2)
        bounds = np.sort(result["segments"][:, :, 1], axis=1)
        self.assertAlmostEqual(bounds[1, 0] - bounds[0, 1], 2.)
        for y in (1.25, 2., 2.75):
            self.assertFalse(np.any((bounds[:, 0] <= y) & (y <= bounds[:, 1])))

    def test_nearby_parallel_distractor_can_still_create_false_axial_occupancy(self):
        # The added points are stipulated to belong to another parallel rod.
        # At 1.6v they also lie within the historical 2v seed expansion tube.
        seeds = seeded_line()
        foreign = line([3., 3.125, 3.25], x=.10)
        result = anchored.anchored_axis(seeds, np.concatenate((seeds, foreign)), VOXEL, ORIGIN)
        self.assertEqual(result["components"], 2)
        np.testing.assert_allclose(result["segments"][1, :, 0], 0., atol=1e-14)
        self.assertGreater(result["segments"][1, 0, 1], 2.)
        self.assertFalse(anchored.POLICY["seed_identity_is_physical_proof"])

    def test_too_few_or_isotropic_seeds_cannot_borrow_axis_eligibility_from_expansion(self):
        invalid_seeds = {
            "too_few": line([0., .125]),
            "isotropic": np.concatenate((np.eye(3), -np.eye(3))),
        }
        for label, seeds in invalid_seeds.items():
            actual = np.concatenate((seeds, line(np.linspace(-10., 10., 401))))
            with self.subTest(label=label):
                result = anchored.anchored_axis(seeds, actual, VOXEL, ORIGIN)
                self.assertEqual(result["components"], 0)
                self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))
                self.assertIsNone(result["model"])
                self.assertIn("too_few_points" if label == "too_few" else "ambiguous_principal_axis",
                    result["reason"])

    def test_original_point_and_admitted_parent_bindings_fail_before_rebuilding(self):
        original, seeds, actual, context = bound_parent()
        for problem in ("actual_value", "actual_order", "actual_count", "parent_geometry",
                "parent_model", "parent_acceptance", "context_identity"):
            graph, points, local = copy.deepcopy(original), actual.copy(), copy.deepcopy(context)
            if problem == "actual_value":
                points[-1, 0] += .01
            elif problem == "actual_order":
                points = points[::-1]
            elif problem == "actual_count":
                points = points[:-1]
            elif problem == "parent_geometry":
                graph["segments"][0][0][1] += .01
            elif problem == "parent_model":
                graph["selected_readout"]["graph"]["model"]["centroid"][0] += .01
            elif problem == "parent_acceptance":
                graph["axis_admission"]["accepted"] = False
            else:
                local["sha256"] = "different-context"
            with self.subTest(problem=problem), patch.object(anchored, "anchored_axis",
                    side_effect=AssertionError("binding must precede fit")), self.assertRaises(ValueError):
                anchored.rebuild_graph(graph, seeds, points, local)

    def test_full_stroke_and_empty_graphs_bypass_fit_context_clip_and_admission(self):
        graphs = [bound_parent(source="full_stroke", compact=compact)[0] for compact in (True, False)]
        graphs += [dict(state=state, reason="original", segments=[], components=0)
                   for state in ("complete", "error", "unmeasurable")]
        for graph in graphs:
            before = canonical_hash(graph)
            with self.subTest(state=graph["state"], count=graph["components"]), \
                    patch.object(anchored, "anchored_axis", side_effect=AssertionError("unexpected fit")), \
                    patch.object(anchored.cells, "clip_segments", side_effect=AssertionError("unexpected clip")), \
                    patch.object(anchored.admission, "admit_graph", side_effect=AssertionError("unexpected audit")):
                result = anchored.rebuild_graph(graph)
                receipt = result.pop("seed_axis")
                self.assertEqual(canonical_hash(result), before)
                self.assertEqual(canonical_hash(graph), before)
                self.assertEqual(receipt["seed_axis_fit_calls"], 0)
                self.assertEqual(receipt["rgb_clip_calls"], 0)
                self.assertEqual(receipt["admission_calls"], 0)

    def test_changed_seed_axis_receives_fresh_real_quantized_admission(self):
        for compact in (True, False):
            for x, accepted in ((319.75, True), (321.25, False)):
                graph, seeds, actual, context = bound_parent(x, compact=compact)
                original = canonical_hash(dict(graph=graph, seeds=seeds, actual=actual, context=context))
                self.assertTrue(graph["axis_admission"]["accepted"])
                with self.subTest(compact=compact, x=x), \
                        patch.object(anchored.cells, "clip_segments", side_effect=unchanged_clip) as clip:
                    result = anchored.rebuild_graph(graph, seeds, actual, context)
                clip.assert_called_once()
                receipt, new_admission = result["seed_axis"], result["axis_admission"]
                self.assertEqual(receipt["admission_calls"], 1)
                self.assertEqual(receipt["seed_axis_fit_calls"], 1)
                self.assertEqual(new_admission["accepted"], accepted)
                self.assertTrue(receipt["parent_axis_admission"]["accepted"])
                self.assertTrue(all(abs(a["projected_x"] - x) < 1e-10 for a in new_admission["band_audit"]))
                self.assertEqual(receipt["status"], "refit_admitted" if accepted else "refit_abstained")
                self.assertEqual(canonical_hash(dict(graph=graph, seeds=seeds, actual=actual, context=context)), original)
                if accepted:
                    np.testing.assert_allclose(np.asarray(result["segments"])[:, :, 0], x, atol=1e-12)
                else:
                    self.assertEqual(result["components"], 0)
                    self.assertIsNone(result["selected_candidate"])
                    self.assertIsNone(result["selected_readout"])


if __name__ == "__main__":
    unittest.main()
