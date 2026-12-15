"""Component-level seed ownership for existing finite reader output."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval import seeded_occupancy_components as seeded  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_mark_admission import parent_graph  # noqa: E402
from test_g2_quantized_band_admission import raw_context  # noqa: E402

MODEL = dict(centroid=[0., 0., 0.], direction=[0., 1., 0.])


def segment(a, b, x=0., z=0.):
    return [[x, a, z], [x, b, z]]


def admitted(source, compact=True):
    # Construct analytic selected-readout metadata before establishing the
    # quantized parent receipt, so that its segment and model bindings agree.
    output = [segment(.5, 1.5, 319.5, 1.), segment(3.5, 4.5, 319.5, 1.)]
    occupied = [segment(.25, 1.75, 319.5, 1.), segment(3.25, 4.75, 319.5, 1.)]
    seeds = np.array([[319.5, .75, 1.]])
    points = np.array([[319.5, y, 1.] for y in (.25, .75, 1.75, 3.25, 4.75)])
    graph = parent_graph(segments=output, compact=compact)
    graph["selected_source"] = source
    readout = graph["selected_readout"] if compact else graph["readouts"][0]
    readout.update(source=source, actual_point_count=len(points), actual_points_sha256=canonical_hash(points),
        support_set_sha256=canonical_hash(seeds) if source == "fixed_seed_expansion" else None)
    readout["graph"].update(segments=occupied, components=2)
    return admission.admit_graph(graph, raw_context()), seeds


class SeededOccupancyContracts(unittest.TestCase):
    def test_three_islands_keep_only_the_component_with_original_seeds(self):
        occupied = [segment(-4., -3.), segment(0., 4.), segment(7., 8.)]
        parent = np.array([segment(-3.8, -3.2), segment(.2, 3.7), segment(7.4, 7.8)])
        seeds = np.array([[0., .5, 0.], [0., 2., 0.]])
        result = seeded.select_seeded_segments(parent, occupied, seeds, MODEL)
        self.assertEqual(result["kept_indices"], [1])
        self.assertEqual(result["parent_component_indices"], [0, 1, 2])
        self.assertEqual([a["seed_count"] for a in result["component_audit"]], [0, 2, 0])
        np.testing.assert_array_equal(result["segments"], parent[[1]])

    def test_rgb_split_pieces_inherit_the_same_seed_in_their_occupied_component(self):
        occupied = [segment(0., 6.)]
        parent = np.array([segment(.2, 1.), segment(3., 4.), segment(5., 5.8)])
        # The seed lies in the parent occupancy, inside none of the RGB pieces.
        result = seeded.select_seeded_segments(parent, occupied, [[0., 2., 0.]], MODEL)
        self.assertEqual(result["kept_indices"], [0, 1, 2])
        self.assertEqual(result["parent_component_indices"], [0, 0, 0])
        self.assertEqual(result["component_audit"][0]["child_count"], 3)
        np.testing.assert_array_equal(result["segments"], parent)

    def test_true_seedless_component_is_discarded_until_it_has_its_own_seed(self):
        occupied = [segment(0., 1.), segment(2., 4.)]
        parent = [segment(.2, .8), segment(2.1, 3.9)]
        original = seeded.select_seeded_segments(parent, occupied, [[0., .5, 0.]], MODEL)
        self.assertEqual(original["kept_indices"], [0])
        # Both pieces are stipulated target geometry. The altered seed set
        # changes only the second decision, without a new axis or endpoint.
        extra = seeded.select_seeded_segments(parent, occupied, [[0., .5, 0.], [0., 3., 0.]], MODEL)
        self.assertEqual(extra["kept_indices"], [0, 1])
        np.testing.assert_array_equal(extra["segments"], parent)

    def test_reversed_components_positive_gap_and_endpoint_roundoff(self):
        occupied = [segment(2., 1.02), segment(1., 0.)]
        parent = [segment(.9, .1), segment(1.9, 1.1)]
        for direction in ([0., 1., 0.], [0., -7., 0.]):
            with self.subTest(direction=direction):
                model = dict(MODEL, direction=direction)
                right = seeded.select_seeded_segments(parent, occupied, [[0., 1.02, 0.]], model)
                self.assertEqual(right["kept_indices"], [1])
                np.testing.assert_array_equal(right["segments"], [parent[1]])
                left = seeded.select_seeded_segments(parent, occupied, [[0., np.nextafter(1., 2.), 0.]], model)
                self.assertEqual(left["kept_indices"], [0])
                np.testing.assert_array_equal(left["segments"], [parent[0]])

    def test_seed_projection_uses_original_axis_coordinate_even_when_seed_is_off_axis(self):
        occupied = [segment(0., 2.), segment(4., 5.)]
        parent = [segment(.5, 1.5), segment(4.2, 4.8)]
        near = seeded.select_seeded_segments(parent, occupied, [[0., 1., 0.]], MODEL)
        far = seeded.select_seeded_segments(parent, occupied, [[100., 1., -200.]], MODEL)
        self.assertEqual(far["kept_indices"], [0])
        np.testing.assert_array_equal(near["segments"], far["segments"])

    def test_outside_multiple_or_noncollinear_original_owners_are_invalid(self):
        for problem in ("overlapping", "crosses_gap", "outside", "output_off_axis", "occupied_off_axis",
                "seed_in_gap", "bad_seed"):
            occupied = [segment(0., 1.), segment(2., 3.)]
            parent = [segment(.2, .8)]
            seeds = [[0., .5, 0.]]
            if problem == "overlapping":
                occupied = [segment(0., 2.), segment(1., 3.)]
                parent = [segment(1.1, 1.8)]
            elif problem == "crosses_gap":
                parent = [segment(.5, 2.5)]
            elif problem == "outside":
                parent = [segment(4., 5.)]
            elif problem == "output_off_axis":
                parent = [segment(.2, .8, x=.1)]
            elif problem == "occupied_off_axis":
                occupied[0] = segment(0., 1., x=.1)
            elif problem == "seed_in_gap":
                seeds[0][1] = 1.5
            else:
                seeds[0][1] = np.nan
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                seeded.select_seeded_segments(parent, occupied, seeds, MODEL)

    def test_full_stroke_empty_and_unavailable_bypass_seed_operation(self):
        for compact in (True, False):
            graph, _ = admitted("full_stroke", compact)
            before = canonical_hash(graph)
            with self.subTest(compact=compact), patch.object(seeded, "select_seeded_segments",
                    side_effect=AssertionError("unexpected seed operation")):
                result = seeded.filter_graph(graph)
                np.testing.assert_array_equal(result["segments"], graph["segments"])
                self.assertEqual(result["seeded_occupancy"]["status"], "full_stroke_passthrough")
                self.assertEqual(result["axis_admission"], graph["axis_admission"])
                self.assertEqual(canonical_hash(graph), before)
        for state in ("complete", "error", "unmeasurable"):
            graph = dict(state=state, segments=[], reason="old", components=0)
            with self.subTest(state=state), patch.object(seeded, "select_seeded_segments",
                    side_effect=AssertionError("unexpected seed operation")):
                result = seeded.filter_graph(graph)
                self.assertEqual(result["state"], state)
                self.assertEqual(result["reason"], "old")
                self.assertEqual(len(result["segments"]), 0)

    def test_expanded_graph_binds_the_original_admitted_geometry_and_selected_model(self):
        source, seeds = admitted("fixed_seed_expansion")
        before = canonical_hash(dict(graph=source, seeds=seeds))
        result = seeded.filter_graph(source, seeds)
        np.testing.assert_array_equal(result["segments"], source["segments"][:1])
        self.assertEqual(result["components"], 1)
        self.assertEqual(result["seeded_occupancy"]["status"], "filtered")
        self.assertEqual(result["axis_admission"], source["axis_admission"])
        np.asarray(result["segments"])[0, 0, 0] += 1.
        self.assertEqual(canonical_hash(dict(graph=source, seeds=seeds)), before)
        for problem in ("axis", "unadmitted", "parent_geometry"):
            graph = copy.deepcopy(source)
            if problem == "axis":
                graph["selected_readout"]["graph"]["model"]["centroid"][0] += .1
            elif problem == "unadmitted":
                graph["axis_admission"]["status"] = "abstained"
            else:
                graph["segments"][0][0][1] += .1
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                seeded.filter_graph(graph, seeds)


if __name__ == "__main__":
    unittest.main()
