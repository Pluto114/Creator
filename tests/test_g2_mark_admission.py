"""Seven analytic measured-band admission contracts; no saved experiment reads."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_mark_admissibility_readout as admission  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def measured_context():
    views, anchors = [], []
    for index in (0, 1):
        intrinsic = np.eye(3)
        intrinsic[0, 2] = index
        extrinsic = np.c_[np.eye(3), [-float(index), 0., 0.]]
        views.append(dict(view_id=str(index), K_index=intrinsic, world_to_camera_cv=extrinsic,
                          left=np.full((6, 1), 318.5), right=np.full((6, 1), 320.5)))
        anchors.extend(dict(view_id=str(index), xy=[319.5, y], uncertainty_xy_px=[.5, 0.])
                       for y in (1., 4.))
    return dict(views=views, association=dict(anchors=anchors))


def parent_graph(x=319.5, compact=True, segments=None):
    if segments is None:
        segments = [[[x, .5, 1.], [x, 4.5, 1.]]]
    selected = dict(source="actual_fixture", graph=dict(model=dict(
        centroid=[x, 0., 1.], direction=[0., 1., 0.])))
    graph = dict(state="complete", reason=None, segments=segments, components=len(segments),
                 selected_candidate=0, selected_source="actual_fixture", selected_band_score={"rank": 1})
    graph["selected_readout" if compact else "readouts"] = selected if compact else [selected]
    return graph


class MarkAdmissionContracts(unittest.TestCase):
    def test_full_and_compact_graphs_keep_exact_admitted_coordinates_and_inputs(self):
        context = measured_context()
        for compact in (False, True):
            graph = parent_graph(compact=compact)
            before = canonical_hash(dict(graph=graph, context=context))
            with self.subTest(compact=compact):
                result = admission.admit_graph(graph, context)
                self.assertEqual(result["axis_admission"]["status"], "admitted")
                np.testing.assert_array_equal(result["segments"], graph["segments"])
                self.assertEqual(canonical_hash(dict(graph=graph, context=context)), before)
                result["segments"][0][0][1] = -999.
                self.assertEqual(graph["segments"][0][0][1], .5)

    def test_late_mark_other_view_or_unresolved_projection_abstains_without_reselection(self):
        for bad_view in (0, 1):
            context = measured_context()
            # Still encloses the unchanged mark, but excludes the selected x=320.25 axis.
            context["views"][bad_view]["right"][4, 0] = 320.
            graph = parent_graph(320.25)
            graph["readouts"] = [copy.deepcopy(graph["selected_readout"]),
                                 parent_graph()["selected_readout"]]
            before = canonical_hash(graph)
            with self.subTest(bad_view=bad_view):
                result = admission.admit_graph(graph, context)
                receipt = result["axis_admission"]
                self.assertEqual(receipt["status"], "abstained")
                self.assertEqual(sum(row["state"] == "contradicted" for row in receipt["band_audit"]), 1)
                self.assertEqual(result["state"], "complete")
                self.assertEqual(result["components"], 0)
                self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))
                self.assertIsNone(result["selected_candidate"])
                self.assertIsNone(result["selected_readout"])
                self.assertEqual(receipt["parent_selected_actual_readout"], graph["selected_readout"])
                self.assertEqual(canonical_hash(graph), before)
        graph = parent_graph(segments=[[[319., 2., 1.], [320., 2., 1.]]])
        graph["selected_readout"]["graph"]["model"].update(centroid=[319.5, 2., 1.], direction=[1., 0., 0.])
        result = admission.admit_graph(graph, measured_context())
        self.assertEqual(result["axis_admission"]["status"], "abstained")
        self.assertTrue(all(row["state"] == "unresolved" for row in result["axis_admission"]["band_audit"]))
        self.assertEqual(result["reason"], "selected_axis_mark_projection_unresolved")

    def test_axis_inside_measured_band_need_not_equal_mark_or_band_center(self):
        graph = parent_graph(320.25)
        result = admission.admit_graph(graph, measured_context())
        self.assertEqual(result["axis_admission"]["status"], "admitted")
        self.assertTrue(all(row["projected_x"] == 320.25 for row in result["axis_admission"]["band_audit"]))
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        self.assertNotEqual(result["segments"][0][0][0], 319.5)

    def test_only_machine_scale_margin_is_allowed_at_each_original_band_boundary(self):
        projection = np.c_[np.eye(3), np.zeros(3)]
        for center in (0., 319.5, 1e6):
            left, right = center - 1., center + 1.
            bands = [dict(view_id=str(i), row=float(i), left=left, right=right, projection=projection)
                     for i in (0, 1)]
            for boundary, sign in ((left, -1.), (right, 1.)):
                near = np.nextafter(boundary, sign * np.inf)
                far = boundary + sign * 128 * np.finfo(float).eps * max(1., abs(boundary))
                for x, expected in ((boundary, "supported"), (near, "supported"), (far, "contradicted")):
                    with self.subTest(center=center, boundary=boundary, x=x):
                        audit = admission.axis_band_audit(dict(centroid=[x, 0., 1.], direction=[0., 1., 0.]), bands)
                        self.assertEqual([row["state"] for row in audit], [expected, expected])

    def test_nonempty_output_requires_valid_selected_model_and_collinear_geometry(self):
        for bad_model in (None, {}, {"centroid": [319.5, 0., 1.]},
                          dict(centroid=[np.nan, 0., 1.], direction=[0., 1., 0.]),
                          dict(centroid=[319.5, 0., 1.], direction=[0., 0., 0.])):
            graph = parent_graph()
            graph["selected_readout"]["graph"]["model"] = bad_model
            with self.subTest(model=bad_model), self.assertRaises(ValueError):
                admission.admit_graph(graph, measured_context())
        for mode in ("missing_selection", "boolean_selection", "missing_readout", "out_of_range", "not_collinear"):
            graph = parent_graph(compact=mode != "out_of_range")
            if mode == "missing_selection":
                graph["selected_candidate"] = None
            elif mode == "boolean_selection":
                graph["selected_candidate"] = True
            elif mode == "missing_readout":
                graph["selected_readout"] = None
            elif mode == "out_of_range":
                graph["selected_candidate"] = 5
            else:
                graph["segments"][0][1][0] += .01
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                admission.admit_graph(graph, measured_context())

    def test_empty_and_unavailable_parents_are_preserved_without_context_or_model_access(self):
        for state in ("complete", "error", "unmeasurable"):
            graph = dict(state=state, reason="original_reason", segments=[], components=0,
                         selected_candidate=None, selected_readout=None)
            with self.subTest(state=state), \
                    patch.object(admission, "foreground_bands", side_effect=AssertionError("unexpected context access")) as bands, \
                    patch.object(admission, "axis_band_audit", side_effect=AssertionError("unexpected model access")) as audit:
                result = admission.admit_graph(graph, object())
                receipt = result.pop("axis_admission")
                self.assertEqual(result, graph)
                self.assertEqual(receipt["status"], "parent_empty" if state == "complete" else "parent_unavailable")
                self.assertIsNone(receipt["accepted"])
                self.assertFalse(receipt["abstained"])
                bands.assert_not_called()
                audit.assert_not_called()

    def test_admitted_collinear_fragments_retain_gaps_and_endpoints_without_recovery(self):
        segments = [[[319.5, .5, 1.], [319.5, 1.5, 1.]],
                    [[319.5, 3.5, 1.], [319.5, 4.5, 1.]]]
        graph = parent_graph(segments=segments)
        result = admission.admit_graph(graph, measured_context())
        self.assertEqual(result["axis_admission"]["status"], "admitted")
        self.assertEqual(result["components"], 2)
        np.testing.assert_array_equal(result["segments"], segments)
        self.assertEqual(result["segments"][1][0][1] - result["segments"][0][1][1], 2.)
        self.assertEqual(result["axis_admission"]["removed_length_m"], 0.)


if __name__ == "__main__":
    unittest.main()
