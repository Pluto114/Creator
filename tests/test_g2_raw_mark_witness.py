"""Analytic pixel-band witnesses; no cameras, geometry or fits are invoked."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_raw_mark_witness as witness  # noqa: E402


def fixture():
    views, frames = [], []
    for vi in range(2):
        rgb = ("a" if vi == 0 else "b") * 64
        rows = [dict(y=y, candidates=[dict(left_edge=dict(x=4.), right_edge=dict(x=6.)),
                                     dict(left_edge=dict(x=12.), right_edge=dict(x=14.))])
                for y in (10, 11, 12)]
        views.append(dict(view_id=str(vi), rgb_sha256=rgb, size_wh=[30, 30],
            candidates=[dict(row_matches=[[ri, ci, 0.] for ri in range(3)]) for ci in range(2)]))
        frames.append(dict(view_id=str(vi), rgb_sha256=rgb, observations=dict(rows=rows)))
    hypothesis = dict(supporting_views=[0], support_view_count=1,
                      matches=[dict(candidate_index=1), dict(candidate_index=0)])
    marks = [dict(view_id="0", rgb_sha256="a" * 64, xy=[5., 11.], uncertainty_xy_px=[.2, 1.])]
    return hypothesis, views, frames, marks


class RawMarkWitnessContracts(unittest.TestCase):
    def test_all_possible_rows_disjoint_complete_witness_and_binding(self):
        args = fixture()
        before = copy.deepcopy(args)
        result = witness.audit_raw_marks(*args)
        self.assertEqual(args, before)
        self.assertEqual(result["witness_mark_indices"], [0])
        self.assertEqual(result["marks"][0]["possible_rows"], [10, 11, 12])
        self.assertEqual(result["marks"][0]["state"], "fully_witnessed_disjoint")
        self.assertEqual(result["raw_assignment"], [(0, ((0, 1), (1, 1), (2, 1)))])
        self.assertFalse(result["source_exclusion_allowed"])
        self.assertFalse(result["publication_allowed"])
        self.assertFalse(result["finite_geometry_used"])
        self.assertEqual(len(result["input_binding"]["input_sha256"]), 64)

    def test_one_disjoint_row_does_not_contradict_point_in_other_possible_row(self):
        hypothesis, views, frames, marks = fixture()
        views[0]["candidates"][1]["row_matches"][1][1] = 0
        result = witness.audit_raw_marks(hypothesis, views, frames, marks)
        self.assertEqual(result["witness_mark_indices"], [])
        self.assertEqual([x["state"] for x in result["marks"][0]["rows"]],
                         ["strictly_disjoint", "contains_horizontal_uncertainty", "strictly_disjoint"])
        self.assertEqual(result["marks"][0]["state"], "unknown")

    def test_boundary_touch_rows_must_all_exist_and_be_disjoint(self):
        hypothesis, views, frames, marks = fixture()
        marks[0]["uncertainty_xy_px"][1] = .5
        complete = witness.audit_raw_marks(hypothesis, views, frames, marks)
        self.assertEqual(complete["marks"][0]["possible_rows"], [10, 11, 12])
        self.assertEqual(complete["witness_mark_indices"], [0])
        missing = copy.deepcopy(views)
        missing[0]["candidates"][1]["row_matches"].pop(0)
        absent = witness.audit_raw_marks(hypothesis, missing, frames, marks)
        self.assertEqual(absent["marks"][0]["state"], "unknown")
        compatible = copy.deepcopy(views)
        compatible[0]["candidates"][1]["row_matches"][0][1] = 0
        touching = witness.audit_raw_marks(hypothesis, compatible, frames, marks)
        self.assertEqual(touching["witness_mark_indices"], [])
        self.assertEqual(touching["marks"][0]["state"], "unknown")

    def test_unsupported_view_and_partial_horizontal_uncertainty_are_unknown(self):
        hypothesis, views, frames, marks = fixture()
        marks.append(dict(view_id="1", rgb_sha256="b" * 64, xy=[5., 11.], uncertainty_xy_px=[.2, 0.]))
        marks[0].update(xy=[11.5, 11.], uncertainty_xy_px=[1., 0.])
        result = witness.audit_raw_marks(hypothesis, views, frames, marks)
        self.assertEqual([m["mark_index"] for m in result["marks"]], [0, 1])
        self.assertEqual([m["state"] for m in result["marks"]], ["unknown", "unknown"])
        self.assertEqual(result["witness_mark_indices"], [])
        marks[0].update(xy=[11., 11.], uncertainty_xy_px=[1., 0.])
        touch = witness.audit_raw_marks(hypothesis, views, frames, marks)
        self.assertEqual(touch["marks"][0]["state"], "unknown")

    def test_selected_pair_identity_changes_witness_and_complete_input_hash(self):
        args = fixture()
        first = witness.audit_raw_marks(*args)
        changed = copy.deepcopy(args)
        changed[0]["matches"][0]["candidate_index"] = 0
        second = witness.audit_raw_marks(*changed)
        self.assertEqual(second["marks"][0]["state"], "consistent_with_selected_bands")
        self.assertNotEqual(first["input_binding"]["input_sha256"], second["input_binding"]["input_sha256"])
        self.assertNotEqual(first["input_binding"]["raw_assignment_sha256"], second["input_binding"]["raw_assignment_sha256"])
        changed[2][0]["unrelated_diagnostic"] = {"anything": "not permitted evidence"}
        self.assertEqual(witness.audit_raw_marks(*changed)["input_binding"], second["input_binding"])

    def test_invalid_indices_duplicate_rows_and_rgb_detachment_rejected(self):
        def duplicate(args):
            args[1][0]["candidates"][1]["row_matches"].append([0, 0, 0.])

        def boolean_index(args):
            args[1][0]["candidates"][1]["row_matches"][0][0] = False

        def outside_pair(args):
            args[1][0]["candidates"][1]["row_matches"][0][1] = 2

        def repeated_y(args):
            args[2][0]["observations"]["rows"][1]["y"] = 10

        def bad_frame(args):
            args[2][0]["rgb_sha256"] = "c" * 64

        def bad_mark(args):
            args[3][0]["rgb_sha256"] = "c" * 64

        for change in (duplicate, boolean_index, outside_pair, repeated_y, bad_frame, bad_mark):
            args = fixture()
            change(args)
            with self.subTest(change=change.__name__), self.assertRaises(ValueError):
                witness.audit_raw_marks(*args)


if __name__ == "__main__":
    unittest.main()
