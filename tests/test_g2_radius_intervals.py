"""Analytic necessary-bound cases, without fitting or actual inventory data."""

import copy
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_radius_intervals as intervals  # noqa: E402


def fixture():
    model = dict(anchor=[0., 0., 5.], direction=[0., 1., 0.])
    proposal = dict(ordinal=0, hypothesis=dict(model=copy.deepcopy(model), supporting_views=[0],
        support_view_count=1, matches=[dict(candidate_index=0)]),
        finite=dict(state="accepted", line=copy.deepcopy(model)))
    view = dict(view_id="v0", rgb_sha256="a" * 64, size_wh=[300, 300],
        K_index=[[100., 0., 100.], [0., 100., 100.], [0., 0., 1.]],
        world_to_camera_cv=[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
        candidates=[dict(row_matches=[[0, 0, 0.], [1, 0, 0.]])])
    rows = [dict(y=y, candidates=[dict(left_edge=dict(x=25.), right_edge=dict(x=175.),
                                      quantization_half_width_px=.5)]) for y in (100, 101)]
    frame = dict(view_id="v0", rgb_sha256="a" * 64, observations=dict(rows=rows))
    return proposal, [view], [frame]


def set_model(args, anchor, direction):
    model = dict(anchor=anchor, direction=direction)
    args[0]["hypothesis"]["model"] = copy.deepcopy(model)
    args[0]["finite"]["line"] = copy.deepcopy(model)


class RadiusOuterIntervalContracts(unittest.TestCase):
    def test_known_radius_is_enclosed_with_complete_immutable_edge_inventory(self):
        args = fixture()
        before = copy.deepcopy(args)
        output = intervals.audit_radius_intervals(*args)
        # Axis (0,t,5), rays (+/-.75,y,1) are tangent to radius 3.
        self.assertEqual(output["state"], "not_excluded_by_outer_bounds")
        self.assertEqual(output["counts"]["selected_edge_count"], 4)
        self.assertEqual(output["counts"]["edge_interval_evaluations"], 4)
        expected_lower = Fraction(555025, 62801) * intervals.SCALE
        expected_upper = Fraction(570025, 62201) * intervals.SCALE
        for edge in output["edges"]:
            self.assertEqual(int(edge["lower_scaled"]), expected_lower.numerator // expected_lower.denominator)
            self.assertEqual(int(edge["upper_scaled"]), -(-expected_upper.numerator // expected_upper.denominator))
            self.assertLessEqual(int(edge["lower_scaled"]), 9 * intervals.SCALE)
            self.assertGreaterEqual(int(edge["upper_scaled"]), 9 * intervals.SCALE)
        self.assertEqual(args, before)
        self.assertFalse(output["source_exclusion_allowed"])
        self.assertFalse(output["identity_decision_allowed"])
        self.assertFalse(output["publication_allowed"])
        self.assertFalse(output["silhouette_certified"])

    def test_one_incompatible_pair_is_not_removed_by_majority_or_early_exit(self):
        args = fixture()
        rows = args[2][0]["observations"]["rows"]
        rows.append(dict(y=102, candidates=[dict(left_edge=dict(x=90.), right_edge=dict(x=110.),
                                                quantization_half_width_px=.5)]))
        rows.append(dict(y=103, candidates=copy.deepcopy(rows[0]["candidates"])))
        args[1][0]["candidates"][0]["row_matches"] += [[2, 0, 0.], [3, 0, 0.]]
        output = intervals.audit_radius_intervals(*args)
        self.assertEqual(output["state"], "empty_outer_intersection")
        self.assertEqual(len(output["edges"]), 8)
        intersection = output["aggregate"]["outer_intersection"]
        self.assertTrue(intersection["empty"])
        self.assertEqual(intersection["max_lower_edge_index"], 0)
        self.assertEqual(intersection["min_upper_edge_index"], 4)
        self.assertEqual(output["edges"][-1]["row_index"], 3)
        rows[-1]["candidates"][0]["physical_width_resolved"] = False
        partial = intervals.audit_radius_intervals(*args)
        self.assertEqual(partial["state"], "unknown")
        self.assertIsNone(partial["aggregate"]["outer_intersection"])
        self.assertTrue(partial["aggregate"]["known_outer_intersection"]["empty"])
        self.assertEqual(len(partial["edges"]), 8)

    def test_nonempty_dependency_relaxation_does_not_prove_common_radius(self):
        args = fixture()
        args[1][0]["K_index"][0][0] = 1.
        args[1][0]["K_index"][1][1] = 1.
        pairs = [row["candidates"][0] for row in args[2][0]["observations"]["rows"]]
        pairs[0]["left_edge"]["x"], pairs[0]["right_edge"]["x"] = 98.5, 101.5
        pairs[1]["left_edge"]["x"], pairs[1]["right_edge"]["x"] = 99.75, 100.25
        # q=25*x^2/(1+x^2): first pair has q>=12.5, second q<=9.
        # Dependency-losing N^2/D outer intervals nevertheless overlap.
        self.assertGreater(Fraction(25, 2), 9)
        output = intervals.audit_radius_intervals(*args)
        self.assertEqual(output["state"], "not_excluded_by_outer_bounds")
        self.assertFalse(output["aggregate"]["outer_intersection"]["empty"])
        self.assertNotIn("feasible", output)
        self.assertFalse(output["identity_decision_allowed"])

    def test_unknown_parallel_forward_width_quantization_and_rejected_inputs(self):
        parallel = fixture()
        set_model(parallel, [1., 0., 0.], [0., 0., 1.])
        for row in parallel[2][0]["observations"]["rows"]:
            row["candidates"][0]["left_edge"]["x"] = 99.5
            row["candidates"][0]["right_edge"]["x"] = 100.5
        output = intervals.audit_radius_intervals(*parallel)
        self.assertEqual(output["state"], "unknown")
        self.assertEqual(output["edges"][0]["reason"], "denominator_not_strictly_positive_over_box")
        backward = fixture()
        set_model(backward, [0., 0., -5.], [0., 1., 0.])
        output = intervals.audit_radius_intervals(*backward)
        self.assertTrue(all(e["reason"] == "forward_parameter_not_strictly_positive_over_box" for e in output["edges"]))
        for key, value, reason in (
            ("physical_width_resolved", False, "unresolved_physical_width_or_narrow_pair"),
            ("candidate_kind", "unresolved_narrow_photometric_pair", "unresolved_physical_width_or_narrow_pair"),
            ("quantization_half_width_px", None, "missing_original_quantization_bound"),
        ):
            args = fixture()
            args[2][0]["observations"]["rows"][0]["candidates"][0][key] = value
            with self.subTest(key=key):
                output = intervals.audit_radius_intervals(*args)
                self.assertEqual(output["state"], "unknown")
                self.assertEqual(output["edges"][0]["reason"], reason)
                self.assertEqual(output["counts"]["edge_interval_evaluations"], 2)
                self.assertEqual(output["counts"]["selected_edge_count"], 4)
        outside = fixture()
        outside[2][0]["observations"]["rows"][0]["candidates"][0]["left_edge"]["x"] = -.25
        self.assertEqual(intervals.audit_radius_intervals(*outside)["edges"][0]["reason"],
                         "quantization_box_outside_original_image")
        rejected = fixture()
        rejected[0]["finite"].update(state="rejected", line=None)
        output = intervals.audit_radius_intervals(*rejected)
        self.assertEqual(output["state"], "unknown")
        self.assertEqual(output["edges"], [])
        self.assertEqual(output["counts"]["edge_interval_evaluations"], 0)

    def test_cross_zero_square_outward_dyadic_rounding_and_touching_intersection(self):
        self.assertEqual(intervals._square((Fraction(-2), Fraction(3))), (0, 9))
        coefficients = ([Fraction(0), Fraction(0), Fraction(1)],
                        [[Fraction(0), Fraction(0), Fraction(1)]] * 3,
                        [Fraction(0), Fraction(0), Fraction(1)])
        bounds, reason = intervals._rounded_bounds(coefficients, (0, 0), (1, 1))
        self.assertIsNone(reason)
        self.assertEqual(bounds, (intervals.SCALE // 3, intervals.SCALE // 3 + 1))
        self.assertLessEqual(Fraction(bounds[0], intervals.SCALE), Fraction(1, 3))
        self.assertGreaterEqual(Fraction(bounds[1], intervals.SCALE), Fraction(1, 3))
        records = [dict(edge_index=0, state="bounded", lower_scaled="0", upper_scaled="5"),
                   dict(edge_index=1, state="bounded", lower_scaled="5", upper_scaled="8")]
        self.assertFalse(intervals._intersection(records)["empty"])
        records[1]["lower_scaled"] = "6"
        self.assertTrue(intervals._intersection(records)["empty"])

    def test_exact_inverse_axis_equivalence_and_strict_input_bindings(self):
        original = fixture()
        baseline = intervals.audit_radius_intervals(*original)
        shifted = copy.deepcopy(original)
        set_model(shifted, [0., 7., 5.], [0., 2., 0.])
        equivalent = intervals.audit_radius_intervals(*shifted)
        self.assertEqual(baseline["edges"], equivalent["edges"])
        self.assertNotEqual(baseline["input_binding"]["input_sha256"], equivalent["input_binding"]["input_sha256"])
        upstream_changed = copy.deepcopy(original)
        upstream_changed[0]["hypothesis"]["model"]["anchor"][2] = 10.
        upstream_result = intervals.audit_radius_intervals(*upstream_changed)
        self.assertEqual(upstream_result["edges"], baseline["edges"])
        self.assertFalse(upstream_result["input_binding"]["hypothesis_axis_equals_finite_axis"])
        self.assertFalse(upstream_result["input_binding"]["hypothesis_model_equals_finite_line"])
        self.assertEqual(upstream_result["input_binding"]["axis_sha256"], baseline["input_binding"]["axis_sha256"])
        self.assertNotEqual(upstream_result["input_binding"]["input_sha256"], baseline["input_binding"]["input_sha256"])
        finite_changed = copy.deepcopy(original)
        finite_changed[0]["finite"]["line"]["anchor"][2] = 10.
        self.assertNotEqual(intervals.audit_radius_intervals(*finite_changed)["edges"], baseline["edges"])
        metadata_changed = copy.deepcopy(original)
        metadata_changed[0]["hypothesis"]["model"]["diagnostic"] = "upstream only"
        metadata_result = intervals.audit_radius_intervals(*metadata_changed)
        self.assertTrue(metadata_result["input_binding"]["hypothesis_axis_equals_finite_axis"])
        self.assertFalse(metadata_result["input_binding"]["hypothesis_model_equals_finite_line"])
        view = copy.deepcopy(original[1][0])
        scale = 1. + 2. ** -20
        view["world_to_camera_cv"][0] = [scale, 0., 0., 1.]
        origin, ray_map = intervals._camera(view)
        self.assertEqual(origin[0], -1 / Fraction.from_float(scale))
        self.assertNotEqual(origin[0], -Fraction.from_float(scale))
        self.assertEqual(Fraction.from_float(scale) * ray_map[0][0], Fraction(1, 100))
        ignored = copy.deepcopy(original)
        ignored[2][0]["unused"] = "outside declared hash scope"
        self.assertEqual(intervals.audit_radius_intervals(*ignored)["input_binding"], baseline["input_binding"])
        changed = copy.deepcopy(original)
        changed[2][0]["observations"]["rows"][0]["candidates"][0]["quantization_half_width_px"] = .25
        self.assertNotEqual(intervals.audit_radius_intervals(*changed)["input_binding"], baseline["input_binding"])
        invalid = [lambda a: a[2][0].__setitem__("rgb_sha256", "b" * 64),
                   lambda a: a[0]["finite"]["line"].__setitem__("direction", [0., 0., 0.]),
                   lambda a: a[1][0]["candidates"][0]["row_matches"][0].__setitem__(0, True),
                   lambda a: a[1][0]["candidates"][0]["row_matches"][1].__setitem__(0, 0),
                   lambda a: a[1][0]["K_index"][2].__setitem__(0, 1e-12),
                   lambda a: a[2][0]["observations"]["rows"][0]["candidates"][0].__setitem__("quantization_half_width_px", -1.)]
        for index, mutate in enumerate(invalid):
            args = copy.deepcopy(original)
            mutate(args)
            with self.subTest(index=index), self.assertRaises(ValueError):
                intervals.audit_radius_intervals(*args)


if __name__ == "__main__":
    unittest.main()
