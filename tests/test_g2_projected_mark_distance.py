"""Analytic rational projection checks; no fits, raw matching or models."""

import copy
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_projected_mark_distance as distance  # noqa: E402


def fixture(segments=None):
    views = [dict(view_id=str(i), rgb_sha256=("a" if i == 0 else "b") * 64,
                  size_wh=[30, 30], K_index=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                  world_to_camera_cv=[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
                  candidates=[{}]) for i in range(2)]
    proposal = dict(ordinal=0, hypothesis=dict(supporting_views=[0], support_view_count=1,
        matches=[dict(candidate_index=0), dict(candidate_index=None)]),
        finite=dict(state="accepted", segments=segments if segments is not None else
                    [[[1., 1., 1.], [5., 5., 1.]]]))
    marks = [dict(view_id="1", rgb_sha256="b" * 64, xy=[1., 5.], uncertainty_xy_px=[0., 0.])]
    return proposal, views, marks


def rational(value):
    return Fraction(int(value["numerator"]), int(value["denominator"]))


class ProjectedMarkDistanceContracts(unittest.TestCase):
    def test_interior_minimax_is_linf_and_unknown_width_never_excludes(self):
        args = fixture()
        before = copy.deepcopy(args)
        result = distance.audit_projected_marks(*args)
        mark = result["marks"][0]
        certificate = mark["segment_certificates"][0]
        self.assertEqual(rational(mark["critical_radius_exact"]), 2)
        self.assertEqual(rational(certificate["image_parameter_exact"]), Fraction(1, 2))
        self.assertEqual(certificate["active_affine_indices"], [2, 3])
        self.assertFalse(mark["original_supporting_view"])
        self.assertEqual(result["aggregate"]["critical_radius_px"], 2.)
        self.assertEqual(args, before)
        # A half-width-4 object could contain a mark three pixels off its axis.
        thick = fixture([[[1., 1., 1.], [1., 9., 1.]]])
        thick[2][0]["xy"] = [4., 5.]
        output = distance.audit_projected_marks(*thick)
        self.assertEqual(output["aggregate"]["critical_radius_px"], 3.)
        self.assertEqual(output["object_membership_state"], "unknown")
        for key in ("identity_decision_allowed", "source_exclusion_allowed", "publication_allowed"):
            self.assertFalse(output[key])

    def test_closed_box_crossing_touch_and_sub_epsilon_separation(self):
        args = fixture([[[1., 5., 1.], [9., 5., 1.]]])
        args[2][0].update(xy=[5., 5.], uncertainty_xy_px=[1., 1.])
        crossing = distance.audit_projected_marks(*args)
        self.assertEqual(crossing["marks"][0]["critical_radius_px"], 0.)
        self.assertEqual(crossing["aggregate"]["critical_radius_exact"], {"numerator": "0", "denominator": "1"})
        args[0]["finite"]["segments"] = [[[1., 1., 1.], [9., 1., 1.]]]
        args[2][0].update(xy=[5., 2.], uncertainty_xy_px=[1., 1.])
        touch = distance.audit_projected_marks(*args)
        self.assertEqual(touch["marks"][0]["critical_radius_px"], 0.)
        args[2][0].update(xy=[5., 1. + 2. ** -40], uncertainty_xy_px=[0., 0.])
        tiny = distance.audit_projected_marks(*args)
        self.assertEqual(rational(tiny["marks"][0]["critical_radius_exact"]), Fraction(1, 2 ** 40))

    def test_finite_gaps_union_and_each_mark_can_use_different_point(self):
        args = fixture([[[1., 1., 1.], [3., 1., 1.]], [[7., 1., 1.], [9., 1., 1.]]])
        args[2][0]["xy"] = [5., 1.]
        gap = distance.audit_projected_marks(*args)
        self.assertEqual(gap["marks"][0]["critical_radius_px"], 2.)
        self.assertEqual(gap["marks"][0]["minimizing_segment_indices"], [0, 1])
        args[2][0]["xy"] = [2., 1.]
        args[2].append(dict(args[2][0], xy=[8., 1.]))
        separated = distance.audit_projected_marks(*args)
        self.assertEqual([m["minimizing_segment_indices"] for m in separated["marks"]], [[0], [1]])
        self.assertEqual(separated["aggregate"]["critical_radius_px"], 0.)
        args[2][1]["xy"] = [8., 5.]
        maximum = distance.audit_projected_marks(*args)
        self.assertEqual([m["critical_radius_px"] for m in maximum["marks"]], [0., 4.])
        self.assertEqual(maximum["aggregate"]["critical_radius_px"], 4.)

    def test_any_bad_depth_blocks_whole_view_and_nonaccepted_never_uses_shadow(self):
        for bad_z in (-1., 0., 1e-10):
            with self.subTest(bad_z=bad_z):
                args = fixture([[[1., 1., 1.], [9., 1., 1.]], [[2., 2., bad_z], [3., 3., 1.]]])
                args[1][1]["world_to_camera_cv"][2][3] = 2.
                args[2].append(dict(view_id="0", rgb_sha256="a" * 64, xy=[1., 1.], uncertainty_xy_px=[0., 0.]))
                output = distance.audit_projected_marks(*args)
                self.assertEqual([m["state"] for m in output["marks"]], ["computed", "unknown"])
                self.assertIsNone(output["aggregate"]["critical_radius_exact"])
                self.assertIsNotNone(output["aggregate"]["known_mark_max_exact"])
                self.assertEqual(output["aggregate"]["known_mark_max_scope"], "partial_known_marks_only")
                self.assertEqual(len(output["projection_views"][0]["segments"]), 2)
        for state in ("accepted", "rejected"):
            args = fixture()
            args[0]["finite"].update(state=state, shadow_segments=args[0]["finite"]["segments"], segments=[])
            output = distance.audit_projected_marks(*args)
            self.assertEqual(output["marks"][0]["state"], "unknown")
            self.assertIsNone(output["aggregate"]["known_mark_max_exact"])

    def test_projected_point_and_unequal_depth_image_parameter(self):
        args = fixture([[[5., 5., 1.], [10., 10., 2.]]])
        args[2][0]["xy"] = [8., 9.]
        point = distance.audit_projected_marks(*args)
        self.assertEqual(point["marks"][0]["critical_radius_px"], 4.)
        self.assertEqual(rational(point["marks"][0]["segment_certificates"][0]["image_parameter_exact"]), 0)
        # Endpoints project to (1,1),(5,5); image t=.5 is world t=1/3.
        args[0]["finite"]["segments"] = [[[1., 1., 1.], [10., 10., 2.]]]
        args[2][0]["xy"] = [1., 5.]
        perspective = distance.audit_projected_marks(*args)
        segment = perspective["projection_views"][0]["segments"][0]
        self.assertEqual([[rational(v) for v in p] for p in segment["projected_endpoints_exact"]], [[1, 1], [5, 5]])
        self.assertEqual(rational(perspective["marks"][0]["segment_certificates"][0]["image_parameter_exact"]), Fraction(1, 2))
        self.assertEqual(perspective["aggregate"]["critical_radius_px"], 2.)

    def test_invalid_binding_shapes_indices_and_input_hashes(self):
        original = fixture()
        baseline = distance.audit_projected_marks(*original)["input_binding"]["input_sha256"]
        mutations = [lambda a: a[0]["finite"]["segments"][0][0].__setitem__(0, 2.),
                     lambda a: a[1][0]["K_index"][0].__setitem__(0, 2.),
                     lambda a: a[2][0]["xy"].__setitem__(0, 2.)]
        for mutate in mutations:
            args = copy.deepcopy(original)
            mutate(args)
            self.assertNotEqual(distance.audit_projected_marks(*args)["input_binding"]["input_sha256"], baseline)
        invalid = [lambda a: a[2][0].__setitem__("rgb_sha256", "a" * 64),
                   lambda a: a[1][0]["K_index"][2].__setitem__(0, 1e-12),
                   lambda a: a[0]["hypothesis"]["supporting_views"].__setitem__(0, False),
                   lambda a: a[0]["hypothesis"]["matches"][0].__setitem__("candidate_index", 1),
                   lambda a: a[0]["finite"]["segments"][0][0].__setitem__(0, float("nan")),
                   lambda a: a[0]["finite"].__setitem__("segments", [[1., 2., 3.]]),
                   lambda a: a[2][0]["xy"].__setitem__(0, 31.),
                   lambda a: a[1][0]["world_to_camera_cv"][0].__setitem__(0, -1.)]
        for mutate in invalid:
            args = copy.deepcopy(original)
            mutate(args)
            with self.subTest(mutation=invalid.index(mutate)), self.assertRaises(ValueError):
                distance.audit_projected_marks(*args)


if __name__ == "__main__":
    unittest.main()
