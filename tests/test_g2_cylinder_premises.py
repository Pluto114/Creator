"""Premise receipts use synthetic stored receipts, never radius geometry."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_cylinder_premises as premises  # noqa: E402
from creator_eval.rod_observations import extract_rod_observations  # noqa: E402


def fixture():
    model = dict(anchor=[0., 0., 5.], direction=[0., 1., 0.])
    proposal = dict(ordinal=0, hypothesis=dict(model=copy.deepcopy(model), supporting_views=[0],
        support_view_count=1, matches=[dict(candidate_index=0)]), finite=dict(state="accepted", line=model))
    view = dict(view_id="v0", rgb_sha256="a" * 64, size_wh=[50, 50],
        K_index=[[100., 0., 25.], [0., 100., 25.], [0., 0., 1.]],
        world_to_camera_cv=[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
        candidates=[dict(row_matches=[[0, 0, 0.]])])
    pair = dict(left_edge=dict(x=20., gradient=120.), right_edge=dict(x=24., gradient=-120.),
                width=4., polarity="bright", quantization_half_width_px=.5)
    row = dict(y=25, status="ambiguous", reason="multiple_resolved_double_edge_candidates",
               candidates=[pair, dict(left_edge=dict(x=12.), right_edge=dict(x=14.))], detector_extra="preserve")
    frame = dict(view_id="v0", rgb_sha256="a" * 64, observations=dict(rows=[row]))
    camera = dict(view_id="v0", state="validated", reasons=[], K_index=copy.deepcopy(view["K_index"]),
        world_to_camera_cv=copy.deepcopy(view["world_to_camera_cv"]),
        training_score=dict(count=8, median_px=.1, p95_px=.2, maximum_px=.3, positive_depth=True),
        validation_score=dict(count=4, median_px=.2, p95_px=.4, maximum_px=.5, positive_depth=True))
    calibration = dict(state="validated", solver_rms_px=.24, convergence_certificate=None, cameras=[camera])
    return proposal, [view], [frame], calibration


def receipt(args, state="not_excluded_by_outer_bounds"):
    """A schema fixture, not an assertion that geometric bounds were computed."""
    proposal, views, frames, _ = args
    sha = premises._sha
    accepted = proposal["finite"]["state"] == "accepted"
    projected = [{key: frame[key] for key in ("view_id", "rgb_sha256", "observations")} for frame in frames]
    components = dict(proposal_summary_sha256=sha(proposal), views_sha256=sha(views),
                      frames_sha256=sha(projected), policy_sha256=sha(premises.RADIUS_POLICY))
    binding = dict(**components, input_sha256=sha(components),
        proposal_hash_scope=premises.RADIUS_POLICY["proposal_hash_scope"],
        frame_hash_scope=premises.RADIUS_POLICY["frame_hash_scope"], axis_source=None, axis_sha256=None,
        hypothesis_model_equals_finite_line=None, hypothesis_axis_equals_finite_axis=None)
    edges = []
    if accepted:
        axis = {key: proposal["finite"]["line"][key] for key in ("anchor", "direction")}
        upstream = {key: proposal["hypothesis"]["model"][key] for key in ("anchor", "direction")}
        binding.update(axis_source="original_accepted_finite_line", axis_sha256=sha(axis),
            hypothesis_model_equals_finite_line=sha(proposal["hypothesis"]["model"]) == sha(proposal["finite"]["line"]),
            hypothesis_axis_equals_finite_axis=sha(upstream) == sha(axis))
        for vi in proposal["hypothesis"]["supporting_views"]:
            ci = proposal["hypothesis"]["matches"][vi]["candidate_index"]
            for ri, pi, _ in views[vi]["candidates"][ci]["row_matches"]:
                for side in ("left", "right"):
                    ei = len(edges)
                    lower, upper = (("8", "10") if side == "left" else ("0", "4")) if state == "empty_outer_intersection" else ("0", "10")
                    edges.append(dict(edge_index=ei, view_index=vi, view_id=views[vi]["view_id"],
                        candidate_index=ci, row_index=ri, pair_index=pi, side=side,
                        state="unknown" if state == "unknown" else "bounded",
                        reason="unresolved_physical_width_or_narrow_pair" if state == "unknown" else None,
                        lower_scaled=None if state == "unknown" else lower,
                        upper_scaled=None if state == "unknown" else upper))
    else:
        state = "unknown"
    count = len(edges)
    known = None
    if count and state != "unknown":
        empty = state == "empty_outer_intersection"
        known = dict(lower_scaled="8" if empty else "0", upper_scaled="4" if empty else "10",
            empty=empty, max_lower_edge_index=0, min_upper_edge_index=1 if empty else 0)
    bounded = 0 if state == "unknown" else count
    scope = "all_required_edges" if known is not None else "partial_known_edges_only" if accepted else "no_computed_edges"
    return dict(version=premises.RADIUS_VERSION, policy=copy.deepcopy(premises.RADIUS_POLICY), input_binding=binding,
        proposal_ordinal=proposal["ordinal"], original_finite_state=proposal["finite"]["state"], state=state,
        reason="original_finite_not_accepted" if not accepted else
            "one_or_more_required_edges_unknown" if state == "unknown" else "all_required_edge_outer_bounds_intersected",
        edges=edges, aggregate=dict(state=state, edge_count=count, bounded_count=bounded, unknown_count=count-bounded,
            outer_intersection=known, known_outer_intersection=known, known_intersection_scope=scope),
        counts=dict(supporting_view_count=1 if accepted else 0, selected_pair_count=count//2,
            selected_edge_count=count, bounded_edge_count=bounded, unknown_edge_count=count-bounded,
            edge_interval_evaluations=bounded), silhouette_certified=False, physical_width_certified=False,
        publication_allowed=False, source_exclusion_allowed=False, identity_decision_allowed=False)


class CylinderPremiseContracts(unittest.TestCase):
    def test_complete_raw_pair_receipt_and_no_geometry_or_input_mutation(self):
        args = fixture()
        radius = receipt(args)
        before = copy.deepcopy((args, radius))
        with patch("creator_eval.rod_radius_intervals.audit_radius_intervals", side_effect=AssertionError("geometry forbidden")), \
             patch("creator_eval.rod_radius_intervals._camera", side_effect=AssertionError("geometry forbidden")):
            output = premises.audit_cylinder_premises(*args, radius)
        self.assertEqual((args, radius), before)
        evidence = output["pair_evidence"][0]
        self.assertEqual(evidence["selected_pair"], args[2][0]["observations"]["rows"][0]["candidates"][0])
        self.assertEqual(evidence["row_metadata"]["detector_extra"], "preserve")
        self.assertNotIn("candidates", evidence["row_metadata"])
        self.assertEqual(evidence["candidate_count"], 2)
        self.assertEqual(evidence["row_sha256"], premises._sha(args[2][0]["observations"]["rows"][0]))
        self.assertEqual([r["edge_index"] for r in evidence["radius_edge_refs"]], [0, 1])
        self.assertEqual(output["counts"]["ambiguous_row_pair_count"], 1)
        output["policy"]["supported_physical_evidence_verifiers"].append("fabricated")
        output["pair_evidence"][0]["selected_pair"]["width"] = 999
        fresh = premises.audit_cylinder_premises(*args, radius)
        self.assertEqual(fresh["policy"]["supported_physical_evidence_verifiers"], [])
        self.assertEqual(fresh["pair_evidence"][0]["selected_pair"]["width"], 4.)

    def test_missing_null_false_and_true_are_distinct_observations(self):
        args = fixture()
        absent = premises.audit_cylinder_premises(*args, receipt(args))
        self.assertEqual(absent["pair_evidence"][0]["field_presence"]["physical_width_resolved"], dict(present=False, value=None))
        pair = args[2][0]["observations"]["rows"][0]["candidates"][0]
        pair["candidate_kind"] = None
        pair["physical_width_resolved"] = False
        negative = premises.audit_cylinder_premises(*args, receipt(args, "unknown"))
        self.assertEqual(negative["pair_evidence"][0]["field_presence"]["candidate_kind"], dict(present=True, value=None))
        self.assertEqual(negative["counts"]["physical_width_false_pair_count"], 1)
        self.assertEqual(negative["counts"]["physical_width_flag_missing_pair_count"], 0)
        pair["physical_width_resolved"] = True
        positive = premises.audit_cylinder_premises(*args, receipt(args))
        self.assertEqual(positive["pair_evidence"][0]["field_presence"]["physical_width_resolved"], dict(present=True, value=True))
        self.assertEqual(positive["state"], "missing_verified_premises")

    def test_self_declared_certificates_and_zero_residual_cannot_upgrade(self):
        args = fixture()
        args[2][0]["observations"]["rows"][0]["candidates"][0]["certified"] = True
        args[0]["finite"]["line"]["certificate"] = {"approved": True, "axis_error": 0}
        args[3]["certified"] = True
        args[3]["solver_rms_px"] = 0.
        args[3]["convergence_certificate"] = {"success": True}
        args[3]["cameras"][0]["uncertainty"] = {"radius": 0., "certified": True}
        output = premises.audit_cylinder_premises(*args, receipt(args, "empty_outer_intersection"))
        self.assertEqual(output["state"], "missing_verified_premises")
        self.assertFalse(output["source_exclusion_allowed"])
        paths = {entry["path"] for entry in output["unverified_declarations"]}
        self.assertTrue({"calibration", "calibration.cameras[0]", "proposal.finite.line"}.issubset(paths))
        self.assertTrue(any("candidates[0]" in path for path in paths))
        self.assertTrue(all(row["state"] == "not_verified" for row in output["unverified_declarations"]))
        self.assertFalse(output["observed_evidence"]["calibration"]["residuals_are_parameter_bounds"])

    def test_empty_nonempty_unknown_and_rejected_preserve_limits(self):
        for state in ("empty_outer_intersection", "not_excluded_by_outer_bounds", "unknown"):
            args = fixture()
            if state == "unknown":
                args[2][0]["observations"]["rows"][0]["candidates"][0]["physical_width_resolved"] = False
            output = premises.audit_cylinder_premises(*args, receipt(args, state))
            with self.subTest(state=state):
                self.assertEqual(output["radius_state"], state)
                self.assertEqual(output["state"], "missing_verified_premises")
                self.assertEqual(output["counts"]["referenced_radius_edge_count"], 2)
                for key in ("source_exclusion_allowed", "publication_allowed", "identity_decision_allowed"):
                    self.assertFalse(output[key])
        args = fixture()
        args[0]["finite"] = dict(state="rejected")
        rejected = premises.audit_cylinder_premises(*args, receipt(args))
        self.assertEqual(rejected["state"], "unknown_original_finite_not_accepted")
        self.assertEqual(rejected["pair_evidence"], [])
        self.assertEqual(rejected["counts"]["referenced_radius_edge_count"], 0)

    def test_binding_camera_policy_reordered_missing_and_extra_edges_rejected(self):
        mutations = [lambda a, r: a[2][0]["observations"]["rows"][0].__setitem__("status", "observed"),
                     lambda a, r: a[3]["cameras"][0].__setitem__("view_id", "wrong_view"),
                     lambda a, r: r["policy"].__setitem__("scale_bits", 95),
                     lambda a, r: r["edges"].reverse(),
                     lambda a, r: r["edges"].pop(),
                     lambda a, r: r["edges"].append(copy.deepcopy(r["edges"][0])),
                     lambda a, r: r["edges"][0].__setitem__("row_index", True),
                     lambda a, r: r["aggregate"]["outer_intersection"].__setitem__("upper_scaled", "11")]
        for index, mutate in enumerate(mutations):
            args = fixture()
            radius = receipt(args)
            mutate(args, radius)
            with self.subTest(index=index), self.assertRaises(ValueError):
                premises.audit_cylinder_premises(*args, radius)

    def test_calibration_presence_hashes_and_score_scope_are_preserved(self):
        args = fixture()
        first = premises.audit_cylinder_premises(*args, receipt(args))
        summary = first["observed_evidence"]["calibration"]
        self.assertEqual(summary["convergence_certificate"], dict(present=True, value=None))
        self.assertEqual(summary["cameras"][0]["validation_score"]["maximum_px"], .5)
        self.assertTrue(summary["cameras"][0]["matrix_bindings"]["exact_equal"])
        del args[3]["convergence_certificate"]
        second = premises.audit_cylinder_premises(*args, receipt(args))
        self.assertEqual(second["observed_evidence"]["calibration"]["convergence_certificate"], dict(present=False, value=None))
        self.assertNotEqual(first["input_binding"]["input_sha256"], second["input_binding"]["input_sha256"])
        self.assertEqual(first["state"], second["state"])
        args[3]["cameras"][0]["K_index"][0][0] = 100
        representation = premises.audit_cylinder_premises(*args, receipt(args))
        representation_binding = representation["observed_evidence"]["calibration"]["cameras"][0]["matrix_bindings"]
        self.assertTrue(representation_binding["exact_numeric_equal"])
        self.assertFalse(representation_binding["matrix_sha256_equal"])
        self.assertEqual(representation_binding["differences"], dict(K_index=[], world_to_camera_cv=[]))
        args[3]["cameras"][0]["K_index"][0][0] = 101.
        args[3]["cameras"][0]["world_to_camera_cv"][0][3] = .000001
        before = copy.deepcopy(args)
        different = premises.audit_cylinder_premises(*args, receipt(args))
        self.assertEqual(args, before)
        camera = different["observed_evidence"]["calibration"]["cameras"][0]
        binding = camera["matrix_bindings"]
        self.assertFalse(binding["exact_equal"])
        self.assertFalse(binding["K_index_exact_equal"])
        self.assertFalse(binding["world_to_camera_cv_exact_equal"])
        self.assertEqual(binding["differences"]["K_index"],
                         [dict(row=0, column=0, calibration_value=101., fixed_native_value=100.)])
        self.assertEqual(binding["differences"]["world_to_camera_cv"],
                         [dict(row=0, column=3, calibration_value=.000001, fixed_native_value=0.)])
        self.assertEqual(binding["export_conversion_relation"], "not_verified")
        self.assertEqual(camera["calibration_score_scope"], "original_rgb_calibration_camera")
        self.assertEqual(camera["fixed_camera_scope"], "radius_bound_native_view_camera")
        self.assertEqual(camera["validation_score"]["maximum_px"], .5)
        self.assertEqual(binding["original_calibration"]["K_index"][0][0], 101.)
        self.assertEqual(binding["fixed_native"]["K_index"][0][0], 100.)
        self.assertEqual(different["state"], "missing_verified_premises")

    def test_planar_painted_stripe_passes_detector_but_not_silhouette_premises(self):
        # RGB of an ideal flat surface with a painted stripe; no object outline.
        image = np.full((50, 50, 3), 64, dtype=np.uint8)
        image[:, 20:25] = 200
        observations = extract_rod_observations(image, [[22., 5.], [22., 44.]],
                                               dict(scan_half_width=8, row_stride=1))
        self.assertTrue(observations["rows"][0]["candidates"])
        self.assertEqual(observations["rows"][0]["status"], "observed")
        args = fixture()
        args[2][0]["observations"] = observations
        output = premises.audit_cylinder_premises(*args, receipt(args))
        self.assertEqual(output["state"], "missing_verified_premises")
        self.assertFalse(output["source_exclusion_allowed"])
        self.assertEqual(output["pair_evidence"][0]["selected_pair"]["width"], 5.)
        self.assertFalse(output["pair_evidence"][0]["field_presence"]["physical_width_resolved"]["present"])


if __name__ == "__main__":
    unittest.main()
