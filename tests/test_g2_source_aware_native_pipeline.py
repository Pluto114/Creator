"""New-input native composition contracts using synthetic observations only."""

import copy
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/src"), str(ROOT / "scripts")]
import g2_source_aware_stage as saved_stage  # noqa: E402
from creator_eval import rod_joint_raw_association as joint  # noqa: E402
from creator_eval import rod_source_aware_identity as aware  # noqa: E402
from creator_eval import rod_source_aware_pipeline as pipeline  # noqa: E402
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_cylinder_gate import DEFAULT_POLICY  # noqa: E402
from creator_eval.rod_evidence import DEFAULT_CONFIG  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_joint_raw_association import IMAGE_CONFIG, association_settings, fixture  # noqa: E402


def inputs():
    """One retained rod, actual four-camera fits, and an unused nearby raw pair."""
    _, views, observations, anchors = fixture()
    for view in views:
        view["candidates"] = view["candidates"][:1]
    method = dict(candidate_cap=8, image_hypotheses=copy.deepcopy(IMAGE_CONFIG),
                  association_common=association_settings(), extent=copy.deepcopy(DEFAULT_CONFIG),
                  cylinder_screen=copy.deepcopy(DEFAULT_POLICY))
    return views, observations, anchors, method


class SourceAwareNativePipelineContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_inputs = inputs()
        cls.input_before = canonical_hash(cls.original_inputs)
        cls.real = pipeline.build_native_flow(*cls.original_inputs)

    def assert_same(self, first, second):
        self.assertEqual(canonical_hash(first), canonical_hash(second))

    def test_real_fresh_parent_fixed_joint_and_source_aware_winner_compose(self):
        result = self.real
        self.assertTrue(result["seed_association"]["search_complete"])
        self.assertTrue(result["fixed_refinement"]["normalization_complete"])
        self.assertTrue(result["joint_refinement"]["normalization_complete"])
        self.assertEqual(result["route"], "upgrade")
        self.assertEqual(result["chosen"]["route"], "upgrade")
        self.assertTrue(result["family_audit"]["source_accounting_complete"])
        self.assertEqual(result["family_audit"]["blocking_fallback_source_ordinals"], [])
        for arm in ("baseline", "cylinder_support"):
            self.assertEqual(result["parent"]["arms"][arm]["state"], "accepted")
            self.assertTrue(result["qualification"][arm]["source_aware_gate"]["passed"])
            self.assert_same(result["chosen"]["arms"][arm], result["qualification"][arm])
            self.assertGreater(np.asarray(result["chosen"]["arms"][arm]["segments"]).size, 0)
        fixed = result["fixed_refinement"]["association"]
        self.assertEqual(result["joint_refinement"]["source_sha256"], _sha256(fixed))
        self.assertEqual(result["family_audit"]["source_sha256"], _sha256(fixed))
        self.assert_same(result["parent"]["association"], fixed)
        self.assert_same(result["candidate"]["association"], result["joint_refinement"]["association"])

    def test_saved_artifact_composition_matches_the_new_fresh_interface(self):
        result = self.real
        original_views, observations, anchors, method = self.original_inputs
        candidate, refinement = result["candidate"], result["joint_refinement"]
        family = aware.audit_family(refinement, candidate["bundles"]["baseline"], candidate["views"],
            observations, anchors, extent_config=method["extent"],
            expected_source=result["parent"]["association"], original_views=original_views)
        self.assert_same(family, result["family_audit"])
        decisions = {}
        for arm in ("baseline", "cylinder_support"):
            mapping = saved_stage.arm_origin_map(candidate, refinement, arm)
            self.assert_same(mapping, result["arm_origin_maps"][arm])
            identity = select_stroke_identity(candidate["bundles"][arm], candidate["views"], observations, anchors)
            decisions[arm] = aware.select_with_family_gate(identity, family, arm_source_ordinals=mapping)
        self.assert_same(decisions, result["qualification"])
        self.assertEqual(saved_stage.choose_route(decisions), result["route"])

    def test_normal_unknown_or_incomplete_search_retains_both_complete_parent_arms(self):
        for condition in ("unknown_joint_source", "incomplete_seed_search"):
            with self.subTest(condition=condition), ExitStack() as stack:
                args = copy.deepcopy(self.original_inputs)
                if condition == "unknown_joint_source":
                    stack.enter_context(patch.object(joint, "_project_world_line",
                                                      return_value=np.array([1., 0., -1000.])))
                else:
                    args[3]["association_common"]["maximum_fit_attempts"] = 1
                result = pipeline.build_native_flow(*args)
                self.assertEqual(result["route"], "parent_retained")
                self.assertEqual(result["chosen"]["route"], "parent_retained")
                for field in ("views", "association", "cylinder", "bundles", "arms"):
                    self.assert_same(result["chosen"][field], result["parent"][field])
                self.assertTrue(all(not arm["source_aware_gate"]["passed"]
                                    for arm in result["qualification"].values()))
                if condition == "unknown_joint_source":
                    self.assertFalse(result["joint_refinement"]["normalization_complete"])
                    self.assertEqual(result["family_audit"]["blocking_fallback_source_ordinals"], [0])
                    source = result["parent"]["association"]["selected"]
                    self.assert_same(result["joint_refinement"]["association"]["selected"], source)
                    self.assert_same(result["family_audit"]["source_audit"][0]["source_hypothesis"], source)
                    self.assertTrue(all(arm["state"] == "accepted" for arm in result["parent"]["arms"].values()))
                else:
                    self.assertFalse(result["seed_association"]["search_complete"])
                    self.assertFalse(result["family_audit"]["search_complete"])
                    self.assertTrue(all(arm["state"] != "accepted" for arm in result["chosen"]["arms"].values()))

    def test_execution_errors_are_not_converted_to_normal_parent_retention(self):
        result = self.real
        targets = ("associate_all_assignments", "fixed_refine_association", "joint_refine_association",
                   "select_supported_cylinders", "build_anchor_proposals", "audit_family", "select_with_family_gate")
        for target in targets:
            with self.subTest(boundary=target), ExitStack() as stack:
                returns = dict(associate_all_assignments=result["seed_association"],
                               fixed_refine_association=result["fixed_refinement"],
                               joint_refine_association=result["joint_refinement"], audit_family=result["family_audit"])
                for name, value in returns.items():
                    stack.enter_context(patch.object(pipeline, name, return_value=copy.deepcopy(value)))
                stack.enter_context(patch.object(pipeline, "select_supported_cylinders", side_effect=[
                    copy.deepcopy(result[k]["cylinder"]) for k in ("parent", "candidate")]))
                stack.enter_context(patch.object(pipeline, "build_anchor_proposals", side_effect=[
                    copy.deepcopy(result[k]["bundles"][arm])
                    for k in ("parent", "candidate") for arm in ("baseline", "cylinder_support")]))
                stack.enter_context(patch.object(pipeline, "select_stroke_identity", side_effect=[
                    copy.deepcopy(result[k]["identity_before_normalization"][arm])
                    for k in ("parent", "candidate") for arm in ("baseline", "cylinder_support")]))
                stack.enter_context(patch.object(pipeline, "select_with_family_gate", side_effect=[
                    copy.deepcopy(result["qualification"][arm]) for arm in ("baseline", "cylinder_support")]))
                stack.enter_context(patch.object(pipeline, target, side_effect=RuntimeError("synthetic boundary error")))
                with self.assertRaisesRegex(RuntimeError, "synthetic boundary error"):
                    pipeline.build_native_flow(*copy.deepcopy(self.original_inputs))

    def test_inputs_remain_immutable_and_input_hashes_cover_the_complete_payload(self):
        self.assertEqual(canonical_hash(self.original_inputs), self.input_before)
        views, observations, anchors, method = self.original_inputs
        binding = self.real["input_binding"]
        for name, value in (("views", views), ("observations", observations), ("anchors", anchors), ("method", method)):
            self.assertEqual(binding[name + "_sha256"], _sha256(value))
        self.assertEqual(binding["maximum_iterations"], 32)
        self.assertEqual(binding["input_sha256"], _sha256(dict(views=views, observations=observations,
            anchors=anchors, method=method, maximum_iterations=32, policy=pipeline.POLICY)))
        self.assertTrue(binding["versions"])
        self.assertTrue(binding["policy_hashes"])
        for original, derived in zip(views, self.real["candidate"]["views"]):
            self.assert_same(original["candidates"], derived["candidates"][:len(original["candidates"])])
        returned = self.real["original_views"][0]["candidates"][0]
        before = returned["intercept"]
        try:
            returned["intercept"] += 10.
            self.assertEqual(canonical_hash(self.original_inputs), self.input_before)
        finally:
            returned["intercept"] = before


if __name__ == "__main__":
    unittest.main()
