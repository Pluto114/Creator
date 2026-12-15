"""Synthetic arithmetic and adversarial checks; no stored research artifacts."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import camera_export_lineage as lineage  # noqa: E402


def fixture(focal=723.23456789):
    camera = dict(view_id="view_00", state="validated",
        K_index=[[focal, 0., 321.123456789], [0., 731.987654321, 238.987654321], [0., 0., 1.]],
        world_to_camera_cv=[[1., 0., 0., .123456789], [0., 1., 0., -.234567891], [0., 0., 1., 4.987654321]])
    # Independent scalar expression for these zero-skew fixture cameras.
    source = camera["K_index"]
    k = np.array([[source[0][0]*(504./640.), 0., (source[0][2]+.5)*(504./640.)],
                  [0., source[1][1]*(378./480.), (source[1][2]+.5)*(378./480.)],
                  [0., 0., 1.]], dtype=np.float32)
    e = np.array(camera["world_to_camera_cv"], dtype=np.float32)
    native = dict(view_id="view_00", rgb_sha256="a"*64, size_wh=[640, 480],
        K_index=[[float(k[0, 0])*(1/(504./640.)), 0., float(k[0, 2])*(1/(504./640.))-.5],
                 [0., float(k[1, 1])*(1/(378./480.)), float(k[1, 2])*(1/(378./480.))-.5],
                 [0., 0., 1.]], world_to_camera_cv=e.astype(np.float64).tolist())
    return camera, k, e, native


def audit(args, **kwargs):
    options = dict(source_size_wh=[640, 480], prediction_size_wh=[504, 378])
    options.update(kwargs)
    return lineage.audit_camera_export_lineage(*args, **options)


class CameraExportLineage(unittest.TestCase):
    def test_exact_replay_binding_and_no_mutation(self):
        args = fixture()
        before = copy.deepcopy(args)
        result = audit(args)
        self.assertEqual(result["state"], "verified_numeric_export_lineage")
        self.assertEqual(result["counts"]["compared_matrix_elements"], 42)
        self.assertEqual(result["counts"]["representation_difference_count"], 0)
        self.assertEqual(args[0], before[0])
        self.assertEqual(args[3], before[3])
        np.testing.assert_array_equal(args[1], before[1])
        np.testing.assert_array_equal(args[2], before[2])
        original_sha = result["input_binding"]["input_sha256"]
        args[0]["historical_extra"] = "preserve binding"
        self.assertNotEqual(audit(args)["input_binding"]["input_sha256"], original_sha)
        result["stages"]["calibration_K_index"][0][0] = 999.
        self.assertNotEqual(audit(args)["stages"]["calibration_K_index"][0][0], 999.)

    def test_one_ulp_export_and_native_tampering_are_visible(self):
        for which, position, stage in ((1, (0, 0), "conditioned_intrinsics"),
                                      (2, (1, 3), "conditioned_extrinsics")):
            args = fixture()
            args[which][position] = np.nextafter(args[which][position], np.float32(np.inf))
            result = audit(args)
            self.assertEqual(result["state"], "mismatch")
            self.assertFalse(result["comparisons"][stage]["numeric_equal"])
            self.assertEqual(result["comparisons"][stage]["numeric_difference_count"], 1)
        args = fixture()
        args[3]["K_index"][0][0] = float(np.nextafter(args[3]["K_index"][0][0], np.inf))
        self.assertFalse(audit(args)["comparisons"]["lifted_native_intrinsics"]["numeric_equal"])

    def test_wrong_cast_order_and_half_pixel_location_fail(self):
        # This explicit binary64 witness distinguishes rounding before/after resize.
        args = list(fixture(focal=1.00000008))
        early = np.array(args[0]["K_index"], np.float32)
        early[:2, 2] += np.float32(.5)
        early[:2] *= np.float32(504./640.)
        args[1] = early
        self.assertEqual(audit(args)["state"], "mismatch")
        args = list(fixture())
        late = np.array(args[0]["K_index"], np.float64)
        late[:2] *= 504./640.
        late[:2, 2] += .5
        args[1] = late.astype(np.float32)
        self.assertEqual(audit(args)["state"], "mismatch")

    def test_signed_zero_is_bound_separately_from_numeric_equality(self):
        args = fixture()
        args[2][0, 1] = np.float32(-0.)
        result = audit(args)
        comparison = result["comparisons"]["conditioned_extrinsics"]
        self.assertTrue(comparison["numeric_equal"])
        self.assertFalse(comparison["representation_equal"])
        self.assertEqual(result["state"], "mismatch")
        self.assertEqual(comparison["differences"][0]["observed_bits_hex"], "80000000")

    def test_wrong_view_dtype_shape_and_nonfinite_are_rejected(self):
        args = fixture()
        args[3]["view_id"] = "view_01"
        with self.assertRaises(ValueError):
            audit(args)
        for invalid in (np.eye(3), np.eye(3, dtype=np.float32).tolist(),
                        np.ones((1, 3, 3), np.float32), np.full((3, 3), np.nan, np.float32)):
            args = list(fixture())
            args[1] = invalid
            with self.assertRaises(ValueError):
                audit(args)
        args = fixture()
        args[0]["K_index"][0][0] = True
        # A mixed numeric/bool matrix would otherwise silently coerce True to 1.
        with self.assertRaises(ValueError):
            audit(args)

    def test_unsupported_size_or_crop_profile_is_never_verified(self):
        for options in (dict(source_size_wh=[320, 240]), dict(prediction_size_wh=[504, 364]),
                        dict(source_size_wh=[640., 480.]), dict(profile="upper_bound_crop")):
            with self.assertRaises(ValueError):
                audit(fixture(), **options)

    def test_self_declarations_never_certify_physics_or_hide_mismatch(self):
        args = fixture()
        args[0].update(physical_accuracy_certified=True, state="validated", uncertainty=0.)
        args[3].update(camera_source="exact_conditioned_prediction_export_lifted_to_original_RGB",
                       physical_accuracy_certified=True, source_exclusion_allowed=True)
        result = audit(args)
        for key in ("physical_accuracy_certified", "physical_uncertainty_certified",
                    "learned_pose_accuracy_certified", "profile_provenance_verified",
                    "publication_allowed", "source_exclusion_allowed", "identity_decision_allowed"):
            self.assertIs(result[key], False)
        args[1][0, 0] = np.nextafter(args[1][0, 0], np.float32(np.inf))
        self.assertEqual(audit(args)["state"], "mismatch")


if __name__ == "__main__":
    unittest.main()
