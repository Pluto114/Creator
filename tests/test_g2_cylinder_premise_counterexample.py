"""A synthetic photometric mechanism example, not evidence about a real case."""

import hashlib
import unittest
from fractions import Fraction

import numpy as np
from creator_eval.rod_observations import extract_rod_observations


class PlanarTextureCounterexampleTest(unittest.TestCase):
    def test_resolved_double_edges_do_not_certify_silhouette(self):
        self.detector_calls = 0
        self.assertion_count = 0

        def check(condition, message):
            self.assertion_count += 1
            self.assertTrue(condition, message)

        # Construction semantics: a continuous front-facing plane has a bright
        # albedo stripe. These are texture boundaries, not silhouette boundaries.
        # This array is stipulated directly; no renderer or real-scene truth is used.
        rgb = np.full((64, 64, 3), 32, dtype=np.uint8)
        rgb[:, 30:34, :] = 224
        guide = [[31.5, 8.0], [31.5, 56.0]]
        self.detector_calls += 1
        observation = extract_rod_observations(rgb, guide)
        expected_ys = list(range(8, 57, 4))
        check(len(expected_ys) == 13, "Construction must cover thirteen rows")
        check([row["y"] for row in observation["rows"]] == expected_ys, "All original rows")
        for row in observation["rows"]:
            check(row["status"] == "observed", "Photometric detection succeeds")
            check(row["reason"] == "one_resolved_double_edge_candidate", "Resolved label")
            check(len(row["candidates"]) == 1, "Exactly one photometric pair")
            pair = row["candidates"][0]
            check(pair["left_edge"]["x"] == 29.5, "Original left half-pixel")
            check(pair["right_edge"]["x"] == 33.5, "Original right half-pixel")
            check(pair["width"] == 4.0, "Four-pixel stripe")
            check(pair["center_x"] == 31.5, "Stripe center")
            check(pair["polarity"] == "bright", "Bright photometric polarity")
            check(pair["contrast"] > 190.0, "Strong deterministic contrast")
            check(pair["orientation"] == {"left": 1.0, "right": 1.0}, "Vertical edges")
            check(pair["continuity"]["minimum_support_fraction"] == 1.0, "Continuous texture")
            check(pair["quantization_half_width_px"] == 0.5, "Detector quantization declaration")
            check("physical_width_resolved" not in pair, "Absent flag is not physical certification")
            check("candidate_kind" not in pair, "Regular label does not declare a physical shape")
            check("silhouette_certified" not in pair, "No silhouette verifier output")
        self.report = {
            "state": "pass",
            "assertion_count": self.assertion_count,
            "actual_detector_calls": self.detector_calls,
            "construction": {
                "rgb_shape": list(rgb.shape),
                "rgb_dtype": str(rgb.dtype),
                "rgb_c_order_bytes_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "background_rgb": [32, 32, 32],
                "stripe_rgb": [224, 224, 224],
                "stripe_columns_half_open": [30, 34],
                "guide_xyxy": guide,
                "semantic_scene": "continuous_front_facing_plane_with_bright_albedo_stripe",
                "scene_interpretation_status": "stipulated_construction_not_rendered_or_empirically_verified",
            },
            "observation": observation,
            "conclusion": "resolved_photometric_double_edges_do_not_entail_physical_silhouette_ownership",
            "limitations": [
                "This is a mechanism counterexample, not an explanation of candidate 192.",
                "The image array is constructed directly, not rendered or measured.",
                "No real source, geometry, radius, identity, or quality conclusion is produced.",
            ],
            "physical_scene_validated": False,
            "publication_allowed": False,
            "source_exclusion_allowed": False,
            "identity_decision_allowed": False,
        }

    def test_non_circular_prism_has_disjoint_circular_radius_bounds(self):
        self.detector_calls = 0
        self.assertion_count = 0

        def check(condition, message):
            self.assertion_count += 1
            self.assertTrue(condition, message)

        # Cross-section [-1,1] x [-2,2], extruded along z. Cameras (5,0,0)
        # and (0,5,0) look toward z-axis. Actual silhouette rays touch the
        # nearest corners, giving slopes +/-2/(5-1) and +/-1/(5-2).
        slopes = [Fraction(2, 5 - 1), Fraction(1, 5 - 2)]
        point_q = [25 * slope**2 / (1 + slope**2) for slope in slopes]
        check(point_q == [Fraction(5), Fraction(5, 2)], "Exact true-silhouette distances")
        focal = Fraction(30)
        half = Fraction(1, 2)
        pixel_offsets = [focal * slope for slope in slopes]
        check(pixel_offsets == [Fraction(15), Fraction(10)], "Projected silhouette half-widths")
        outer = []
        for offset in pixel_offsets:
            low, high = (offset - half) / focal, (offset + half) / focal
            # u=z, w=a-C. N=+/-5*k, D=1+k*k, T=5 at every
            # pixel-box corner. Vertical pixel uncertainty cancels exactly.
            check(low > 0, "Each side's slope magnitude keeps its sign")
            d_low, d_high = 1 + low**2, 1 + high**2
            check(d_low > 0, "All rays are nonparallel to the axis")
            check(Fraction(5) > 0, "All nearest-axis ray parameters are forward")
            outer.append((25 * low**2 / d_high, 25 * high**2 / d_low))
        check(outer[0][0] == Fraction(21025, 4561), "First-view conservative lower bound")
        check(outer[1][1] == Fraction(11025, 3961), "Second-view conservative upper bound")
        check(outer[0][0] > 4, "First view requires radius squared greater than four")
        check(outer[1][1] < 3, "Second view requires radius squared less than three")
        scale = 1 << 96
        scaled_lower = outer[0][0] * scale
        scaled_upper = outer[1][1] * scale
        rounded_lower = scaled_lower.numerator // scaled_lower.denominator
        rounded_upper = -(-scaled_upper.numerator // scaled_upper.denominator)
        check(rounded_lower > rounded_upper, "Outward dyadic rounding preserves emptiness")
        self.report = {
            "state": "pass",
            "assertion_count": self.assertion_count,
            "actual_detector_calls": 0,
            "construction": {
                "axis": "z_axis",
                "cross_section": [[-1, 1], [-2, 2]],
                "camera_centers": [[5, 0, 0], [0, 5, 0]],
                "focal_length_px": 30,
                "pixel_box_half_width_px": "1/2",
                "geometry": "analytic_non_circular_prism_with_true_silhouette_edges",
            },
            "point_radius_squared_exact": [str(value) for value in point_q],
            "outer_radius_squared_exact": [[str(value) for value in interval] for interval in outer],
            "max_lower_dyadic_96": str(rounded_lower),
            "min_upper_dyadic_96": str(rounded_upper),
            "conclusion": "true_silhouettes_of_one_non_circular_object_need_not_share_a_circular_radius",
            "limitations": [
                "This is an analytic construction, not an explanation of candidate 192.",
                "No production geometry audit, fitting, real data, or renderer was used.",
                "The example does not refute the conditional circular-cylinder arithmetic.",
            ],
            "publication_allowed": False,
            "source_exclusion_allowed": False,
            "identity_decision_allowed": False,
        }


if __name__ == "__main__":
    unittest.main()
