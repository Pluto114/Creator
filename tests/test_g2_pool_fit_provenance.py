"""Nine focused contracts for exact pool preservation and real fit lineage."""

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval.rod_candidate_pool import enumerate_image_line_pool  # noqa: E402
from creator_eval.rod_candidate_pool_provenance import (  # noqa: E402
    enumerate_image_line_pool_with_provenance as record_pool,
)
from creator_eval.rod_candidate_pool_provenance import validate_pool_provenance  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash, json_ready  # noqa: E402
from test_rod_candidate_pool import candidate, config, ragged_fixture  # noqa: E402
from test_rod_candidate_refit import observation, violations  # noqa: E402


class PoolFitProvenanceContracts(unittest.TestCase):
    def assert_pool(self, raw, settings, final_check=True):
        before = canonical_hash([raw, settings])
        recorded = record_pool(raw, settings, require_refit_support=final_check)
        expected = enumerate_image_line_pool(raw, settings, require_refit_support=final_check)
        self.assertEqual(canonical_hash(recorded["pool"]), canonical_hash(expected))
        receipt = validate_pool_provenance(recorded, raw, settings, require_refit_support=final_check)
        self.assertEqual(receipt["state"], "valid")
        self.assertEqual(canonical_hash([raw, settings]), before)
        return recorded, receipt

    def fixture(self):
        raw, settings = ragged_fixture(), config(trials=96)
        return raw, settings, record_pool(raw, settings, require_refit_support=True)

    def test_ragged_rows_neighbor_rods_noise_and_both_policies_preserve_entire_pool(self):
        for flag in (False, True):
            recorded, receipt = self.assert_pool(ragged_fixture(), config(trials=96), flag)
            self.assertGreater(receipt["candidate_count"], 1)
            self.assertEqual(len(recorded["pool"]["candidates"]), len(recorded["provenance"]["candidates"]))

    def test_fit_rows_are_distinct_from_rematched_support_and_reproduce_the_line(self):
        raw, settings, recorded = self.fixture()
        changed = []
        for item, receipt in zip(recorded["pool"]["candidates"], recorded["provenance"]["candidates"]):
            fit_pairs = [(i, j) for i, j, _ in receipt["fit_row_matches"]]
            if fit_pairs != [(i, j) for i, j, _ in item["row_matches"]]:
                changed.append(item)
                ys = np.array([raw["rows"][i]["y"] for i, _ in fit_pairs], float)
                xs = np.array([raw["rows"][i]["candidates"][j]["center_x"] for i, j in fit_pairs])
                expected = np.linalg.lstsq(np.c_[ys, np.ones(len(ys))], xs, rcond=None)[0]
                np.testing.assert_array_equal(expected, [item["slope"], item["intercept"]])
                # Substituting the final rematch list must not forge the actual fit inputs.
                receipt["fit_row_matches"] = copy.deepcopy(item["row_matches"])
                break
        self.assertTrue(changed, "Fixture must exercise support changes after OLS")
        with self.assertRaisesRegex(ValueError, "pre-OLS support"):
            validate_pool_provenance(recorded, raw, settings, require_refit_support=True)

    def test_exact_ties_and_dedup_boundary_keep_original_raw_pair_and_rank(self):
        raw = {"rows": [{"y": y, "candidates": [candidate(x) for x in (60, 60, 63, 72)]}
                        for y in range(20, 261, 4)]}
        for separation in (3., np.nextafter(3., 0), np.nextafter(3., np.inf)):
            result, _ = self.assert_pool(raw, config(5, trials=64, deduplicate_separation_px=separation))
            for receipt in result["provenance"]["candidates"]:
                self.assertTrue(all(ci != 1 for _, ci, _ in receipt["fit_row_matches"]))

    def test_empty_short_span_and_missing_rows_do_not_invent_candidates(self):
        for raw in ({"rows": []}, {"rows": [{"y": y, "candidates": [candidate(60)]}
                                           for y in range(20, 55)]}):
            result, receipt = self.assert_pool(raw, config(trials=32))
            self.assertEqual(result["pool"]["candidates"], [])
            self.assertEqual(receipt["candidate_count"], 0)

    def test_raw_config_policy_or_pool_detachment_is_rejected(self):
        source = self.fixture()
        for mutation in ("raw", "config", "policy", "pool"):
            raw, settings, result = copy.deepcopy(source)
            if mutation == "raw":
                raw["rows"][1]["candidates"][0]["center_x"] += .01
            elif mutation == "config":
                settings["seed"] += 1
            elif mutation == "policy":
                result["provenance"]["require_refit_support"] = False
            else:
                result["pool"]["candidates"][0]["slope"] += .01
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_pool_provenance(result, raw, settings, require_refit_support=True)

    def test_trial_pair_order_and_receipt_count_cannot_be_forged(self):
        source = self.fixture()
        for mutation in ("trial", "pair", "order", "missing", "boolean"):
            raw, settings, result = copy.deepcopy(source)
            receipts = result["provenance"]["candidates"]
            if mutation == "trial":
                receipts[0]["trial_index"] = settings["trials"]
            elif mutation == "pair":
                receipts[0]["sampled_pairs"].reverse()
            elif mutation == "order":
                receipts.reverse()
            elif mutation == "missing":
                receipts.pop()
            else:
                receipts[0]["candidate_index"] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_pool_provenance(result, raw, settings, require_refit_support=True)

    def test_rehashing_forged_line_or_final_support_cannot_pass_arithmetic_validation(self):
        source = self.fixture()
        for mutation in ("line", "final_support"):
            raw, settings, result = copy.deepcopy(source)
            item = result["pool"]["candidates"][0]
            if mutation == "line":
                item["intercept"] += .01
            else:
                item["row_matches"].pop()
            result["provenance"]["candidates"][0]["candidate_sha256"] = canonical_hash(item)
            result["provenance"]["pool_sha256"] = canonical_hash(result["pool"])
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_pool_provenance(result, raw, settings, require_refit_support=True)

    def test_json_transport_and_cap_prefixes_preserve_full_inventory(self):
        raw, settings, result = self.fixture()
        decoded = json.loads(json.dumps(json_ready(result), allow_nan=False))
        valid = validate_pool_provenance(decoded, raw, settings, require_refit_support=True)
        self.assertEqual(valid["candidate_count"], len(result["pool"]["candidates"]))
        capped = record_pool(raw, {**settings, "maximum_models": 1}, require_refit_support=True)
        self.assertEqual(canonical_hash(capped["pool"]), canonical_hash(result["pool"]))
        self.assertNotEqual(capped["provenance"]["config_sha256"], result["provenance"]["config_sha256"])

    def test_real_final_support_shrinkage_keeps_both_legacy_and_corrected_semantics(self):
        path = Path(__file__).parent / "fixtures/rod_refit_support_centers.json"
        fixture = json.loads(path.read_text(encoding="utf-8"))
        for frame, failure in zip(fixture["frames"], ("span", "rows")):
            raw, settings = observation(frame["rows"]), fixture["config"]
            old, _ = self.assert_pool(raw, settings, False)
            fixed, _ = self.assert_pool(raw, settings, True)
            self.assertGreater(violations(old["pool"], raw, settings)[failure], 0)
            self.assertEqual(violations(fixed["pool"], raw, settings), {"rows": 0, "span": 0})
            count = fixed["pool"]["sampling"]
            self.assertGreater(count["insufficient_refit_support"] + count["insufficient_refit_y_span"], 0)
            self.assertEqual(count["sampled_candidate_pairs"],
                count["insufficient_initial_support"] + count["insufficient_initial_y_span"]
                + count["insufficient_refit_support"] + count["insufficient_refit_y_span"]
                + count["hypotheses_before_deduplication"])


if __name__ == "__main__":
    unittest.main()
