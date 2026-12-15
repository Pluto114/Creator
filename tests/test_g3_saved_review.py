"""Data boundary checks for the offline Blender review format."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("review_payload", ROOT / "blender_addon/creator_recon/bridge/review_payload.py")
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def sample():
    segments = [[[0., 0., 0.], [0., 1., 0.]]]
    return dict(schema=review.SCHEMA, run_id="analytic-contract", row_key="test", control_label="cached control",
        gate_status="FAILED_FIXED_BATCH", research_status="G2_NOT_ACCEPTED_RESEARCH_ONLY",
        coordinate_space="saved_method_coordinates_without_display_transform", source_evaluation_sha256="a"*64,
        candidate=dict(state="complete", segments=segments, geometry_sha256=review.digest(segments)),
        control=dict(state="complete", segments=[], geometry_sha256=review.digest([])))


class SavedReviewContracts(unittest.TestCase):
    def test_explicit_failure_and_empty_control_preserved(self):
        value = sample()
        self.assertEqual(review.validate(value), value)

    def test_source_identity_and_schema_required(self):
        for field, value in (("source_evaluation_sha256", "bad"), ("schema", "unknown"),
                             ("research_status", "ACCEPTED"), ("coordinate_space", "unknown")):
            with self.subTest(field=field):
                payload = sample()
                payload[field] = value
                with self.assertRaises(ValueError):
                    review.validate(payload)

    def test_invalid_numeric_geometry_rejected(self):
        for value in (float("nan"), float("inf"), True, "0", 1e9):
            with self.subTest(value=value):
                payload = sample()
                payload["candidate"]["segments"][0][0][0] = value
                with self.assertRaises(ValueError):
                    review.validate(payload)

    def test_tampered_geometry_rejected(self):
        payload = sample()
        payload["candidate"]["segments"][0][1][1] = 2.
        with self.assertRaises(ValueError):
            review.validate(payload)

    def test_bounded_file_read_and_exact_file_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "review.json"
            raw = json.dumps(sample()).encode()
            path.write_bytes(raw)
            value, checksum = review.load(path)
            self.assertEqual(value, sample())
            self.assertEqual(checksum, review.hashlib.sha256(raw).hexdigest())
            with path.open("wb") as stream:
                stream.truncate(review.MAX_BYTES + 1)
            with self.assertRaises(ValueError):
                review.load(path)

    def test_zero_length_and_large_segment_counts_rejected(self):
        for segments in ([[[0, 0, 0], [0, 0, 0]]], sample()["candidate"]["segments"] * (review.MAX_SEGMENTS + 1)):
            payload = copy.deepcopy(sample())
            payload["candidate"].update(segments=segments, geometry_sha256=review.digest(segments))
            with self.assertRaises(ValueError):
                review.validate(payload)


if __name__ == "__main__":
    unittest.main()
