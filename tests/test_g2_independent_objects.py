"""Four synthetic-input contracts; no generated config, GT, model, or score reads."""

import copy
import hashlib
import itertools
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import blender_g2_independent_pack as blender  # noqa: E402
import prepare_g2_independent_pack as prepare  # noqa: E402
import run_g2_independent_objects as runner  # noqa: E402


def synthetic_cases():
    return [dict(case_id=case_id, frames=[dict(
        view_id=f"view_{index:02d}",
        rgb=f"data/inputs/{blender.RUN_ID}/{case_id}/view_{index:02d}.png",
        rgb_sha256=hashlib.sha256(f"{case_id}/{index}".encode()).hexdigest(),
        size_wh=[640, 480], guide_xyxy=[[319.5, 20], [319.5, 459]],
        guide_source="fixed_screen_coordinates_independent_of_target_geometry")
        for index in range(5)]) for case_id in ("basket01", "truss01")]


def synthetic_manifest():
    return prepare.normal_manifest(synthetic_cases(), "supplied-cad.json", "c" * 64, {})


def synthetic_anchors(manifest):
    return dict(cases=[dict(case_id=case["case_id"], annotation_state="complete", anchors=[
        dict(view_id=frame["view_id"], xy=[300., y], uncertainty_xy_px=[.5, .5],
             rgb_sha256=frame["rgb_sha256"])
        for frame in case["frames"] if frame["view_id"] in ("view_00", "view_03")
        for y in (100., 150., 200.)]) for case in manifest["cases"]])


class IndependentObjectContracts(unittest.TestCase):
    def test_normal_manifest_excludes_target_and_camera_sentinels_without_mutation(self):
        cases = synthetic_cases()
        sentinel = "FORBIDDEN_GENERATION_TRUTH_SENTINEL"
        for case in cases:
            case.update(target_segments=sentinel, generation_parameters={"secret": sentinel})
            for frame in case["frames"]:
                frame.update(world_to_camera_cv=sentinel, depth_gt=sentinel,
                             rendered_target_projection=sentinel)
        before = copy.deepcopy(cases)
        result = prepare.normal_manifest(cases, "supplied-cad.json", "c" * 64, {})
        self.assertNotIn(sentinel, json.dumps(result))
        self.assertEqual([case["case_id"] for case in result["cases"]], ["basket01", "truss01"])
        for case in result["cases"]:
            self.assertEqual(set(case), {"case_id", "frames"})
            self.assertEqual(len(case["frames"]), 5)
            for frame in case["frames"]:
                self.assertEqual(set(frame), {"view_id", "rgb", "rgb_sha256", "size_wh",
                                             "guide_xyxy", "guide_source"})
        result["cases"][0]["frames"][0]["guide_xyxy"][0][0] = -1
        self.assertEqual(cases, before)

    def test_renderer_accepts_only_fixed_screen_guide_not_target_projection(self):
        request = dict(config=dict(run_id=blender.RUN_ID, generator=dict(
            guide_xyxy=[[319.5, 20], [319.5, 459]],
            guide_source="fixed_screen_coordinates_independent_of_target_geometry"),
            cases=[dict(case_id="basket01", acquisition_kind="controlled_synthetic_test",
                        independent_capture=False, split="test")]))
        blender.validate_request(request)
        for change in ("screen_coordinate", "guide_source", "world_endpoints"):
            changed = copy.deepcopy(request)
            if change == "screen_coordinate":
                changed["config"]["generator"]["guide_xyxy"][0][0] += 1
            elif change == "guide_source":
                changed["config"]["generator"]["guide_source"] = "projected_target"
            else:
                changed["config"]["cases"][0]["guide_endpoints"] = [[0, 0, 0], [0, 0, 1]]
            with self.subTest(change=change), self.assertRaises(ValueError):
                blender.validate_request(changed)

    def test_anchors_bind_rgb_and_distinguish_explicit_annotation_failure(self):
        manifest = synthetic_manifest()
        anchors = synthetic_anchors(manifest)
        result = runner.validate_anchors(anchors, manifest)
        self.assertEqual({key: len(value) for key, value in result.items()},
                         {"basket01": 6, "truss01": 6})
        failed = copy.deepcopy(anchors)
        failed["cases"][0].update(annotation_state="failed", anchors=[], failure=dict(
            stage="rgb_annotation", reason="preselected_view_unidentifiable", view_id="view_03"))
        failure_result = runner.validate_anchors(failed, manifest)
        self.assertEqual(failure_result["basket01"], [])
        self.assertEqual(len(failure_result["truss01"]), 6)
        for change in ("wrong_rgb", "unexplained_empty", "failure_changes_view", "repeated_row"):
            changed = copy.deepcopy(failed if change == "failure_changes_view" else anchors)
            if change == "wrong_rgb":
                changed["cases"][0]["anchors"][0]["rgb_sha256"] = "0" * 64
            elif change == "unexplained_empty":
                changed["cases"][0]["anchors"] = []
            elif change == "failure_changes_view":
                changed["cases"][0]["failure"]["view_id"] = "view_02"
            else:
                changed["cases"][0]["anchors"][1]["xy"][1] = 100.
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_anchors(changed, manifest)

    def test_inventory_retains_all_failure_rows_and_rejects_missing_or_duplicates(self):
        expected = set(itertools.product(
            ("basket01", "truss01"), (504, 756),
            ("base", "baseline", "cylinder_support", "depth_tls_single_span",
             "depth_ransac_single_span", "baseline_boundary"), (.0025, .005)))
        inventory = runner.inventory()
        self.assertEqual(len(inventory), 48)
        self.assertEqual({runner.row_key(row) for row in inventory}, expected)
        failures = []
        reason = "preselected_view_unidentifiable"
        for case_id, resolution in itertools.product(("basket01", "truss01"), (504, 756)):
            rows = runner.failed_rows(case_id, resolution, reason)
            runner.validate_rows(rows, case_id=case_id, process_res=resolution)
            self.assertEqual(len(rows), 12)
            for row in rows:
                self.assertEqual(row["graph"], dict(state="error", reason=reason, segments=[]))
                self.assertEqual(row["error"], reason)
                self.assertIsNone(row["reader_elapsed_seconds"])
            failures.extend(rows)
        runner.validate_rows(failures)
        self.assertEqual({runner.row_key(row) for row in failures}, expected)
        for rows in (failures[:-1], failures[:-1] + [failures[0]], failures + [failures[0]]):
            with self.subTest(row_count=len(rows)), self.assertRaises(ValueError):
                runner.validate_rows(rows)


if __name__ == "__main__":
    unittest.main()
