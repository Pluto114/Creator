"""Resolution adapter contracts; synthetic CPU inputs, no model or fit calls."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_g2_acceptance_756 as runner  # noqa: E402


def plan_fixture():
    cases = [dict(case_id=cid, kind="synthetic", cohort="synthetic", frames=[dict(
        view_id=f"view_{i:02d}", size_wh=[640, 480], rgb=f"synthetic/{cid}/{i}.png", rgb_sha256="a"*64)
        for i in range(5)]) for cid in runner.CASES]
    return dict(cases=cases, cad={}, method={}, anchors={cid: [] for cid in runner.CASES},
        expected_frames=25, inherited_annotations=30, process_res=504,
        environment=dict(seeds=dict(python=0, numpy=0, torch=0)), local_model={}, method_sha256="b"*64,
        source_hashes={}, direct_hashes={}, config=dict(worker_timeout_seconds=1800, model="large"))


def cameras():
    return [dict(view_id=f"view_{i:02d}", state="validated",
        K_index=[[723.1234567, 0., 319.5], [0., 726.7654321, 239.5], [0., 0., 1.]],
        world_to_camera_cv=[[1., 0., 0., float(i)/10], [0., 1., 0., 0.], [0., 0., 1., 0.]])
        for i in range(5)]


def report_fixture():
    shapes = dict(depth=[5, 574, 756], conf=[5, 574, 756], intrinsics=[5, 3, 3],
                  extrinsics=[5, 3, 4], processed_images=[5, 574, 756, 3])
    return dict(process_res=756, process_res_method="upper_bound_resize", prediction_sha256="c"*64,
        outputs={name: dict(shape=shape, dtype="uint8" if name == "processed_images" else "float32")
                 for name, shape in shapes.items()})


class Acceptance756Contracts(unittest.TestCase):
    def temporary(self):
        return tempfile.TemporaryDirectory(prefix="g2-756-contract-", dir=ROOT / ".local/tmp")

    def test_mock_prepare_overrides_loader_504_before_frozen_plan(self):
        with self.temporary() as tmp:
            run = Path(tmp) / "prepared"
            plan = plan_fixture()
            with patch.object(runner, "RUN", run), patch.object(runner.inputs, "prepare_inputs", return_value=plan), \
                    patch.object(runner, "runtime_environment", return_value=plan["environment"]), \
                    patch.object(runner, "source_paths", return_value={Path(runner.__file__).resolve()}):
                self.assertEqual(runner.prepare(), 0)
            saved = runner.read(run / "plan.json")
            self.assertEqual(saved["process_res"], 756)
            self.assertEqual(saved["config"]["process_res"], 756)
            self.assertEqual(saved["config"]["expected_total_rows"], 120)
            self.assertEqual(saved["config"]["repeat_ids"], [0])
            self.assertEqual(saved["cases"], plan["cases"])

    def test_worker_passes_actual_756_to_smoke_and_preserves_stop_failure(self):
        with self.temporary() as tmp:
            run, plan = Path(tmp), plan_fixture()
            plan["process_res"] = 756
            source = dict(state="complete", cameras=cameras())
            with patch.object(runner, "RUN", run), \
                    patch.object(runner, "frozen_plan", return_value=(plan, dict(plan_sha256="d"*64))), \
                    patch.object(runner, "runtime_environment", return_value=plan["environment"]), \
                    patch.object(runner.pipeline, "fresh_rgb", return_value=source), \
                    patch.object(runner.smoke_da3, "run", side_effect=RuntimeError("synthetic stop before model")) as inference:
                with self.assertRaisesRegex(RuntimeError, "synthetic stop before model"):
                    runner.worker(0, "r01")
            args = inference.call_args.args[0]
            self.assertEqual(args.process_res, 756)
            self.assertEqual(args.model, "large")
            self.assertEqual(len(args.images), 5)
            self.assertTrue(inference.call_args.kwargs["inference_options"]["align_to_input_ext_scale"])
            failure = runner.read(run / "rep-00/cases/r01/failure.json")
            self.assertEqual(failure["stage"], "fresh_da3")
            self.assertEqual(failure["counts"]["fresh_da3_calls"], 1)

    def test_installed_cpu_preprocessor_and_camera_point_adapter_use_756_by_574(self):
        from depth_anything_3.utils.io.input_processor import InputProcessor

        originals = cameras()
        edge, ext = runner.point.camera_inputs(originals)
        tensor, size_hw, processed_k, _ = InputProcessor()._process_one(
            np.zeros((480, 640, 3), dtype=np.uint8), ext[0], edge[0],
            process_res=756, process_res_method="upper_bound_resize")
        self.assertEqual(size_hw, (574, 756))
        self.assertEqual(tuple(tensor.shape), (3, 574, 756))
        expected = edge[0].copy()
        expected[:1] *= 756/640.
        expected[1:2] *= 567/480.
        expected[:1] *= 1.
        expected[1:2] *= 574/567.
        np.testing.assert_array_equal(processed_k, expected)
        native = dict(depth=np.ones((5, 574, 756), np.float32),
            intrinsics=np.repeat(processed_k.astype(np.float32)[None], 5, axis=0), extrinsics=ext[:, :3].astype(np.float32))
        index, exported_e, lifted = runner.point.exported_cameras(native, originals, [640, 480])
        scale = np.array([756, 574], float)/[640, 480]
        expected_lifted = np.diag([*(1/scale), 1.]) @ native["intrinsics"].astype(float)
        expected_lifted[:, :2, 2] -= .5
        np.testing.assert_array_equal([row["K_index"] for row in lifted], expected_lifted)
        self.assertEqual(lifted[0]["camera_source"], "exact_conditioned_prediction_export_lifted_to_original_RGB")
        sparse = np.full((5, 574, 756), np.nan, np.float32)
        for y, x in ((0, 0), (287, 378), (573, 755)):
            sparse[:, y, x] = 1.
        points, ids = runner.point.materialize(sparse, index, exported_e)
        self.assertEqual(points.shape, (15, 3))
        self.assertEqual(ids[:, 1:].max(axis=0).tolist(), [573, 755])
        self.assertEqual(runner.point.source_roundtrip(points, ids, sparse, index, exported_e)["pixel_checks"], 15)

    def test_report_and_point_frames_reject_504_or_wrong_patch_rounding(self):
        report = report_fixture()
        runner.validate_prediction_resolution(report)
        for bad in (dict(process_res=504), dict(process_res_method="upper_bound_crop")):
            with self.assertRaises(ValueError):
                runner.validate_prediction_resolution(dict(report, **bad))
        bad = copy.deepcopy(report)
        bad["outputs"]["depth"]["shape"] = [5, 567, 756]
        with self.assertRaises(ValueError):
            runner.validate_prediction_resolution(bad)
        case = plan_fixture()["cases"][0]
        frames = [dict(frame_id=f["view_id"], image_sha256=f["rgb_sha256"], prediction_size_wh=[756, 574])
                  for f in case["frames"]]
        base = dict(metadata=dict(frames=frames, source_prediction_sha256=report["prediction_sha256"]),
            arrays={name: dict(shape=[2169720, 3]) for name in ("points", "point_ids")})
        with patch.object(runner, "read", return_value=base):
            runner.validate_point_resolution(ROOT, case, report, dict(full_point_count=2169720))
            base["metadata"]["frames"][0]["prediction_size_wh"] = [504, 378]
            with self.assertRaises(ValueError):
                runner.validate_point_resolution(ROOT, case, report, dict(full_point_count=2169720))

    def test_single_repeat_failures_preserve_120_correctly_labelled_slots(self):
        with self.temporary() as tmp:
            run, plan = Path(tmp), plan_fixture()
            plan["process_res"] = 756
            capture = dict(command=[], exit_code=1, timed_out=False, process_tree_drained=True, elapsed_seconds=.01)
            with patch.object(runner, "RUN", run), \
                    patch.object(runner, "frozen_plan", return_value=(plan, dict(plan_sha256="d"*64))), \
                    patch.object(runner, "runtime_environment", return_value=plan["environment"]), \
                    patch.object(runner, "supervise", side_effect=lambda *args: copy.deepcopy(capture)) as dispatch:
                self.assertEqual(runner.normal(), 1)
            data = runner.read(run / "normal.json")
            self.assertEqual(dispatch.call_count, 5)
            self.assertEqual((len(data["rows"]), len(data["parent_rows"])), (60, 60))
            self.assertTrue(all(row["process_res"] == 756 and row["repeat"] == 0
                                for row in data["rows"]+data["parent_rows"]))
            self.assertFalse(data["evaluation_allowed"])
            self.assertEqual(runner.read(run / "manifest.json")["expected_total_rows"], 120)
            bad = copy.deepcopy(data["rows"])
            bad[0]["process_res"] = 504
            with self.assertRaises(ValueError):
                runner.inventory(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
