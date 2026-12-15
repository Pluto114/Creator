"""Unified offline task contracts without repeating host lifecycle experiments."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/src"), str(ROOT / "scripts")]
from creator_eval import offline_axis_job as job  # noqa: E402
from run_offline_axis_job import supervise  # noqa: E402
from test_g2_rejected_seed_axis import rejected  # noqa: E402
from test_g2_unified_seed_axis import admitted  # noqa: E402


def inputs(route="rejected_seed"):
    if route == "rejected_seed":
        pre, graph, seeds, actual, context = rejected()
    elif route == "admitted_seed":
        graph, pre, seeds, actual, context = admitted()
    else:
        pre = dict(state="complete", segments=[], components=0)
        graph = job.method.admission.admit_graph(pre, None)
        seeds = actual = context = None
    return dict(graph=graph, pre_admission_graph=pre, seeds=seeds, actual=actual, context=context)


class OfflineAxisJobContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def prepare(self, name="job", values=None):
        folder = self.root / name
        job.prepare(folder, document_id="axis-document", row_key="analytic", **(values or inputs()))
        return folder

    def rewrite(self, folder, name, *, values_change=None, request_change=None):
        request, values = job.load_inputs(folder, job.sha(folder / "request.json"))
        revised = self.root / name
        revised.mkdir()
        if values_change:
            values_change(values)
        request["inputs"] = job.Codec(revised).encode(values)
        if request_change:
            request_change(request)
        job.write_json(revised / "request.json", request)
        return revised

    def test_all_three_routes_publish_exact_child_graphs_and_bound_host_headers(self):
        for route in ("admitted_seed", "rejected_seed", "passthrough"):
            with self.subTest(route=route):
                values = inputs(route)
                folder = self.prepare(route, values)
                request = job.read_json(folder / "request.json")
                self.assertEqual(request["route"], route)
                header = job.read_json(folder / "host-request.json")
                self.assertEqual(header["schema"], "creator-offline-axis-host-1")
                self.assertEqual(header["request_sha256"], job.sha(folder / "request.json"))
                expected = job.method.refine_graph(values["graph"], binding=request["binding"],
                    pre_admission_graph=values["pre_admission_graph"], seed_points=values["seeds"],
                    actual_points=values["actual"], local_context=values["context"])
                self.assertEqual(job.execute(folder, header["request_sha256"]), 0)
                self.assertEqual(job.read_json(folder / "result.json"), job.json_ready(expected))
                self.assertNotIn("unified_seed_axis", job.read_json(folder / "result.json"))
                self.assertFalse((folder / "completion.json").exists())
                self.assertEqual(job.read_json(folder / "review.json")["gate_status"], "UNASSESSED")

    def test_context_nan_dtype_and_pregraph_are_preserved_in_binding(self):
        values = inputs()
        values["context"]["views"][2]["left"][0, 0] = np.nan
        folder = self.prepare(values=values)
        request, restored = job.load_inputs(folder, job.sha(folder / "request.json"))
        self.assertEqual(request["binding"], job._binding(values))
        self.assertTrue(np.isnan(restored["context"]["views"][2]["left"][0, 0]))
        self.assertEqual(restored["context"]["row_members"][0].dtype, np.dtype(bool))
        self.assertEqual(job._binding(restored), job._binding(values))

    def test_schema_version_stage_route_and_source_substitution_rejected(self):
        folder = self.prepare()
        changes = {
            "schema": lambda r: r.update(schema="creator-offline-seed-request-1"),
            "version": lambda r: r.update(method_version="live-seed-axis-1"),
            "stage": lambda r: r.update(input_stage="saved_quantized_parent"),
            "route": lambda r: r.update(route="passthrough"),
            "source": lambda r: r.update(sources={}),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                revised = self.rewrite(folder, name, request_change=change)
                with self.assertRaises(ValueError):
                    job.load_inputs(revised, job.sha(revised / "request.json"))

    def test_pregraph_camera_and_point_tamper_cannot_reuse_binding(self):
        folder = self.prepare()
        def pregraph(values):
            values["pre_admission_graph"]["diagnostic_tag"] = "changed"
        def camera(values):
            values["context"]["views"][0]["K_index"][0, 0] += .01
        def points(values):
            values["seeds"][0, 0] += .01
        for change in (pregraph, camera, points):
            with self.subTest(change=change.__name__):
                revised = self.rewrite(folder, change.__name__, values_change=change)
                with self.assertRaisesRegex(ValueError, "binding|pre/post preserved fields"):
                    job.load_inputs(revised, job.sha(revised / "request.json"))

    def test_missing_pregraph_context_or_unused_passthrough_inputs_are_rejected(self):
        for name in ("missing_pregraph", "missing_context", "unused_passthrough"):
            with self.subTest(name=name):
                values = inputs("passthrough" if name == "unused_passthrough" else "rejected_seed")
                if name == "missing_pregraph":
                    values["pre_admission_graph"] = None
                elif name == "missing_context":
                    values["context"] = None
                else:
                    values["seeds"] = np.zeros((1, 3))
                with self.assertRaises(ValueError):
                    self.prepare(name, values)
                self.assertFalse((self.root / name).exists())

    def test_cancelled_execute_and_wrong_host_digest_publish_no_completion(self):
        folder = self.prepare()
        expected = job.sha(folder / "request.json")
        with self.assertRaisesRegex(ValueError, "Host-bound"):
            supervise(folder, expected_sha="0"*64)
        self.assertFalse((folder / "started.json").exists())
        (folder / "cancel.request").touch()
        self.assertEqual(job.execute(folder, expected), 2)
        self.assertFalse((folder / "ready.json").exists())
        self.assertFalse((folder / "result.json").exists())

    def test_result_publication_and_task_preparation_are_single_use(self):
        folder = self.prepare()
        expected = job.sha(folder / "request.json")
        self.assertEqual(job.execute(folder, expected), 0)
        result_sha = job.sha(folder / "result.json")
        with self.assertRaises(FileExistsError):
            job.execute(folder, expected)
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(job.sha(folder / "result.json"), result_sha)
        json.loads((folder / "request.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
