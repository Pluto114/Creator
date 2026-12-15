"""Real serialization, worker, publication and Windows descendant contracts."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/src"), str(ROOT / "reconstruction/src"), str(ROOT / "scripts")]
from creator_eval import offline_seed_job as job  # noqa: E402
from creator_recon.infrastructure.process_supervisor import OwnedProcess  # noqa: E402
from run_offline_seed_job import supervise  # noqa: E402
from test_g2_live_seed_axis import fixture  # noqa: E402

spec = importlib.util.spec_from_file_location("review_format", ROOT / "blender_addon/creator_recon/bridge/review_payload.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class OfflineSeedJobContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def prepare(self, name="job", values=None):
        graph, seeds, actual, context = fixture() if values is None else values
        folder = self.root / name
        job.prepare(folder, document_id="test-document", row_key="analytic-contract",
                    graph=graph, seeds=seeds, actual=actual, context=context)
        return folder

    def test_typed_roundtrip_preserves_nan_dtype_shape_tuple_and_binding(self):
        values = list(fixture())
        values[3]["views"][2]["left"][0, 0] = np.nan
        folder = self.prepare(values=values)
        request, restored = job.load_inputs(folder, job.sha(folder / "request.json"))
        header = job.read_json(folder / "host-request.json")
        self.assertEqual(header["request_sha256"], job.sha(folder / "request.json"))
        self.assertEqual(header["document_id"], request["document_id"])
        self.assertLess((folder / "host-request.json").stat().st_size, 16384)
        with self.assertRaisesRegex(ValueError, "Host-bound"):
            supervise(folder, expected_sha="0" * 64)
        self.assertFalse((folder / "started.json").exists())
        self.assertEqual(request["binding"], job.live.input_binding(*values))
        self.assertTrue(np.isnan(restored["context"]["views"][2]["left"][0, 0]))
        self.assertEqual(restored["context"]["row_members"][0].dtype, np.dtype(bool))
        self.assertIsInstance(restored["context"]["association"]["assignments"][0], tuple)
        self.assertNotIn("NaN", (folder / "request.json").read_text())

    def test_real_worker_matches_direct_three_stage_computation_and_import(self):
        values = fixture()
        folder = self.prepare(values=values)
        self.assertEqual(supervise(folder), 0)
        expected = job.json_ready(job.live.refine_graph(values[0], binding=job.live.input_binding(*values),
            seed_points=values[1], actual_points=values[2], local_context=values[3]))
        self.assertEqual(job.read_json(folder / "result.json"), expected)
        payload, _ = review.load(folder / "review.json", "test-document")
        self.assertEqual(payload["candidate"]["segments"], expected["segments"])
        self.assertEqual(expected["live_seed_axis"]["seed_axis_fit_calls"], 1)
        with self.assertRaises(FileExistsError):
            supervise(folder)

    def test_array_tamper_and_shape_mismatch_and_path_escape_rejected(self):
        folder = self.prepare()
        codec = job.Codec(folder)
        path = folder / "arrays/000000.npy"
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "checksum"):
            job.load_inputs(folder, job.sha(folder / "request.json"))
        path.write_bytes(original)
        array = np.load(path, allow_pickle=False)
        node = dict(type="array", path="arrays/000000.npy", dtype=array.dtype.str,
                    shape=[999], sha256=job.sha(path))
        with self.assertRaisesRegex(ValueError, "shape"):
            codec.decode(node)
        node["path"] = "../outside.npy"
        with self.assertRaisesRegex(ValueError, "path"):
            codec.decode(node)

    def test_failed_parent_is_failed_task_and_never_importable(self):
        folder = self.prepare(values=(dict(state="error", segments=[]), None, None, None))
        self.assertEqual(supervise(folder), 1)
        self.assertEqual(job.read_json(folder / "completion.json")["state"], "failed")
        self.assertFalse((folder / "review.json").exists())

    def test_empty_passthrough_is_complete_without_fitting(self):
        folder = self.prepare(values=(dict(state="complete", segments=[], components=0), None, None, None))
        self.assertEqual(supervise(folder), 0)
        self.assertEqual(job.read_json(folder / "result.json")["live_seed_axis"]["seed_axis_fit_calls"], 0)

    def test_cancelled_task_has_one_terminal_and_no_import(self):
        folder = self.prepare()
        (folder / "cancel.request").touch()
        self.assertEqual(supervise(folder), 2)
        self.assertEqual(job.read_json(folder / "completion.json")["state"], "cancelled")
        self.assertFalse((folder / "review.json").exists())

    def test_incomplete_wrong_document_cancelled_and_modified_artifacts_rejected(self):
        folder = self.prepare()
        self.assertEqual(supervise(folder), 0)
        path = folder / "review.json"
        with self.assertRaisesRegex(ValueError, "document"):
            review.load(path, "new-document")
        with self.assertRaisesRegex(ValueError, "submitted job"):
            review.load(path, "test-document", expected_job=dict(job_id="different-job",
                document_id="test-document", request_sha256=job.sha(folder / "request.json")))
        final = folder / "completion.json"
        original = final.read_bytes()
        final.unlink()
        with self.assertRaises(FileNotFoundError):
            review.load(path, "test-document")
        final.write_bytes(original)
        (folder / "cancel.request").touch()
        with self.assertRaisesRegex(ValueError, "Cancelled"):
            review.load(path, "test-document")
        (folder / "cancel.request").unlink()
        with (folder / "result.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "checksum"):
            review.load(path, "test-document")

    def test_no_pickle_object_array_or_implicit_nonfinite_json(self):
        large = {"detector_values": [1.0] * 1100000}
        codec = job.Codec(self.root)
        encoded = codec.encode(large)
        self.assertEqual(encoded["type"], "json")
        self.assertEqual(codec.decode(encoded), large)
        with self.assertRaises(ValueError):
            job.Codec(self.root).encode(np.array([{}], dtype=object))
        path = self.root / "invalid.json"
        path.write_text('{"value": NaN}')
        with self.assertRaises(ValueError):
            job.read_json(path)
        values = list(copy.deepcopy(fixture()))
        folder = self.prepare(values=values)
        old = job.sha(folder / "request.json")
        with (folder / "request.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "Request checksum"):
            job.load_inputs(folder, old)

    @unittest.skipUnless(os.name == "nt", "Windows job contract")
    def test_terminate_close_and_host_crash_kill_real_descendants(self):
        for mode in ("terminate", "close", "host_crash"):
            with self.subTest(mode=mode):
                folder = self.root / mode
                folder.mkdir()
                marker = folder / "child.json"
                code = ("import subprocess,sys,time,json; from pathlib import Path; "
                        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                        f"Path({str(marker)!r}).write_text(json.dumps(p.pid)); time.sleep(60)")
                if mode == "host_crash":
                    host_code = (f"import sys,time; sys.path.insert(0,{str(ROOT / 'reconstruction/src')!r}); "
                                 "from creator_recon.infrastructure.process_supervisor import OwnedProcess; "
                                 f"p=OwnedProcess([sys.executable,'-c',{code!r}],cwd={str(folder)!r},log_path={str(folder / 'log')!r}); "
                                 "time.sleep(60)")
                    host = subprocess.Popen([sys.executable, "-c", host_code], creationflags=subprocess.CREATE_NO_WINDOW)
                    self.addCleanup(lambda p=host: p.poll() is None and p.kill())
                else:
                    child = OwnedProcess([sys.executable, "-c", code], cwd=folder, log_path=folder / "log")
                    self.addCleanup(child.close)
                deadline = time.monotonic() + 10
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(marker.exists())
                descendant = psutil.Process(json.loads(marker.read_text()))
                if mode == "host_crash":
                    host.kill()
                    host.wait(timeout=10)
                elif mode == "terminate":
                    child.terminate()
                else:
                    child.close()
                descendant.wait(timeout=10)
                self.assertFalse(descendant.is_running())


if __name__ == "__main__":
    unittest.main()
