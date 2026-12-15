"""Narrow receipt and immutability checks for collecting completed G2 workers."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import recover_g2_resolution_collection as collector  # noqa: E402
import run_g2_resolution_batch as batch  # noqa: E402


def receipts():
    job = dict(case_id="chair01", process_res=756,
               source_folder=".runtime/experiments/fixed-upstream/repeat-0/chair01")
    capture = dict(pid=1001, case_id="chair01", process_res=756,
                   exit_code=0, timed_out=False, fresh_da3_calls=1,
                   returned_da3_calls=1, source_binding=copy.deepcopy(job),
                   failure=dict(stage="collect", reason=
                       "ValueError('Worker result/binding/PID/call count mismatch')"))
    started = dict(pid=2002, case_id="chair01", plan_sha256="frozen-plan-sha",
                   source_binding=copy.deepcopy(job))
    normal = dict(started, fresh_da3_calls=1, gt_read=False,
                  rows=[row for row in batch.inventory((756,)) if row["case_id"] == "chair01"])
    call = dict(pid=2002, process_res=756, count=1)
    returned = dict(pid=2002)
    return dict(capture=capture, started=started, normal=normal, call=call,
                returned=returned, job=job, plan_sha256="frozen-plan-sha")


class CollectionRecoveryContracts(unittest.TestCase):
    def test_distinct_launcher_accepts_only_consistent_actual_worker_receipts(self):
        values = receipts()
        result = collector.validate_worker_receipts(**values)
        self.assertEqual(result["launcher_pid"], 1001)
        self.assertEqual(result["worker_pid"], 2002)
        self.assertTrue(result["launcher_and_worker_pids_differ"])
        self.assertTrue(result["all_worker_receipt_pids_match"])
        changes = (
            ("normal", "pid", 2003),
            ("returned", "pid", 2003),
            ("started", "source_binding", dict(case_id="aframe01")),
            ("normal", "source_binding", dict(case_id="aframe01")),
            ("capture", "source_binding", dict(case_id="aframe01")),
            ("normal", "plan_sha256", "other-plan"),
            ("started", "plan_sha256", "other-plan"),
            ("call", "count", 2),
            ("call", "process_res", 504),
            ("capture", "exit_code", 1),
            ("capture", "timed_out", True),
            ("capture", "failure", dict(stage="inference", reason="out of memory")),
        )
        for document, field, changed in changes:
            changed_values = copy.deepcopy(values)
            changed_values[document][field] = changed
            with self.subTest(document=document, field=field), self.assertRaises(ValueError):
                collector.validate_worker_receipts(**changed_values)

    def test_recovery_requires_complete_unique_worker_inventory(self):
        values = receipts()
        rows = values["normal"]["rows"]
        self.assertEqual(len(rows), 12)
        for changed in (rows[:-1], rows[:-1] + [rows[0]], rows + [rows[0]]):
            changed_values = copy.deepcopy(values)
            changed_values["normal"]["rows"] = changed
            with self.subTest(row_count=len(changed)), self.assertRaises(ValueError):
                collector.validate_worker_receipts(**changed_values)

    def test_existing_recovery_refuses_without_overwriting_source_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            source, recovery = Path(directory) / "source-001", Path(directory) / "recovery-002"
            source.mkdir()
            recovery.mkdir()
            source_failure = source / "chair01-756-capture.json"
            old_recovery = recovery / "normal.json"
            source_failure.write_bytes(b'{"failure":{"stage":"collect"},"preserve":true}\n')
            old_recovery.write_bytes(b'{"already_exists":true}\n')
            before = {path: path.read_bytes() for path in (source_failure, old_recovery)}
            with patch.object(collector, "read") as read, self.assertRaises(FileExistsError):
                collector.collect(source, recovery)
            read.assert_not_called()
            self.assertEqual(before, {path: path.read_bytes() for path in before})
            self.assertEqual({path.name for path in source.iterdir()}, {source_failure.name})
            self.assertEqual({path.name for path in recovery.iterdir()}, {old_recovery.name})


if __name__ == "__main__":
    unittest.main()
