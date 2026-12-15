"""Same-process and venv-launcher identity contracts without launching workers."""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_g2_resolution_batch as runner  # noqa: E402


def worker_receipts(worker_pid=2002):
    job = dict(case_id="chair01", process_res=756,
               source_folder=".runtime/experiments/fixed-upstream/repeat-0/chair01")
    capture = dict(launcher_pid=1001, case_id="chair01", process_res=756, exit_code=0,
                   timed_out=False, termination=None, fresh_da3_calls=1, returned_da3_calls=1,
                   source_binding=copy.deepcopy(job))
    started = dict(pid=worker_pid, case_id="chair01", plan_sha256="fixed-plan-sha",
                   source_binding=copy.deepcopy(job))
    data = dict(pid=worker_pid, case_id="chair01", plan_sha256="fixed-plan-sha",
                source_binding=copy.deepcopy(job), gt_read=False, fresh_da3_calls=1,
                rows=[row for row in runner.inventory((756,)) if row["case_id"] == "chair01"])
    return dict(capture=capture, data=data, started=started,
                call=dict(pid=worker_pid, process_res=756, count=1),
                returned=dict(pid=worker_pid), job=job, plan_sha256="fixed-plan-sha")


class WorkerIdentityContracts(unittest.TestCase):
    def test_launcher_and_worker_may_be_distinct(self):
        result = runner.validate_completed_worker(**worker_receipts())
        self.assertEqual(result["launcher_pid"], 1001)
        self.assertEqual(result["worker_pid"], 2002)
        self.assertTrue(result["all_worker_receipt_pids_match"])

    def test_launcher_and_worker_may_be_the_same(self):
        result = runner.validate_completed_worker(**worker_receipts(worker_pid=1001))
        self.assertEqual(result["launcher_pid"], 1001)
        self.assertEqual(result["worker_pid"], 1001)
        self.assertTrue(result["all_worker_receipt_pids_match"])

    def test_job_plan_receipt_pid_and_call_budget_mismatches_are_rejected(self):
        values = worker_receipts()
        changes = (
            ("job", "source_folder", ".runtime/experiments/wrong-source"),
            ("capture", "source_binding", dict(case_id="aframe01")),
            ("data", "source_binding", dict(case_id="aframe01")),
            ("started", "source_binding", dict(case_id="aframe01")),
            ("data", "plan_sha256", "wrong-plan"),
            ("started", "plan_sha256", "wrong-plan"),
            ("data", "pid", 2003),
            ("started", "pid", 2003),
            ("call", "pid", 2003),
            ("returned", "pid", 2003),
            ("capture", "fresh_da3_calls", 2),
            ("capture", "returned_da3_calls", 0),
            ("data", "fresh_da3_calls", 2),
            ("call", "count", 2),
            ("call", "process_res", 504),
        )
        for document, field, value in changes:
            changed = copy.deepcopy(values)
            changed[document][field] = value
            with self.subTest(document=document, field=field), self.assertRaises(ValueError):
                runner.validate_completed_worker(**changed)


if __name__ == "__main__":
    unittest.main()
