"""Synthetic inventory, metadata-boundary and exact-number contract checks."""

import copy
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import g2_acceptance_repeatability as audit  # noqa: E402


def fixture(empty=False):
    normal = dict(rows=[], parent_rows=[], workers=[], repeatability_cases=[],
                  execution_complete=True, all_workers_complete=True, evaluation_allowed=True)
    for repeat in (0, 1):
        prefix = f".runtime/acceptance/rep-{repeat:02d}/cases/r01"
        normal["workers"].append(dict(repeat=repeat, case_id="r01", case_path=prefix,
            exit_code=0, timed_out=False, pid=200+repeat, elapsed_seconds=1.0+repeat,
            success=True, process_tree_drained=True,
            counts=dict(fresh_rgb=1, fresh_da3=1)))
        for track, field in (("strategy", "rows"), ("parent", "parent_rows")):
            for arm in ("base", "baseline"):
                segments = [] if empty or arm == "base" else [[[0., 0., 0.], [0., 1., 0.]]]
                normal[field].append(dict(repeat=repeat, case_id="r01", variant=arm, fraction=.0025,
                    native_state="complete", native_source_state="base" if arm == "base" else "accepted",
                    native_segments=copy.deepcopy(segments), error=None, gt_read=False,
                    reader_elapsed_seconds=10.0+repeat,
                    graph=dict(state="complete", segments=copy.deepcopy(segments), axis=dict(radius=.1)),
                    pre_admission_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                    pre_unified_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                    unified_route="passthrough", unified_input_binding=dict(source="a"*64),
                    seed_recovery=dict(receipt_path=prefix+"/recovered-seeds/seed.json", receipt_sha256="b"*64)))
        documents = {kind: dict(kind=kind, state="complete", unknown=dict(keep=True))
                     for kind in audit.REQUIRED_ARTIFACTS}
        documents["rgb"].update(elapsed_seconds=float(repeat+1), frames=[dict(view_id="v0", observations=[1., 2.])])
        documents["native_flow"].update(family_receipts=[dict(path=prefix+"/family-0.json", sha256="a"*64)],
            result=dict(route="parent_retained", native_segments=[[[0., 0., 0.], [0., 1., 0.]]]))
        documents["integration"].update(elapsed_seconds=float(repeat+1), points_sha256="c"*64)
        documents["case_normal"].update(pid=100+repeat, repeat=repeat, elapsed_seconds=float(repeat+1))
        normal["repeatability_cases"].append(dict(repeat=repeat, case_id="r01",
            environment_semantics=dict(device="synthetic", packages=dict(numpy="frozen")),
            input_semantics=dict(rgb=["a"*64], method=dict(seed=0)),
            artifact_receipts={kind: audit.semantic_receipt(document, kind, prefix)
                               for kind, document in documents.items()}))
    return normal


def compare(normal):
    return audit.compare_repeatability(normal, expected_case_ids=("r01",),
        arms=("base", "baseline"), scales=(.0025,))


class RepeatabilityContract(unittest.TestCase):
    def test_complete_equal_inventory_and_no_mutation(self):
        normal = fixture()
        before = copy.deepcopy(normal)
        report = compare(normal)
        self.assertTrue(report["repeatability_pass"])
        self.assertTrue(report["output_repeatability_pass"])
        self.assertEqual(report["observed_slot_count"], 8)
        self.assertEqual(len(report["slot_inventory"]), 8)
        self.assertEqual(report["output_counts"]["nonempty_graph_rows"], 4)
        self.assertIsNone(report["quality_pass"])
        self.assertEqual(normal, before)

    def test_missing_row_and_duplicate_balanced_count_do_not_pass(self):
        for duplicate in (False, True):
            normal = fixture()
            normal["rows"].pop()
            if duplicate:
                normal["rows"].append(copy.deepcopy(normal["rows"][-1]))
            report = compare(normal)
            self.assertFalse(report["inventory_complete"])
            self.assertFalse(report["output_repeatability_pass"])
            self.assertTrue(any(i["kind"] == "missing_slot" for i in report["inventory_issues"]))
            if duplicate:
                self.assertTrue(any(i["kind"] == "duplicate_slot" for i in report["inventory_issues"]))
                self.assertEqual(len(report["slot_inventory"]), 8)

    def test_duplicate_or_missing_case_evidence_does_not_pass(self):
        for field in ("workers", "repeatability_cases"):
            normal = fixture()
            normal[field][1] = copy.deepcopy(normal[field][0])
            result = compare(normal)
            self.assertFalse(result["repeatability_pass"])
            self.assertTrue(any(i["kind"] == "duplicate_case" for i in result["inventory_issues"]))
        normal = fixture()
        normal["repeatability_cases"][1]["artifact_receipts"].pop("native_flow")
        self.assertFalse(compare(normal)["inventory_complete"])

    def test_equal_empty_and_abstention_are_reproducible_not_quality(self):
        normal = fixture(empty=True)
        for row in normal["rows"] + normal["parent_rows"]:
            row["native_source_state"] = "abstained"
        report = compare(normal)
        self.assertTrue(report["repeatability_pass"])
        self.assertTrue(report["all_outputs_empty"])
        self.assertEqual(report["output_counts"]["abstained_rows"], 8)
        self.assertIsNone(report["quality_pass"])
        normal["rows"] = []
        normal["parent_rows"] = []
        report = compare(normal)
        self.assertFalse(report["repeatability_pass"])
        self.assertFalse(report["all_outputs_empty"])

    def test_equal_failed_inventory_preserved_but_no_pass(self):
        normal = fixture(empty=True)
        for row in normal["rows"] + normal["parent_rows"]:
            row.update(error="synthetic failure", native_state="error", graph=dict(state="error", segments=[]))
        for worker in normal["workers"]:
            worker["exit_code"] = 3
        report = compare(normal)
        self.assertTrue(report["output_semantics_equal"])
        self.assertTrue(report["inventory_complete"])
        self.assertFalse(report["execution_successful"])
        self.assertFalse(report["repeatability_pass"])
        self.assertEqual(len(report["execution_failures"]), 10)
        self.assertEqual(len(report["slot_inventory"]), 8)

    def test_nested_graph_unknown_state_route_and_one_ulp_changes(self):
        changes = [lambda row: row["graph"].update(new_unknown_field={"same_name": 0}),
                   lambda row: row.update(native_source_state="rejected"),
                   lambda row: row.update(unified_route="rejected_seed"),
                   lambda row: row["graph"]["axis"].update(radius=math.nextafter(.1, math.inf)),
                   lambda row: row["native_segments"][0][1].__setitem__(1, math.nextafter(1., math.inf))]
        for change in changes:
            normal = fixture()
            change(normal["rows"][-1])
            report = compare(normal)
            self.assertFalse(report["output_repeatability_pass"])
            self.assertFalse(report["repeatability_pass"])

    def test_unknown_row_worker_and_artifact_fields_are_not_dropped(self):
        normal = fixture()
        normal["rows"][-1]["unrecognized_path"] = ".runtime/acceptance/rep-01/geometry/point"
        result = compare(normal)
        self.assertTrue(result["output_repeatability_pass"])
        self.assertFalse(result["repeatability_pass"])
        normal = fixture()
        normal["workers"][1]["unexpected_algorithm_state"] = "changed"
        self.assertFalse(compare(normal)["complete_trace_semantics_equal"])
        normal = fixture()
        normal["repeatability_cases"][1]["artifact_receipts"]["native_flow"]["unknown"] = True
        self.assertFalse(compare(normal)["complete_trace_semantics_equal"])

    def test_exact_path_scope_does_not_rewrite_geometry_or_prefix_siblings(self):
        left = dict(family_receipts=[dict(path="run/a/family.json")], result=dict(path="run/a/geometry"))
        right = dict(family_receipts=[dict(path="run/b/family.json")], result=dict(path="run/b/geometry"))
        lr, rr = (audit.semantic_receipt(value, "native_flow", prefix)
                  for value, prefix in ((left, "run/a"), (right, "run/b")))
        self.assertNotEqual(lr["semantic_sha256"], rr["semantic_sha256"])
        self.assertEqual(len(lr["normalizations"]), 1)
        right["result"] = copy.deepcopy(left["result"])
        self.assertEqual(lr["semantic_sha256"], audit.semantic_receipt(right, "native_flow", "run/b")["semantic_sha256"])
        sibling = audit.semantic_receipt(dict(family_receipts=[dict(path="run/ab/family.json")]), "native_flow", "run/a")
        self.assertEqual(sibling["normalizations"], [])
        with self.assertRaises(ValueError):
            audit.semantic_receipt(dict(family_receipts=[dict(path="run/a/../geometry")]), "native_flow", "run/a")

    def test_no_global_timing_or_hash_filter(self):
        left = dict(elapsed_seconds=1., graph=dict(elapsed_seconds=.1), parent_row_sha256="a"*64)
        right = copy.deepcopy(left)
        right["elapsed_seconds"] = 3.
        self.assertEqual(audit.semantic_receipt(left, "integration")["semantic_sha256"],
                         audit.semantic_receipt(right, "integration")["semantic_sha256"])
        right["graph"]["elapsed_seconds"] = .2
        self.assertNotEqual(audit.semantic_receipt(left, "integration")["semantic_sha256"],
                            audit.semantic_receipt(right, "integration")["semantic_sha256"])
        right = copy.deepcopy(left)
        right["parent_row_sha256"] = "b"*64
        self.assertNotEqual(audit.semantic_receipt(left, "integration")["semantic_sha256"],
                            audit.semantic_receipt(right, "integration")["semantic_sha256"])

    def test_stream_digest_matches_canonical_json_and_exact_numbers(self):
        data = dict(z=[None, False, True, 1, 1., -.0, "数值"], a=dict(b=.1))
        expected = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
            allow_nan=False, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(audit.semantic_receipt(data, "generic")["original_json_sha256"], expected)
        a, b = (audit.semantic_receipt(value, "generic") for value in (dict(x=1), dict(x=1.)))
        self.assertNotEqual(a["semantic_sha256"], b["semantic_sha256"])
        self.assertEqual(a["exact_numeric_sha256"], b["exact_numeric_sha256"])
        self.assertNotEqual(a["exact_numeric_sha256"], audit.semantic_receipt(dict(x=True), "generic")["exact_numeric_sha256"])
        for invalid in (float("nan"), float("inf"), (1, 2), {1: "key"}):
            with self.assertRaises(ValueError):
                audit.semantic_receipt(invalid, "generic")

    def test_environment_input_and_malformed_rows_block_claim(self):
        for field in ("environment_semantics", "input_semantics"):
            normal = fixture()
            normal["repeatability_cases"][1][field]["changed"] = True
            report = compare(normal)
            self.assertFalse(report["fixed_environment_and_inputs_equal"])
            self.assertFalse(report["output_repeatability_pass"])
        normal = fixture()
        normal["rows"][-1]["graph"] = None
        self.assertFalse(compare(normal)["execution_successful"])
        for state in ("failed", "unavailable", "unknown_future_state"):
            normal = fixture()
            normal["rows"][-1]["graph"]["state"] = state
            self.assertFalse(compare(normal)["execution_successful"])
        normal = fixture()
        normal["rows"][-1]["repeat"] = True
        self.assertFalse(compare(normal)["inventory_complete"])
        for name in audit.OUTPUT_FIELDS:
            normal = fixture()
            for row in normal["rows"] + normal["parent_rows"]:
                row.pop(name)
            self.assertFalse(compare(normal)["output_repeatability_pass"])

    def test_supervision_flags_and_undrained_tree_block_execution(self):
        for flag in ("execution_complete", "all_workers_complete", "evaluation_allowed"):
            for missing in (False, True):
                normal = fixture()
                if missing:
                    normal.pop(flag)
                else:
                    normal[flag] = False
                self.assertFalse(compare(normal)["output_repeatability_pass"])
        for flag in ("success", "process_tree_drained"):
            normal = fixture()
            normal["workers"][1][flag] = False
            self.assertFalse(compare(normal)["execution_successful"])


if __name__ == "__main__":
    unittest.main()
