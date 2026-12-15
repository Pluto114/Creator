"""Atomic case routing through real qualification, export and twelve-row assembly."""

import copy
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g2_source_aware_stage as stage  # noqa: E402
from test_g2_joint_raw_association import IMAGE_CONFIG, association_settings  # noqa: E402
from test_g2_source_aware_identity import mixed_family  # noqa: E402


def stage_inputs(*, accepted, same_geometry):
    """In-memory bound synthetic payloads; qualification and output writes stay real."""
    args = mixed_family("contradicted" if accepted else "supported")
    source, views, observations = args["expected_source"], args["original_views"], args["observations"]
    refinement, bundle = args["refinement"], args["baseline_bundle"]
    frames = [dict(view_id=view["view_id"], observations=raw) for view, raw in zip(views, observations)]
    raw = dict(state="complete", gt_read_during_inference=False, frames=frames)
    families, payloads = [], {}
    expanded = copy.deepcopy(frames)
    for vi, (view, frame) in enumerate(zip(views, expanded)):
        path = "analytic-family-" + str(vi)
        pool = dict(candidates=view["candidates"])
        families.append(dict(view_id=view["view_id"], path=path))
        payloads[path] = dict(family=dict(pool=pool, family_source_accounting_complete=True))
        frame.update(pool=pool, pool_sha256=stage.canonical_hash(pool), full_pool_count=len(pool["candidates"]),
                     retained_pool_count=len(pool["candidates"]))
    cylinder = copy.deepcopy(refinement["association"])
    cylinder["cylinder_support"] = dict(surviving_original_ordinals=[0, 1])
    candidate = dict(association=refinement["association"], views=refinement["views"],
                     bundles=dict(baseline=bundle, cylinder_support=copy.deepcopy(bundle)), cylinder=cylinder)
    payloads.update(raw=raw, old_native=dict(cameras=[]), context={},
                    parent=dict(association=source), candidate=candidate,
                    refinement=dict(refinement=refinement))
    case = dict(case_id="analytic", kind="synthetic", cohort="synthetic", process_res=504,
                raw_path="raw", native_path="old_native", context_path="context", fixed_native_path="parent",
                joint_native_path="candidate", joint_refinement_path="refinement", base_path="analytic-base",
                base_snapshot_id="b" * 64, context_sha256="c" * 64, cameras_sha256="d" * 64,
                readout_evidence_sha256=stage.canonical_hash(frames), native_evidence_sha256=stage.canonical_hash(expanded),
                families=families, anchors=args["anchors"], base_array_hashes={}, camera_span_m=2.)
    chosen = copy.deepcopy(bundle["proposals"][0]["finite"]["segments"])
    rows = []
    for arm in stage.ARMS:
        for fraction in stage.SCALES:
            state = "base" if arm == "base" else "accepted" if same_geometry else "unresolved"
            geometry = np.asarray(chosen).tolist() if same_geometry and arm != "base" else []
            rows.append(dict(case_id=case["case_id"], cohort=case["cohort"], kind=case["kind"], process_res=504,
                             variant=arm, fraction=fraction, native_state="complete", native_source_state=state,
                             native_segments=copy.deepcopy(geometry), base_snapshot_id=case["base_snapshot_id"],
                             context_sha256=case["context_sha256"], error=None, gt_read=False,
                             graph=dict(state="complete", segments=[]),
                             historical_receipt=dict(keep_verbatim=[arm, fraction, "parent-producer"])))
    plan = dict(reference_rows=rows, direct_input_hashes={name: "a" * 64 for name in payloads},
                pipeline_source_hashes={}, source_identities=dict(run_id="analytic-successful-parent"),
                method=dict(candidate_cap=8, association_common=association_settings(),
                            extent=args["extent_config"], image_hypotheses=IMAGE_CONFIG))
    return args, case, plan, payloads, chosen


class SourceAwareStageContracts(unittest.TestCase):
    def execute(self, *, accepted, same_geometry, readout_error=False, binding_error=False):
        args, case, plan, payloads, chosen = stage_inputs(accepted=accepted, same_geometry=same_geometry)
        if binding_error:
            payloads["refinement"]["refinement"]["input_sha256"] = "0" * 64
        parent = stage.ROOT / ".local/tmp"
        self.assertTrue(parent.resolve().is_relative_to(stage.ROOT.resolve()))
        with tempfile.TemporaryDirectory(dir=parent, prefix="source-aware-stage-") as temporary, ExitStack() as stack:
            run = Path(temporary)
            self.assertTrue(run.resolve().is_relative_to(parent.resolve()))
            bound = Mock()
            bound.load.side_effect = lambda path: copy.deepcopy(payloads[path])
            stack.enter_context(patch.object(stage.common, "BoundInputs", return_value=bound))
            stack.enter_context(patch.object(stage.pipeline, "native_views", return_value=copy.deepcopy(args["original_views"])))
            stack.enter_context(patch.object(stage, "_dependency", side_effect=lambda row, case, plan:
                                            dict(native_input=stage._value(row), parent_receipt=row["historical_receipt"])))
            route = stack.enter_context(patch.object(stage, "choose_route", wraps=stage.choose_route))
            restore = stack.enter_context(patch.object(stage.original, "restore_context",
                                                      return_value=dict(sha256=case["context_sha256"])))
            boundary = stack.enter_context(patch.object(stage.g2.method, "refine_boundary",
                                                       return_value=dict(state="accepted", segments=chosen)))
            compose = stack.enter_context(patch.object(stage.point, "compose",
                return_value=dict(base_snapshot_id=case["base_snapshot_id"], points=np.zeros((1, 3)))))
            adapter = Mock(side_effect=RuntimeError("analytic readout execution error"))
            reader = stack.enter_context(patch.object(stage.g2, "BracketedOccupancyReadout", return_value=adapter))
            stack.enter_context(patch.object(stage.common, "FreshSeeds", return_value=object()))
            counts = Counter()
            result = stage.prepare_snapshot(run, plan, case, counts=counts)
            receipt = stage.read(run / "cases/analytic/stage-receipt.json")
            qualified = run / "cases/analytic/qualification.json"
            qualification = stage.read(qualified) if qualified.exists() else None
            calls = dict(route=route.call_count, restore=restore.call_count, boundary=boundary.call_count,
                         compose=compose.call_count, reader=reader.call_count, readout=adapter.call_count)
            if not readout_error:
                self.assertEqual(adapter.call_count, 0)
            return result, receipt, qualification, counts, calls, plan

    def test_normal_failure_retains_whole_parent_and_equal_upgrade_reuses_whole_rows(self):
        for accepted, expected in ((False, "parent_retained"), (True, "upgrade")):
            with self.subTest(route=expected):
                result, receipt, qualification, counts, calls, plan = self.execute(accepted=accepted, same_geometry=True)
                self.assertEqual(result["case_route"], expected)
                self.assertEqual(result["errors"], {})
                self.assertEqual(stage.canonical_hash(result["rows"]), stage.canonical_hash(plan["reference_rows"]))
                self.assertEqual(len(result["cached_keys"]), 12)
                self.assertEqual(result["inputs"], {})
                self.assertEqual(counts["qualified_case_route_" + expected], 1)
                self.assertEqual(calls, dict(route=1, restore=0, boundary=0, compose=0, reader=0, readout=0))
                self.assertEqual(receipt["case_route"], expected)
                self.assertEqual(qualification["case_route"], expected)
                self.assertFalse(qualification["normalization_complete"])
                expected_family = "candidate_family" if accepted else "parent_native_family"
                self.assertEqual(receipt["source_binding"]["chosen_native_producer"],
                                 receipt["source_binding"][expected_family])
                for cache in result["cache_receipts"]:
                    self.assertTrue(cache["record_kept_verbatim"])
                    self.assertFalse(cache["historical_receipts_relabelled"])
                    self.assertEqual(cache["case_route"], expected)

    def test_qualified_changed_case_readout_errors_stay_visible_without_parent_reroute(self):
        result, receipt, qualification, counts, calls, _ = self.execute(
            accepted=True, same_geometry=False, readout_error=True)
        self.assertEqual(result["case_route"], "upgrade")
        self.assertEqual(qualification["case_route"], "upgrade")
        self.assertEqual(receipt["case_route"], "upgrade")
        self.assertEqual(calls["route"], 1)
        self.assertEqual(calls["boundary"], 1)
        self.assertEqual(calls["readout"], 6)
        failures = [row for row in result["rows"] if row["error"]]
        self.assertEqual(len(failures), 6)
        self.assertEqual({row["variant"] for row in failures}, {"baseline", "cylinder_support", "baseline_boundary"})
        self.assertEqual({row["fraction"] for row in failures}, set(stage.SCALES))
        self.assertTrue(all("analytic readout execution error" in row["error"] for row in failures))
        self.assertEqual(len(result["cached_keys"]), 6)
        self.assertEqual(counts["preparation_failed_rows"], 6)
        self.assertEqual(counts["qualified_case_route_parent_retained"], 0)

    def test_malformed_qualification_or_source_binding_is_error_never_normal_retention(self):
        arms = {name: dict(state="accepted", source_aware_gate=dict(passed=True)) for name in stage.NATIVE_ARMS}
        for mutation in ("missing", "not_bool", "inconsistent"):
            broken = copy.deepcopy(arms)
            if mutation == "missing":
                broken["baseline"].pop("source_aware_gate")
            elif mutation == "not_bool":
                broken["baseline"]["source_aware_gate"]["passed"] = 1
            else:
                broken["baseline"]["state"] = "unresolved"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                stage.choose_route(broken)
        result, receipt, qualification, counts, calls, _ = self.execute(
            accepted=True, same_geometry=True, binding_error=True)
        self.assertEqual(result["case_route"], "error")
        self.assertEqual(receipt["case_route"], "error")
        self.assertIsNone(qualification)
        self.assertEqual(calls["route"], 0)
        self.assertEqual(len(result["rows"]), 12)
        self.assertTrue(all(row["error"] for row in result["rows"]))
        self.assertEqual(result["cached_keys"], [])
        self.assertEqual(counts["qualified_case_route_parent_retained"], 0)


if __name__ == "__main__":
    unittest.main()
