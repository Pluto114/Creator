"""Fresh two-track assembly and real persistence; no RGB, models or GT."""

import copy
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g2_source_aware_rgb_gap_pipeline as pipeline  # noqa: E402


class EmptyReadout:
    """Legal empty common output exercises the real admission/unified passthrough."""

    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def __call__(self, segments, policy):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("synthetic common readout execution failure")
        return dict(state="complete", segments=np.empty((0, 2, 3)), components=0,
                    selected_candidate=None, selected_source=None, input_count=2,
                    voxel_size=policy["voxel_size"], reason="synthetic_empty_readout",
                    invocation=self.calls)


class NoSeedRecovery:
    def recover(self, *args):
        raise AssertionError("An empty passthrough must not recover seeds")


def inputs(route="upgrade", changed=False):
    case = dict(case_id="synthetic", kind="synthetic", cohort="synthetic")
    plan = dict(process_res=504)
    parent = {arm: dict(state="base" if arm == "base" else "accepted",
                        segments=[] if arm == "base" else [[[0., 0., 1.], [0., 1., 1.]]])
              for arm in pipeline.ARMS}
    chosen = copy.deepcopy(parent)
    if changed:
        for arm in ("baseline", "baseline_boundary"):
            chosen[arm]["segments"] = [[[.1, 0., 1.], [.1, 1., 1.]]]
    base = dict(base_snapshot_id="b" * 64)
    context = dict(sha256="c" * 64)
    binding = dict(base_snapshot_id=base["base_snapshot_id"], context_sha256=context["sha256"],
                   case_route=route, chosen_native_producer=("source_aware_candidate" if route == "upgrade"
                       else "fresh_fixed_parent"), historical_parent_rows_used=False)
    return case, plan, parent, chosen, base, context, binding


def execute(*, route="upgrade", changed=False, fail_at=None):
    case, plan, parent, chosen, base, context, binding = inputs(route, changed)
    adapter, counts = EmptyReadout(fail_at), Counter()
    result = pipeline.assemble_rows(case, plan, parent, chosen, base, context, 2., adapter,
                                    NoSeedRecovery(), counts, binding)
    return result, counts, adapter, binding, chosen


class FreshRgbGapPipelineContracts(unittest.TestCase):
    def test_equal_geometry_reuses_complete_same_batch_rows_with_current_producer_and_real_export(self):
        for route in ("parent_retained", "upgrade"):
            with self.subTest(route=route):
                result, counts, adapter, binding, chosen = execute(route=route)
                self.assertFalse(result["parent_failed"])
                self.assertEqual(adapter.calls, 12)
                self.assertEqual(len(result["parent_rows"]), 12)
                self.assertEqual(len(result["rows"]), 12)
                self.assertEqual(len(result["reuses"]), 12)
                self.assertEqual(counts["failed_rows"], 0)
                self.assertEqual(counts["strategy_common_readout_calls"], 0)
                self.assertEqual(counts["parent_common_seed_axis_fit_calls"], 0)
                expected = {(arm, scale) for arm in pipeline.ARMS for scale in pipeline.SCALES}
                self.assertEqual({(row["variant"], row["fraction"]) for row in result["rows"]}, expected)
                for parent, current, receipt in zip(result["parent_rows"], result["rows"], result["reuses"]):
                    self.assertEqual(pipeline.canonical_hash(parent), pipeline.canonical_hash(current))
                    self.assertIsNot(parent, current)
                    self.assertEqual(receipt["parent_row_sha256"], pipeline.canonical_hash(parent))
                    self.assertEqual(receipt["source_binding"], binding)
                    self.assertEqual(receipt["native_input_sha256"],
                                     pipeline.canonical_hash(pipeline.value(chosen[current["variant"]])))
                    self.assertTrue(receipt["whole_record_unchanged"])
                    self.assertFalse(receipt["historical_cache"])
                    self.assertFalse(current["graph"]["live_seed_axis"]["cached_seed_candidates"])
                parent_dir = pipeline.ROOT / ".local/tmp"
                with tempfile.TemporaryDirectory(dir=parent_dir, prefix="rgb-gap-rows-") as temporary:
                    folder = Path(temporary)
                    self.assertTrue(folder.resolve().is_relative_to(parent_dir.resolve()))
                    path = folder / "rows.json"
                    pipeline.write(path, pipeline.export_diagnostics(result))
                    stored = pipeline.rgb.read(path)
                    self.assertEqual(pipeline.canonical_hash(stored["rows"]),
                                     pipeline.canonical_hash(result["parent_rows"]))
                    self.assertEqual(stored["reuses"][0]["source_binding"]["chosen_native_producer"],
                                     binding["chosen_native_producer"])

    def test_one_parent_readout_error_keeps_inventory_and_fails_the_entire_strategy(self):
        result, counts, adapter, _, _ = execute(changed=True, fail_at=1)
        self.assertTrue(result["parent_failed"])
        self.assertEqual((len(result["parent_rows"]), len(result["rows"])), (12, 12))
        self.assertEqual(adapter.calls, 12)
        self.assertEqual(counts["parent_failed_rows"], 1)
        self.assertEqual(counts["strategy_failed_rows"], 12)
        self.assertEqual(counts["failed_rows"], 13)
        self.assertEqual(counts["strategy_common_readout_calls"], 0)
        self.assertEqual(result["reuses"], [])
        self.assertIn("synthetic common readout", result["parent_rows"][0]["error"])
        self.assertTrue(all(row["graph"]["state"] == "error" and row["native_state"] == "error"
                            and row["error"] and row["gt_read"] is False for row in result["rows"]))

    def test_qualified_changed_readout_error_stays_error_and_does_not_restore_parent(self):
        result, counts, adapter, binding, _ = execute(changed=True, fail_at=13)
        self.assertFalse(result["parent_failed"])
        self.assertEqual(binding["case_route"], "upgrade")
        self.assertEqual(adapter.calls, 16)
        self.assertEqual(counts["parent_failed_rows"], 0)
        self.assertEqual(counts["strategy_common_readout_calls"], 4)
        self.assertEqual(counts["strategy_failed_rows"], 1)
        self.assertEqual(len(result["reuses"]), 8)
        failures = [row for row in result["rows"] if row["error"]]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["variant"], "baseline")
        self.assertEqual(failures[0]["native_segments"][0][0][0], .1)
        self.assertEqual(failures[0]["graph"]["state"], "error")
        self.assertTrue(all(row["error"] is None for row in result["parent_rows"]))
        lookup = {(row["variant"], row["fraction"]): row for row in result["parent_rows"]}
        for row in result["rows"]:
            if row["variant"] not in ("baseline", "baseline_boundary"):
                self.assertEqual(pipeline.canonical_hash(row),
                                 pipeline.canonical_hash(lookup[(row["variant"], row["fraction"])]))

    def test_real_parent_strategy_patch_paths_enable_withdraw_and_reopen_without_changing_base(self):
        parent_dir = pipeline.ROOT / ".local/tmp"
        with tempfile.TemporaryDirectory(dir=parent_dir, prefix="rgb-gap-patches-") as temporary:
            folder, bundle = Path(temporary), Path(temporary) / "bundle"
            self.assertTrue(folder.resolve().is_relative_to(parent_dir.resolve()))
            frames = [dict(frame_id="view_00", image_sha256="a" * 64, prediction_size_wh=[3, 3])]
            points = np.array([[0., 0., 1.], [0., 1., 1.]])
            ids = np.array([[0, 0, 0], [0, 1, 0]], dtype=np.uint32)
            pipeline.point.write_snapshot(bundle / "base", points, ids, frames=frames,
                world_frame_id="synthetic", length_unit="meter", source_prediction_sha256="b" * 64,
                point_policy="synthetic interface contract")
            base = pipeline.point.compose(bundle / "base")
            original = {path.name: path.read_bytes() for path in (bundle / "base").iterdir() if path.is_file()}
            source = folder / "source.json"
            pipeline.write(source, dict(gt_read=False))
            paths = set()
            for track in ("parent", "strategy"):
                for arm, segments in (("baseline", []), ("baseline_boundary", [[[0, 0, 1], [0, 1, 1]]])):
                    result = pipeline.persist(bundle, base, frames, track, arm,
                        dict(state="accepted" if segments else "rejected", segments=segments), source, "c" * 64)
                    self.assertTrue(result["base_bytes_preserved"] and result["withdrawn_bytes_equal"]
                                    and result["saved_views_reopened"])
                    manifest = pipeline.rgb.read(bundle / ("patch-" + track + "-" + arm) / "manifest.json")
                    self.assertEqual(manifest["metadata"]["method"]["version"], pipeline.VERSION)
                    self.assertEqual(manifest["metadata"]["method"]["id"], track + "-" + arm)
                    for state in ("enabled", "withdrawn"):
                        path = result[state + "_path"]
                        self.assertNotIn(path, paths)
                        paths.add(path)
                        self.assertTrue((pipeline.ROOT / path).is_file())
            self.assertEqual(len(paths), 8)
            self.assertEqual({path.name: path.read_bytes() for path in (bundle / "base").iterdir() if path.is_file()},
                             original)


if __name__ == "__main__":
    unittest.main()
