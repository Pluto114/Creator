"""Non-author synthetic contracts: no GT, saved score, model, or point-cloud IO."""

import copy
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_g2_multiview_continuous as evaluator  # noqa: E402
import run_g2_multiview_continuous as runner  # noqa: E402
from test_g2_evidence_finite_factorial_runner import row, stored  # noqa: E402
from test_g2_finite_interval_witness import context, graph, refine  # noqa: E402


def source_rows(resolutions=(504, 756), factors=None):
    rows = [row(res, case, arm, scale) for res in resolutions for case in runner.CASES
        for arm in runner.ARMS for scale in runner.SCALES]
    if factors is not None:
        rows = [dict(copy.deepcopy(item), factorial_variant=factor) for factor in factors for item in rows]
    return {field: copy.deepcopy(rows) for field in ("rows", "parent_rows")}


def source_catalog_fixture(normal=None):
    sources = [dict(run_id=f"synthetic-{res}", normal_sha256=str(res)) for res in (504, 756)]
    config = dict(source_runs=sources, historical_factorial_source=dict(normal_sha256="historical"))
    plan = dict(config=config)
    docs, hashes = {}, {}
    for resolution, source in zip((504, 756), sources):
        path = ROOT / ".runtime/experiments" / source["run_id"] / "normal.json"
        docs[path], hashes[path] = source_rows((resolution,)), source["normal_sha256"]
    path = runner.HISTORICAL / "normal.json"
    docs[path], hashes[path] = source_rows(factors=runner.FAMILIES[1:4]), "historical"
    normal = source_rows(factors=runner.FACTORS) if normal is None else normal
    normal["plan_sha256"] = "plan"
    hashes[runner.RUN / "normal.json"] = "current"
    return plan, normal, docs, hashes


def restored_fixture():
    restored = Mock()
    restored.context = dict(sha256="same-association", views=[dict(value=1.)], raw_frames=[])
    restored.restore.return_value = dict(local_context=None, evidence_binding=dict(file_sha_verified=True))
    return restored


def fake_finite(parent, *, binding, context, native_segments):
    result = copy.deepcopy(parent)
    result["finite_evidence_replay"] = dict(input_binding=binding, synthetic=True)
    return result


class MultiviewContinuousContracts(unittest.TestCase):
    def test_all_failed_normal_preserves_480_slots_and_blocks_score_entry(self):
        candidates = {field: [stored(item) for item in items] for field, items in source_rows().items()}
        hashes = {runner.relative(runner.saved.source_folder(res, case) / "normal.json"): "source"
            for res in (504, 756) for case in runner.CASES}
        plan = dict(environment={"synthetic": True}, direct_hashes=hashes)
        real_digest = runner.digest
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            run = Path(temporary)
            with patch.object(runner, "RUN", run), patch.object(runner, "frozen_plan", return_value=(plan, {"plan_sha256": "plan"})), \
                 patch.object(runner, "environment", return_value=plan["environment"]), \
                 patch.object(runner, "read", return_value=candidates), \
                 patch.object(runner, "digest", side_effect=lambda p: "candidate" if p == runner.CANDIDATES / "normal.json" else real_digest(p)), \
                 patch.object(runner.saved, "SavedEvidenceCase", side_effect=ValueError("synthetic source unavailable")), \
                 patch.object(runner, "build_catalog", return_value=dict(execution_complete=False, rows=[])):
                self.assertEqual(runner.normal(), 1)
            normal = json.loads((run / "normal.json").read_text(encoding="utf-8"))
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            rows = normal["rows"] + normal["parent_rows"]
            identities = {(r["multiview_replay"]["track"], r["factorial_variant"], *runner.slot(r)) for r in rows}
            self.assertEqual(len(rows), 480)
            self.assertEqual(len(identities), 480)
            self.assertEqual(normal["counts"]["worker_failures"], 10)
            self.assertTrue(all(r["graph"] is None and r["error"] for r in rows))
            self.assertEqual(manifest["state"], "normal_failed")
            self.assertFalse(normal["evaluation_allowed"])
            documents = {"normal.json": normal, "manifest.json": manifest, "metric-inputs.json": {"gt_read": False}}
            with patch.object(runner, "frozen_plan", return_value=(plan, {})), \
                 patch.object(evaluator, "read", side_effect=lambda p: documents[p.name]), \
                 patch.object(evaluator.reference, "load_source_normal", side_effect=AssertionError("score-entry crossed")):
                with self.assertRaisesRegex(ValueError, "Complete successful new normal"):
                    evaluator.verify_normal()

    def test_catalog_exact_1440_sources_and_missing_duplicate_failure(self):
        plan, normal, docs, hashes = source_catalog_fixture()
        with patch.object(runner, "read", side_effect=docs.__getitem__), patch.object(runner, "digest", side_effect=hashes.__getitem__):
            catalog = runner.build_catalog(plan, normal)
            self.assertTrue(catalog["execution_complete"])
            self.assertEqual(Counter(r["family"] for r in catalog["rows"]), {family: 240 for family in runner.FAMILIES})
            for record in catalog["rows"]:
                document = normal if record["family"] in runner.FACTORS else docs[ROOT / record["source_normal_path"]]
                field = "rows" if record["track"] == "strategy" else "parent_rows"
                original = next(r for r in document[field] if runner.slot(r) == runner.slot(record)
                    and (record["family"] == "original" or r["factorial_variant"] == record["family"]))
                self.assertEqual(record["source_row_sha256"], runner.canonical_hash(original))
                self.assertEqual(record["common_segments"], original["graph"]["segments"])
            hashes[runner.HISTORICAL / "normal.json"] = "mutated"
            with self.assertRaisesRegex(ValueError, "Metric input normal changed"):
                runner.build_catalog(plan, normal)
        for rows in (catalog["rows"][:-1], catalog["rows"][:-1] + catalog["rows"][:1]):
            with self.assertRaisesRegex(ValueError, "Complete unique 1440"):
                runner.validate_catalog(dict(rows=rows))
        damaged = copy.deepcopy(catalog)
        damaged["rows"][-1].update(error="synthetic", common_state=None, common_segments=None)
        self.assertFalse(runner.validate_catalog(damaged))

    def test_pre_score_gate_rejects_catalog_geometry_detached_from_source(self):
        plan, normal, docs, hashes = source_catalog_fixture()
        with patch.object(runner, "read", side_effect=docs.__getitem__), patch.object(runner, "digest", side_effect=hashes.__getitem__):
            expected = runner.build_catalog(plan, normal)
        changed = copy.deepcopy(expected)
        changed["rows"][0]["common_segments"][0][0][0] += .1
        # Structure is still complete; exact source projection, not row counts, must reject it.
        self.assertTrue(runner.validate_catalog(changed))
        normal.update(gt_read=False, execution_complete=True, all_workers_complete=True, evaluation_allowed=True,
            workers=[{}]*10, case_evidence=[{}]*10, counts={name: 0 for name in ("failed_rows", "failed_parent_rows",
                "worker_failures", "fresh_rgb_calls", "fresh_da3_calls", "fresh_native_calls", "fresh_reader_calls",
                "fresh_association_searches", "fresh_fit_calls")})
        manifest = dict(state="normal_complete", gt_read=False, execution_complete=True, all_workers_complete=True,
            evaluation_allowed=True, normal_sha256="normal", metric_inputs_sha256="catalog", plan_sha256="plan")
        documents = {"normal.json": normal, "manifest.json": manifest, "metric-inputs.json": changed}
        with patch.object(runner, "frozen_plan", return_value=(plan, {"plan_sha256": "plan"})), \
             patch.object(evaluator, "read", side_effect=lambda p: documents[p.name]), \
             patch.object(evaluator, "digest", side_effect=lambda p: {"normal.json": "normal", "metric-inputs.json": "catalog"}[p.name]), \
             patch.object(runner, "build_catalog", return_value=expected), \
             patch.object(evaluator.reference, "load_source_normal", side_effect=AssertionError("later source loading reached")):
            with self.assertRaisesRegex(ValueError, "Complete exact 1440-source"):
                evaluator.verify_normal()

    def test_historical_960_scores_require_sha_policy_truth_and_unique_inventory(self):
        originals = source_rows()
        historical = source_rows(factors=runner.FAMILIES[1:4])
        historical.update(normal_sha256="normal", plan_sha256="plan", physical_policy=evaluator.reference.POLICY,
            quality_delta_epsilon=evaluator.EPSILON, truth_hashes={"cohort": "truth"})
        plan = dict(config=dict(historical_factorial_source=dict(evaluation_sha256="evaluation", normal_sha256="normal", plan_sha256="plan")))
        with patch.object(evaluator.reference, "load_source_scores", return_value=originals), \
             patch.object(evaluator.reference, "source_truth_declarations", return_value={"cohort": {"sha256": "truth"}}), \
             patch.object(evaluator, "read", return_value=historical), patch.object(evaluator, "digest", return_value="evaluation") as digest:
            scores, _ = evaluator.load_historical_scores(plan, {})
            self.assertEqual(len(scores), 960)
            digest.return_value = "changed"
            with self.assertRaisesRegex(ValueError, "Frozen historical score"):
                evaluator.load_historical_scores(plan, {})
            digest.return_value = "evaluation"
            for mutate in (lambda r: r["truth_hashes"].update(cohort="changed"),
                           lambda r: r["rows"].pop(), lambda r: r["rows"].append(copy.deepcopy(r["rows"][0])),
                           lambda r: r.update(quality_delta_epsilon=1.)):
                changed = copy.deepcopy(historical)
                mutate(changed)
                with patch.object(evaluator, "read", return_value=changed), self.assertRaises(ValueError):
                    evaluator.load_historical_scores(plan, {})

    def test_continuous_false_uses_direct_complement_even_when_precision_rounds_one(self):
        old = dict(recovery_fraction=.9, precision_fraction=1., false_predicted_length_m=5e-11,
            prediction_length_m=1e9, guarded_gap_false_length_m=0.)
        new = dict(old, recovery_fraction=.8, false_predicted_length_m=2e-11)
        result = evaluator.continuous_comparison(old, new)
        self.assertAlmostEqual(result["false_length_delta_m"], -3e-11, delta=1e-25)
        self.assertTrue(result["false_length_reduction"])
        self.assertFalse(result["clean_recovery_loss"])
        self.assertTrue(evaluator.continuous_comparison(dict(old, false_predicted_length_m=0.), new)["clean_recovery_loss"])

    def test_continuous_diagnostic_cannot_change_legacy_retention(self):
        legacy = dict(available=True, recovery_gain=True, any_declared_improvement=True,
            recovery_loss=False, clean_recovery_loss=False, false_length_increase=False,
            guarded_gap_increase=False, false_length_reduction=False, guarded_gap_reduction=False)
        diagnostic = evaluator.continuous_comparison(None, None)
        native = dict(geometry_and_state_exact=True, sampled_exact=True, continuous_exact=False)
        result = evaluator.family_summary([legacy], [diagnostic], [native], [])
        self.assertTrue(result["legacy_sampled"]["development_retention_gate_passed"])
        self.assertFalse(result["continuous_native_exact"])
        self.assertFalse(result["continuous_diagnostic"]["protection"])
        for changed, errors in ((dict(native, sampled_exact=False), []), (native, ["sampled-error"])):
            self.assertFalse(evaluator.family_summary([legacy], [diagnostic], [changed], errors)
                ["legacy_sampled"]["development_retention_gate_passed"])

    def test_cache_distinguishes_context_native_candidate_and_rebinds_output(self):
        original, restored, cache, counts = row(), restored_fixture(), {}, Counter()
        with patch.object(runner.finite, "refine_graph", side_effect=fake_finite) as transform:
            first, reused = runner.execute_factors(original, stored(original), restored, cache, counts, "candidate")
            self.assertFalse(reused)
            self.assertTrue(runner.execute_factors(original, stored(original), restored, cache, counts, "candidate")[1])
            restored.context["views"][0]["value"] = 2.
            self.assertFalse(runner.execute_factors(original, stored(original), restored, cache, counts, "candidate")[1])
            other = copy.deepcopy(original)
            other["native_segments"] = [[[0., 0., 0.], [0., 2., 0.]]]
            self.assertFalse(runner.execute_factors(other, stored(other), restored, cache, counts, "candidate")[1])
            self.assertFalse(runner.execute_factors(other, stored(other), restored, cache, counts, "other-candidate")[1])
        self.assertEqual(transform.call_count, 3)  # Candidate seal changes full binding, but identical finite geometry can reuse.
        self.assertEqual(restored.restore.call_count, 5)
        for factor, (output, binding) in first.items():
            self.assertEqual(output["multiview_evidence"]["input_binding"], binding)
            self.assertEqual(binding["factorial_variant"], factor)
            self.assertEqual(output["multiview_evidence"]["output_segments_sha256"], runner.canonical_hash(output["segments"]))
        wrong = stored(original)
        wrong["unknown_original_field"]["preserve"] = False
        with self.assertRaises(ValueError):
            runner.candidate_pair(original, wrong)

    def test_transform_error_and_mutation_cannot_become_successful_cached_rows(self):
        original, restored, cache, counts = row(), restored_fixture(), {}, Counter()
        with patch.object(runner.finite, "refine_graph", side_effect=ValueError("synthetic finite failure")) as transform:
            outputs = [r for track in ("parent", "strategy") for r in
                runner.replay_row(original, stored(original), track, "source", restored, cache, counts, "candidate")]
        self.assertEqual(transform.call_count, 1)
        self.assertEqual(len(outputs), 4)
        self.assertTrue(all(r["graph"] is None and r["error"] and not r["multiview_replay"]["success"] for r in outputs))

        def mutation(parent, **kwargs):
            kwargs["context"]["views"][0]["value"] += 1
            return fake_finite(parent, **kwargs)

        with patch.object(runner.finite, "refine_graph", side_effect=mutation):
            outputs = runner.replay_row(original, stored(original), "parent", "source", restored, {}, Counter(), "candidate")
        self.assertTrue(all(r["error"] and r["graph"] is None for r in outputs))

    def test_fast_finite_adapter_preserves_old_geometry_and_rejects_binding_mutation(self):
        for intervals, positives in ((((.5, 8.5),), tuple(range(1, 9))),
                                     (((.5, 8.5),), (1, 2, 3, 5, 6, 7, 8)),
                                     (((2.2, 2.3),), tuple(range(1, 9))), ((), ())):
            parent, ctx = graph(intervals), context(positives)
            ctx["raw_frames"] = []
            native = [[[0., -20., 1.], [0., 20., 1.]]]
            binding = runner.finite.input_binding(parent, ctx, native)
            fast = runner.finite.refine_graph(parent, binding=binding, context=ctx, native_segments=native)
            np.testing.assert_array_equal(fast["segments"], refine(parent, ctx, native)["segments"])
            self.assertEqual(fast["finite_evidence_replay"]["output_segments_sha256"], runner.canonical_hash(fast["segments"]))
            metadata = dict(parent, arbitrary_metadata="geometry irrelevant")
            self.assertEqual(binding, runner.finite.input_binding(metadata, ctx, native))
            changed = copy.deepcopy(ctx)
            changed["views"][0]["left"][1, 0] = 99.
            for actual_context, actual_native in ((changed, native), (ctx, [])):
                with self.assertRaisesRegex(ValueError, "Finite evidence input changed"):
                    runner.finite.refine_graph(parent, binding=binding, context=actual_context, native_segments=actual_native)


if __name__ == "__main__":
    unittest.main(verbosity=2)
