"""Small synthetic contracts for the new normal-to-acceptance display boundary."""

import copy
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('acceptance_export', ROOT / 'scripts/export_g3_acceptance_reviews.py')
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)
review = exporter.FORMAT


def sources():
    hashes = {name: str(i) * 64 for i, name in enumerate(
        ('plan.json', 'normal.json', 'manifest.json', 'evaluation.json'), 1)}
    normal = dict(run_id=review.RUN_ID, gt_read=False, plan_sha256=hashes['plan.json'],
        rows=[], parent_rows=[], **dict.fromkeys(exporter.FLAGS, True))
    for track, field in enumerate(('rows', 'parent_rows')):
        for res, rep in exporter.SCHEDULE:
            for case in review.CASES:
                for arm_index, arm in enumerate(exporter.ARMS):
                    for fraction in review.FRACTIONS:
                        x = track * 100 + rep * 10 + arm_index
                        common = [[[float(x), 0., 0.], [float(x), 1., 0.]]]
                        native = [] if arm == 'baseline' and case == 'coatstand01' else common
                        normal[field].append(dict(process_res=res, repeat=rep, case_id=case,
                            variant=arm, fraction=fraction, cohort='unseen_synthetic', gt_read=False,
                            error=None, graph=dict(state='complete', segments=common), native_state='complete',
                            native_source_state='unresolved' if not native else 'accepted', native_segments=native))
    manifest = dict(state='normal_complete', normal_sha256=hashes['normal.json'],
        plan_sha256=hashes['plan.json'], **dict.fromkeys(exporter.FLAGS, True))
    decision = dict(schema='g2-root-scope-decision-1', run_id=review.RUN_ID, formal_G2_GO=True,
        limited_synthetic_G2_GO=True, acceptance_scope=review.ACCEPTANCE_SCOPE, default_process_res=504,
        stable_promotion_allowed=False, independent_capture=False, evidence_sha256=hashes.copy(),
        default_quality_gate_passes=[True, True], strong_756_quality_gate_pass=False)
    evaluation = dict(run_id=review.RUN_ID, normal_sha256=hashes['normal.json'], plan_sha256=hashes['plan.json'],
        total_rows=144, applicable_scoring_slots=264,
        batch_summaries=[dict(process_res=res, repeat=rep, total_rows=48, scoring_errors=0,
            development_gate_passed=res == 504) for res, rep in exporter.SCHEDULE])
    return normal, manifest, decision, evaluation, hashes, 'a' * 64


class AcceptanceReviewContracts(unittest.TestCase):
    def test_all_fixed_pairs_preserve_empty_native_and_exact_repeat_zero_tracks(self):
        payloads = exporter.build_payloads(*sources())
        self.assertEqual(len(payloads), 32)
        self.assertEqual(len({name for name, _, _ in payloads}), 32)
        for name, label, value in payloads:
            self.assertTrue(name.isascii())
            self.assertIn(str(value['process_res']), label)
            self.assertEqual(value['source_normal_sha256'], '2' * 64)
            self.assertEqual(value['scope_applies_to_configuration'], value['process_res'] == 504)
            if value['representation'] == 'native' and value['case_id'] == 'coatstand01':
                self.assertEqual(value['candidate']['segments'], [])
                self.assertEqual(value['candidate']['state'], 'unresolved')
            else:
                self.assertEqual(value['candidate']['segments'][0][0][0], 1.)
            if value['representation'] == 'common':
                self.assertEqual(value['control']['segments'][0][0][0], 101. if value['comparison'] == 'parent' else 0.)
            elif value['comparison'] == 'ransac':
                self.assertEqual(value['control']['segments'][0][0][0], 4.)

    def test_detached_source_duplicate_row_and_wrong_batch_state_rejected(self):
        for fault in ('hash', 'duplicate', 'batch'):
            data = list(sources())
            if fault == 'hash':
                data[2]['evidence_sha256']['normal.json'] = 'b' * 64
            elif fault == 'duplicate':
                data[0]['rows'][1] = copy.deepcopy(data[0]['rows'][0])
            else:
                data[3]['batch_summaries'][-1]['development_gate_passed'] = True
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                exporter.build_payloads(*data)

    def test_bad_geometry_and_incompatible_scope_or_provenance_rejected(self):
        sample = exporter.build_payloads(*sources())[0][2]
        for fault in ('geometry', 'sha', 'scope', 'bool_resolution', 'extra_score'):
            payload = copy.deepcopy(sample)
            if fault == 'geometry':
                payload['candidate']['segments'][0][0][0] = float('nan')
            elif fault == 'sha':
                payload['source_normal_sha256'] = 'invalid'
            elif fault == 'scope':
                payload['process_res'] = 756
                payload['row_key'] = review.row_key(payload)
            elif fault == 'bool_resolution':
                payload['repeat'] = False
            else:
                payload['score'] = .9
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                review.validate(payload)

    def test_evaluation_projection_ignores_row_scores_and_geometry(self):
        metadata = sources()[3]
        source = dict(metadata, rows=[dict(graph='not display geometry', score=999,
            nested=['a string with \\" and } ]', {'another': [1, 2, 3]}])], truth_hashes={'unused': 'c' * 64})
        source['batch_summaries'][0]['irrelevant_numeric_scores'] = {'do_not_export': 123}
        expected = copy.deepcopy(metadata)
        expected['batch_summaries'][0].pop('irrelevant_numeric_scores')
        self.assertEqual(exporter.evaluation_metadata(json.dumps(source).encode()), expected)


if __name__ == '__main__':
    unittest.main()
