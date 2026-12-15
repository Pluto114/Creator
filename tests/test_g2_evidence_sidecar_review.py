"""Independent sidecar contracts: failed rows, manifest isolation and mutation."""
import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/src'))
from creator_eval import evidence_sidecar_store as sidecar  # noqa: E402

SPEC = importlib.util.spec_from_file_location('sidecar_runner_review', ROOT / 'scripts/run_g2_evidence_sidecar.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def row(label='one', payload=None):
    return dict(error=None, slot=label, unknown={'future': [None, False, -0.0]},
        graph={'state': 'complete', 'segments': [[[0, 0, 0], [1, 0, 0]]],
               'multiview_evidence': {'selection': {'audit': [1, 2, 3]} if payload is None else payload,
                                     'finite': None, 'future_receipt': {'keep': 'verbatim'}}})


class IndependentSidecarReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / 'objects'

    def test_errors_unknown_fields_and_literal_reference_objects_survive(self):
        literal = {'$creator_evidence_ref': '0' * 64}
        rows = [row(), {'error': 'worker failed', 'graph': None,
                'unknown': literal}, {'error': {'message': 'kept'}, 'graph': {'state': 'failed'},
                'future': {'$creator_evidence_ref': ['literal', 'not a path']}}]
        pristine = json.dumps(rows, sort_keys=True, allow_nan=False)
        packed, manifest = sidecar.pack_rows(rows, self.folder)
        actual = sidecar.unpack_rows(packed, self.folder, manifest)
        self.assertEqual(json.dumps(actual, sort_keys=True, allow_nan=False), pristine)
        self.assertEqual(json.dumps(rows, sort_keys=True, allow_nan=False), pristine)
        self.assertEqual(actual[1]['error'], 'worker failed')
        with self.assertRaises(ValueError):
            sidecar.pack_rows([row(payload=literal)], self.folder)

    def test_shared_directory_isolated_manifests_and_current_file_reverification(self):
        first, m1 = sidecar.pack_rows([row(payload={'first': [1]})], self.folder)
        second, m2 = sidecar.pack_rows([row(payload={'second': [2]})], self.folder)
        self.assertFalse(set(m1['objects']) & set(m2['objects']))
        self.assertEqual(sidecar.unpack_rows(first, self.folder, m1), [row(payload={'first': [1]})])
        damaged = self.folder / (next(iter(m1['objects'])) + '.json')
        damaged.write_bytes(b'{}')
        self.assertEqual(sidecar.unpack_rows(second, self.folder, m2), [row(payload={'second': [2]})])
        with self.assertRaises((ValueError, OSError)):
            sidecar.unpack_rows(first, self.folder, m1)

    def test_repeated_references_do_not_alias_or_poison_future_calls(self):
        rows = [row('a'), row('b')]
        packed, manifest = sidecar.pack_rows(rows, self.folder)
        self.assertEqual(len(manifest['objects']), 1)
        actual = sidecar.unpack_rows(packed, self.folder, manifest)
        actual[0]['graph']['multiview_evidence']['selection']['audit'][0] = 999
        self.assertEqual(actual[1]['graph']['multiview_evidence']['selection']['audit'], [1, 2, 3])
        self.assertEqual(sidecar.unpack_rows(packed, self.folder, manifest), rows)

    def test_slot_metadata_and_reference_exchange_cannot_escape_manifest_binding(self):
        packed, manifest = sidecar.pack_rows([row('a', {'x': 1}), row('b', {'y': 2})], self.folder)
        changed = copy.deepcopy(packed)
        changed[0]['slot'] = 'forged'
        with self.assertRaises(ValueError):
            sidecar.unpack_rows(changed, self.folder, manifest)
        changed = copy.deepcopy(packed)
        fields = [r['graph']['multiview_evidence'] for r in changed]
        fields[0]['selection'], fields[1]['selection'] = fields[1]['selection'], fields[0]['selection']
        with self.assertRaises(ValueError):
            sidecar.unpack_rows(changed, self.folder, manifest)

    def test_missing_current_object_does_not_become_empty_or_failed_geometry(self):
        packed, manifest = sidecar.pack_rows([row()], self.folder)
        (self.folder / (next(iter(manifest['objects'])) + '.json')).unlink()
        with self.assertRaises((ValueError, OSError)):
            sidecar.unpack_rows(packed, self.folder, manifest)

    def test_manifest_scope_and_numeric_boolean_metadata_are_rejected(self):
        packed, manifest = sidecar.pack_rows([row()], self.folder)
        for mutation in (
            lambda value: value.update(row_count=True),
            lambda value: value['objects'].update({'0' * 64: {'bytes': 2, 'references': 1}}),
            lambda value: next(iter(value['objects'].values())).update(references=True),
        ):
            modified = copy.deepcopy(manifest)
            mutation(modified)
            with self.assertRaises((ValueError, OSError)):
                sidecar.unpack_rows(packed, self.folder, modified)

    def test_runner_retains_case_metadata_unknown_values_and_track_partition(self):
        previous_run = runner.RUN
        self.addCleanup(setattr, runner, 'RUN', previous_run)
        runner.RUN = self.folder.parent / 'runner'
        source = dict(rows=[row('strategy')], parent_rows=[row('parent')],
            execution_complete=False, error={'message': 'do not turn failure into success'},
            future_field={'nested': [None, False, -0.0]}, counts={'failed': 1})
        expected = json.dumps(source, sort_keys=True, allow_nan=False)
        compact = runner.encode_case(source)
        rebuilt = runner.decode_case(compact)
        self.assertEqual(json.dumps(rebuilt, sort_keys=True, allow_nan=False), expected)
        self.assertFalse(rebuilt['execution_complete'])
        self.assertEqual(rebuilt['rows'][0]['slot'], 'strategy')
        self.assertEqual(rebuilt['parent_rows'][0]['slot'], 'parent')
        self.assertEqual(json.dumps(source, sort_keys=True, allow_nan=False), expected)

    def test_runner_rejects_bool_partition_version_and_extra_wrapper_fields(self):
        previous_run = runner.RUN
        self.addCleanup(setattr, runner, 'RUN', previous_run)
        runner.RUN = self.folder.parent / 'runner'
        compact = runner.encode_case(dict(rows=[row()], parent_rows=[]))
        for changes in ({'row_count': True}, {'version': True}, {'unexpected': 'must not be silently lost'}):
            modified = dict(compact, **changes)
            with self.assertRaises((AssertionError, ValueError)):
                runner.decode_case(modified)


if __name__ == '__main__':
    unittest.main()
