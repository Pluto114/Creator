"""Frozen, lossless representation replay and paired storage benchmark; no inference."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/src'))
from creator_eval import evidence_sidecar_store as store  # noqa: E402

RUN = ROOT / '.runtime/experiments/g2-evidence-sidecar-dev-20261110-001'
SOURCE = ROOT / '.runtime/experiments/g2-multiview-continuous-dev-20261109-001'
MAIN = ROOT / '.runtime/work-logs/20261109-g2-multiview-continuous-main-001.json'
MAIN_SHA = 'a2929bd7faa4b925cba01b0e3176d89403d0a6599e1110fb3308a888f02594df'
SOURCES = ['scripts/run_g2_evidence_sidecar.py', 'experiments/src/creator_eval/evidence_sidecar_store.py',
           'tests/test_g2_evidence_sidecar_store.py', 'tests/test_g2_evidence_sidecar_review.py',
           'docs/experiments/2026-11-10-g2-evidence-sidecar-protocol.md']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def timed(function):
    tick = time.perf_counter()
    value = function()
    return value, time.perf_counter()-tick


def prepare():
    assert not RUN.exists() and sha(MAIN) == MAIN_SHA
    sealed_bindings = read(MAIN)['source']['file_bindings']
    paths = sorted((SOURCE / 'cases').glob('*/*/normal.json'))
    assert len(paths) == 10
    inputs = {}
    for path in paths:
        completion = read(path.with_name('completed.json'))
        assert completion['complete_execution'] and completion['failed_rows'] == 0
        assert sha(path) == completion['normal_sha256']
        for item in (path, path.with_name('completed.json')):
            assert sha(item) == sealed_bindings[item.relative_to(ROOT).as_posix()]['sha256']
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    sources = {p: sha(ROOT / p) for p in SOURCES}
    for name in SOURCES:
        target = RUN / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write((ROOT / name).read_bytes())
    write(RUN / 'plan.json', dict(version=1, source_hashes=sources, input_hashes=inputs,
        previous_main_sha256=MAIN_SHA, expected_rows=480, expected_cases=10,
        scope='Existing complete normal representation only, no algorithm/score/GT/model execution',
        benchmark='One paired expanded JSON versus content-addressed representation per case; alternating write order, reads always expanded then compact; all new files flushed and fsynced, no directory fsync or cold-cache control'))
    print('PREPARED', len(sources), len(inputs), flush=True)


def frozen():
    plan = read(RUN / 'plan.json')
    assert sha(MAIN) == plan['previous_main_sha256']
    for name, expected in plan['source_hashes'].items():
        assert sha(ROOT / name) == sha(RUN / 'source_snapshot' / name) == expected, name
    for name, expected in plan['input_hashes'].items():
        assert sha(ROOT / name) == expected, name
    return plan


def encode_case(case):
    rows = case['rows'] + case['parent_rows']
    packed, manifest = store.pack_rows(rows, RUN / 'objects')
    return dict(version=1, row_count=len(case['rows']),
        metadata={k: v for k, v in case.items() if k not in ('rows', 'parent_rows')},
        packed_rows=packed, sidecar_manifest=manifest)


def decode_case(document):
    assert isinstance(document, dict) and set(document) == {'version', 'row_count', 'metadata', 'packed_rows', 'sidecar_manifest'}
    assert type(document['version']) is int and document['version'] == 1
    assert isinstance(document['metadata'], dict) and not {'rows', 'parent_rows'} & set(document['metadata'])
    rows = store.unpack_rows(document['packed_rows'], RUN / 'objects', document['sidecar_manifest'])
    count = document['row_count']
    assert type(count) is int and 0 <= count <= len(rows)
    return dict(document['metadata'], rows=rows[:count], parent_rows=rows[count:])


def replay():
    plan = frozen()
    assert not (RUN / 'started.json').exists()
    write(RUN / 'started.json', dict(plan_sha256=sha(RUN / 'plan.json')))
    results, row_bindings = [], []
    total_clock = time.perf_counter()
    for index, (name, expected) in enumerate(plan['input_hashes'].items()):
        path = ROOT / name
        assert sha(path) == expected
        case, source_read_seconds = timed(lambda: read(path))
        assert len(case['rows']) == len(case['parent_rows']) == 24
        before = canonical(case)
        identity = '-'.join(path.parts[-3:-1])
        inline_path = RUN / 'expanded-control' / (identity + '.json')
        packed_path = RUN / 'compact' / (identity + '.json')

        def expanded_write(value=case):
            write(inline_path, value)

        def compact_write(value=case):
            write(packed_path, encode_case(value))

        if index % 2 == 0:
            _, inline_write = timed(expanded_write)
            _, compact_write_seconds = timed(compact_write)
        else:
            _, compact_write_seconds = timed(compact_write)
            _, inline_write = timed(expanded_write)
        expanded, inline_read = timed(lambda: read(inline_path))
        expanded_equal = canonical(expanded) == before
        del expanded
        restored, compact_read = timed(lambda: decode_case(read(packed_path)))
        restored_equal = canonical(restored) == before == canonical(case)
        assert restored_equal and expanded_equal
        for track, field in (('strategy', 'rows'), ('parent', 'parent_rows')):
            for row, rebuilt in zip(case[field], restored[field]):
                equal = canonical(row) == canonical(rebuilt)
                assert equal
                row_bindings.append(dict(key=[row['factorial_variant'], track, row['process_res'],
                    row['case_id'], row['variant'], row['fraction']], source_row_sha256=canonical(row),
                    full_json_semantic_exact=equal, error_exact=row.get('error') == rebuilt.get('error')))
        assert sha(path) == expected
        results.append(dict(case=identity, rows=48, input_sha256=expected, semantic_sha256=before,
            inline_file_sha256=sha(inline_path), compact_file_sha256=sha(packed_path),
            source_bytes=path.stat().st_size, inline_bytes=inline_path.stat().st_size,
            compact_document_bytes=packed_path.stat().st_size, source_read_seconds=source_read_seconds,
            inline_write_seconds=inline_write, compact_write_seconds=compact_write_seconds,
            inline_read_seconds=inline_read, compact_read_and_resolve_seconds=compact_read,
            exact=restored_equal, write_order='inline_first' if index % 2 == 0 else 'compact_first'))
        print('SIDECAR_CASE', identity, restored_equal, flush=True)
        del restored, case
    assert len(row_bindings) == len({tuple(row['key']) for row in row_bindings}) == 480
    expected_keys = {(family, track, resolution, case, arm, scale)
        for family in ('multiview_selection', 'multiview_combined') for track in ('strategy', 'parent')
        for resolution in (504, 756) for case in ('r01', 'r02', 'r03', 'chair01', 'aframe01')
        for arm in ('base', 'baseline', 'cylinder_support', 'depth_tls_single_span', 'depth_ransac_single_span', 'baseline_boundary')
        for scale in (.0025, .005)}
    assert {tuple(row['key']) for row in row_bindings} == expected_keys
    object_files = [p for p in (RUN / 'objects').rglob('*') if p.is_file()]
    object_bytes = sum(p.stat().st_size for p in object_files)
    compact_bytes = object_bytes + sum(r['compact_document_bytes'] for r in results)
    inline_bytes = sum(r['inline_bytes'] for r in results)
    report = dict(state='complete', full_json_semantic_exact=True, rows=480, cases=results,
        row_bindings=row_bindings, unique_object_files=len(object_files), object_bytes=object_bytes,
        compact_total_bytes=compact_bytes, expanded_total_bytes=inline_bytes,
        storage_reduction_fraction=1-compact_bytes/inline_bytes,
        timings={field: sum(r[field] for r in results) for field in
            ('source_read_seconds', 'inline_write_seconds', 'compact_write_seconds',
             'inline_read_seconds', 'compact_read_and_resolve_seconds')},
        object_hashes={p.relative_to(RUN).as_posix(): sha(p) for p in object_files},
        plan_sha256=sha(RUN / 'plan.json'), elapsed_seconds=time.perf_counter()-total_clock,
        gt_read=False, evaluation_read=False, new_normal_inference_rows=0, representation_replay_rows=480,
        new_fit_calls=0, new_model_calls=0, new_score_calls=0, stable_promotion_allowed=False,
        benchmark_scope=plan['benchmark'])
    frozen()
    write(RUN / 'representation-review.json', report)
    print(json.dumps({k: report[k] for k in ('state', 'rows', 'unique_object_files', 'compact_total_bytes',
        'expanded_total_bytes', 'storage_reduction_fraction', 'timings', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'replay'))
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else replay()
