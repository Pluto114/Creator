"""Run the fixed full development matrix for joint raw-band and actual-point axis fitting."""
import argparse
import copy
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_saved_evidence_inputs as saved
import numpy as np
import run_g2_balanced_seed_axis as previous
from creator_eval import joint_band_actual_axis as algorithm
from creator_eval.rod_fixture_finite import canonical_hash

ROOT = saved.ROOT
RUN_ID = 'g2-joint-band-actual-dev-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
BASE = ROOT / '.runtime/experiments/g2-multiview-continuous-dev-20261109-001'
PROTOCOL = ROOT / 'docs/experiments/2026-11-10-g2-joint-band-actual-protocol.md'
MAIN = ROOT / '.runtime/work-logs/20261110-g2-quantized-finite-main-001.json'
MAIN_SHA = '53eb91cd39f710fbbb05f5b07ded9288706a42e15d559973e615e6a76376f8af'
read, write, digest, require, relative = saved.read, saved.write, saved.digest, saved.require, saved.relative
FLAGS = previous.FLAGS
TRACKS = (('parent', 'parent_rows'), ('strategy', 'rows'))


class JointInputs(saved.SavedEvidenceCase):
    """Materialize only the already sealed actual support arrays needed to fit."""

    def restore(self, row):
        args = super().restore(row)
        args['actual_points'] = None
        evidence = copy.deepcopy(args['evidence_binding'])
        evidence['joint_actual'] = dict(applicable=False, actual_points_sha256=None)
        reference = row['seed_recovery']
        if reference is not None:
            cached = self.cache[reference['scope_sha256']]
            receipt = cached['receipt']
            artifact = receipt['artifacts']['actual-points']
            if 'joint_actual_points' not in cached:
                path = self.check(ROOT / artifact['path'])
                points = np.load(path, allow_pickle=False)
                require(points.dtype == np.dtype('float64')
                    and points.shape == (receipt['actual_point_count'], 3)
                    and np.isfinite(points).all()
                    and canonical_hash(points) == receipt['actual_points_sha256'],
                    'Exact actual support coordinates required for the new fit')
                points.setflags(write=False)
                cached['joint_actual_points'] = points
                self.counts['point_arrays_materialized'] += 1
                self.counts['coordinate_semantic_hash_recomputations'] += 1
            args['actual_points'] = cached['joint_actual_points']
            evidence['joint_actual'] = dict(applicable=True, actual_points_sha256=receipt['actual_points_sha256'],
                path=artifact['path'], file_sha256=artifact['file_sha256'], count=receipt['actual_point_count'],
                payload_materialized=True, coordinate_semantic_hash_recomputed=True,
                scope_sha256=reference['scope_sha256'], receipt_sha256=reference['receipt_sha256'])
        args['evidence_binding'] = evidence
        return args

    def verify_unchanged(self):
        super().verify_unchanged()
        for cached in self.cache.values():
            if 'joint_actual_points' in cached:
                require(canonical_hash(cached['joint_actual_points']) == cached['receipt']['actual_points_sha256'],
                    'Actual support array mutated during fitting')


def slot(row):
    return row['process_res'], row['case_id'], row['variant'], row['fraction']


def expected_slots():
    return {(res, case, arm, scale) for res in saved.SOURCE_RUNS for case in saved.CASES
            for arm in saved.ARMS for scale in saved.SCALES}


def prepare():
    require(not RUN.exists() and digest(MAIN) == MAIN_SHA, 'New run and unchanged previous seal required')
    require(digest(BASE/'plan.json') == '9457382d3315ee180893d3c70a2cf25e3091ca6867808b26d04e19d3ba761dc2',
            'Declared original metadata source changed')
    old = read(BASE/'plan.json')
    inventory = read(previous.INVENTORY)
    direct = {name: sha for case in inventory['cases'] for name, sha in case['direct_hashes'].items()}
    sources = old['config']['source_runs']
    for declaration in sources:
        folder = ROOT/'.runtime/experiments'/declaration['run_id']
        for filename in ('plan.json', 'normal.json', 'manifest.json'):
            p = folder/filename
            expected = declaration.get(filename.removesuffix('.json')+'_sha256', digest(p))
            require(digest(p) == expected, 'Original source changed')
            direct[relative(p)] = expected
    direct[relative(MAIN)] = MAIN_SHA
    direct[relative(BASE/'plan.json')] = digest(BASE/'plan.json')
    previous.verify(direct)
    paths = {Path(__file__).resolve(), PROTOCOL,
        ROOT/'scripts/evaluate_g2_joint_band_actual.py', ROOT/'tests/test_g2_joint_band_actual_axis.py'}
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            p = Path(filename).resolve()
            if p.suffix == '.py' and p.is_relative_to(ROOT) and not any(
                    part.startswith('.venv') or part == '.local' for part in p.parts):
                paths.add(p)
    # Reuse the prior transitive dependency inventory without executing evaluation IO.
    # This snapshots code only; it does not rerun any historical tests.
    paths.update(ROOT/name for name in old['source_hashes'])
    hashes = {relative(p): digest(p) for p in sorted(paths)}
    require(all(name not in old['source_hashes'] or sha == old['source_hashes'][name]
        for name, sha in hashes.items()), 'Previously frozen reused source changed')
    env = previous.environment()
    require(env['environment']['PYTHONHASHSEED'] == '0', 'Fixed hash seed required')
    RUN.mkdir(parents=True)
    for p in paths:
        target = RUN/'source_snapshot'/relative(p)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    write(RUN/'plan.json', dict(run_id=RUN_ID, source_hashes=hashes, direct_hashes=direct,
        config=dict(source_runs=sources, quality_delta_epsilon=1e-12,
            historical_factorial_source=old['config']['historical_factorial_source'],
            historical_continuous_source=dict(run_id=BASE.name,
                plan_sha256='9457382d3315ee180893d3c70a2cf25e3091ca6867808b26d04e19d3ba761dc2',
                normal_sha256='5c32773434e372d39d149bf8b4b738e11bf75b29849679937b709a98a7bab464',
                evaluation_sha256='bbae047c00825466fe3424ba2fcaad9f92efa2ba71998be9f403bd7ac77251d4',
                metric_inputs_sha256='ca569528c7b8983e7eda4dd2cdd0047f5a580de903a4736571b1c18b065f78f9')),
        truths=old['truths'], physical_policy=previous.PHYSICAL_POLICY,
        algorithm_policy=algorithm.POLICY, environment=env,
        historical_continuous=dict(path=relative(BASE/'evaluation.json'),
            sha256='bbae047c00825466fe3424ba2fcaad9f92efa2ba71998be9f403bd7ac77251d4'),
        expected_total_rows=240, **FLAGS))
    write(RUN/'frozen.json', dict(plan_sha256=digest(RUN/'plan.json'), source_count=len(hashes), input_count=len(direct)))
    print('PREPARED', len(hashes), len(direct), flush=True)


def frozen_plan():
    plan, frozen = read(RUN/'plan.json'), read(RUN/'frozen.json')
    require(digest(RUN/'plan.json') == frozen['plan_sha256'] and plan['algorithm_policy'] == algorithm.POLICY,
            'Frozen plan/policy changed')
    previous.verify(plan['source_hashes'])
    previous.verify(plan['direct_hashes'])
    for name, sha in plan['source_hashes'].items():
        require(digest(RUN/'source_snapshot'/name) == sha, 'Source snapshot changed')
    return plan, frozen


def transform(row, restored, cache, counts):
    args = restored.restore(row)
    context = args['local_context'] if args['local_context'] is not None else restored.context
    evidence = args['evidence_binding']
    key = canonical_hash(dict(graph=row['graph'], context=evidence['context_content_fingerprint'],
        actual=evidence['joint_actual']['actual_points_sha256'], native=row['native_segments'], policy=algorithm.POLICY))
    if key not in cache:
        counts['fresh_transform_calls'] += 1
        try:
            binding = algorithm.input_binding(row['graph'], context, args['actual_points'], row['native_segments'])
            result = algorithm.refine_graph(row['graph'], binding=binding, context=context,
                actual_points=args['actual_points'], native_segments=row['native_segments'])
            counts['fresh_fit_calls'] += result['joint_band_actual_axis']['fresh_fit_calls']
            cache[key] = dict(graph=result, input_binding=binding, error=None)
        except Exception as error:
            cache[key] = dict(graph=None, input_binding=None, error=repr(error))
    else:
        counts['exact_input_reuses'] += 1
    return cache[key], evidence


def normal():
    plan, frozen = frozen_plan()
    require(not (RUN/'started.json').exists(), 'No retry or overwrite')
    require(previous.environment() == plan['environment'], 'Environment changed')
    random.seed(0)
    np.random.seed(0)
    write(RUN/'started.json', dict(plan_sha256=frozen['plan_sha256'], **FLAGS))
    tick = time.perf_counter()
    output = dict(rows=[], parent_rows=[])
    cases, totals = [], Counter()
    for res in saved.SOURCE_RUNS:
        for case in saved.CASES:
            start = time.perf_counter()
            folder = RUN/'cases'/str(res)/case
            source = read(saved.source_folder(res, case)/'normal.json')
            source_sha = digest(saved.source_folder(res, case)/'normal.json')
            result, counts, cache, restored = dict(rows=[], parent_rows=[]), Counter(), {}, None
            case_error = None
            try:
                restored = JointInputs(res, case)
                for track, field in TRACKS:
                    for original in source[field]:
                        row = copy.deepcopy(original)
                        metadata = dict(source_row_sha256=canonical_hash(original), source_normal_sha256=source_sha,
                            track=track, input_binding=None, source_segments_sha256=canonical_hash(original['graph']['segments']))
                        try:
                            transformed, evidence = transform(original, restored, cache, counts)
                            row.update(graph=copy.deepcopy(transformed['graph']), error=transformed['error'])
                            metadata.update(input_binding=transformed['input_binding'], evidence_binding=evidence)
                        except Exception as error:
                            row.update(graph=None, error=repr(error))
                        row['joint_band_actual_replay'] = metadata
                        result[field].append(row)
                restored.verify_unchanged()
                require(all(plan['direct_hashes'].get(n) == v for n, v in restored.hashes.items()),
                        'Restored file absent from frozen input inventory')
            except Exception as error:
                case_error = repr(error)
                # Retain all intended slots even when source restoration or post-check fails.
                for track, field in TRACKS:
                    result[field] = [dict(copy.deepcopy(row), graph=None, error=case_error,
                        joint_band_actual_replay=dict(track=track, source_row_sha256=canonical_hash(row),
                            source_normal_sha256=source_sha, input_binding=None)) for row in source[field]]
            failures = sum(row.get('error') is not None for field in output for row in result[field])
            folder.mkdir(parents=True)
            write(folder/'normal.json', dict(result, plan_sha256=frozen['plan_sha256'], **FLAGS))
            evidence = dict(process_res=res, case_id=case, source_normal_sha256=source_sha,
                source_folder=relative(saved.source_folder(res, case)), failed_rows=failures, error=case_error,
                direct_hashes={} if restored is None else restored.hashes, counts=dict(counts),
                input_counts={} if restored is None else dict(restored.counts),
                elapsed_seconds=time.perf_counter()-start, **FLAGS)
            write(folder/'case-evidence.json', evidence)
            cases.append(dict(evidence, normal_sha256=digest(folder/'normal.json'),
                evidence_sha256=digest(folder/'case-evidence.json')))
            for field in output:
                output[field].extend(result[field])
            totals.update(counts)
            print('JOINT_CASE', res, case, failures, round(evidence['elapsed_seconds'], 3), flush=True)
    complete = all(len(output[field]) == 120 and {slot(r) for r in output[field]} == expected_slots()
        and all(r.get('error') is None for r in output[field]) for field in output)
    totals.update(failed_rows=sum(c['failed_rows'] for c in cases), fresh_model_calls=0)
    write(RUN/'normal.json', dict(output, case_evidence=cases, counts=dict(totals), plan_sha256=frozen['plan_sha256'],
        execution_complete=complete, all_workers_complete=complete, evaluation_allowed=complete,
        elapsed_seconds=time.perf_counter()-tick, **FLAGS))
    write(RUN/'manifest.json', dict(state='normal_complete' if complete else 'normal_failed',
        plan_sha256=frozen['plan_sha256'], normal_sha256=digest(RUN/'normal.json'),
        execution_complete=complete, evaluation_allowed=complete, **FLAGS))
    print('JOINT_NORMAL', complete, flush=True)
    return 0 if complete else 1


def verify_complete():
    """Full output/source binding check before any scoring or truth read."""
    plan, frozen = frozen_plan()
    value, manifest = read(RUN/'normal.json'), read(RUN/'manifest.json')
    require(manifest['state'] == 'normal_complete' and value['execution_complete'] and value['evaluation_allowed']
        and digest(RUN/'normal.json') == manifest['normal_sha256']
        and manifest['plan_sha256'] == value['plan_sha256'] == frozen['plan_sha256'], 'Incomplete normal blocks evaluation')
    require(len(value['case_evidence']) == 10 and {(r['process_res'], r['case_id']) for r in value['case_evidence']}
        == {(res, case) for res in saved.SOURCE_RUNS for case in saved.CASES}, 'Complete case inventory required')
    for field in ('rows', 'parent_rows'):
        require(len(value[field]) == 120 and {slot(r) for r in value[field]} == expected_slots(), 'Full unique rows required')
    for item in value['case_evidence']:
        res, case = item['process_res'], item['case_id']
        folder = RUN/'cases'/str(res)/case
        require(item['failed_rows'] == 0 and item['error'] is None and item['gt_read'] is False
            and digest(folder/'normal.json') == item['normal_sha256']
            and digest(folder/'case-evidence.json') == item['evidence_sha256'], 'Case completion binding failed')
        source_path = saved.source_folder(res, case)/'normal.json'
        require(digest(source_path) == item['source_normal_sha256'], 'Source normal changed')
        source, case_normal = read(source_path), read(folder/'normal.json')
        for field in ('rows', 'parent_rows'):
            rows = [r for r in value[field] if r['process_res'] == res and r['case_id'] == case]
            require(canonical_hash(rows) == canonical_hash(case_normal[field]) and len(rows) == 12, 'Case/aggregate mismatch')
            old = {slot(r): r for r in source[field]}
            for row in rows:
                original, metadata = old[slot(row)], row['joint_band_actual_replay']
                require(row['error'] is None and row['graph']['state'] == 'complete'
                    and row['native_state'] == 'complete' and row['gt_read'] is False
                    and metadata['source_row_sha256'] == canonical_hash(original), 'Unbound output or failed row')
                receipt = row['graph']['joint_band_actual_axis']
                binding = metadata['input_binding']
                require(canonical_hash(receipt['input_binding']) == canonical_hash(binding)
                    and binding['parent_graph_sha256'] == canonical_hash(original['graph'])
                    and binding['native_segments_sha256'] == canonical_hash(original['native_segments'])
                    and binding['context_content_fingerprint'] == metadata['evidence_binding']['context_content_fingerprint']
                    and binding['actual_points_sha256'] == metadata['evidence_binding']['joint_actual']['actual_points_sha256']
                    and receipt['output_segments_sha256'] == canonical_hash(row['graph']['segments'])
                    and receipt['policy'] == algorithm.POLICY, 'Algorithm output detached from input/geometry')
                actual_evidence = metadata['evidence_binding']['joint_actual']
                reference = original['seed_recovery']
                require(actual_evidence['applicable'] == (reference is not None), 'Actual support applicability changed')
                if reference is not None:
                    source_receipt = read(ROOT / reference['receipt_path'])
                    artifact = source_receipt['artifacts']['actual-points']
                    require(actual_evidence['actual_points_sha256'] == reference['actual_points_sha256']
                        and actual_evidence['scope_sha256'] == reference['scope_sha256']
                        and actual_evidence['receipt_sha256'] == digest(ROOT / reference['receipt_path'])
                        and actual_evidence['path'] == artifact['path']
                        and actual_evidence['file_sha256'] == plan['direct_hashes'][artifact['path']]
                        and actual_evidence['count'] == source_receipt['actual_point_count'],
                        'New fit detached from the original actual support receipt')
                require(canonical_hash({k: v for k, v in row.items() if k not in ('graph', 'joint_band_actual_replay')})
                    == canonical_hash({k: v for k, v in original.items() if k != 'graph'}), 'Non-graph source data changed')
    return plan, value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'normal'))
    args = parser.parse_args()
    sys.addaudithook(previous.normal_guard)
    if args.stage == 'prepare':
        prepare()
    else:
        raise SystemExit(normal())
