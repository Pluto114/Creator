"""Run the fixed full development matrix for shared seed-band fitting with two fixed endpoint mappings."""
import argparse
import copy
import hashlib
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_saved_evidence_inputs as saved
import numpy as np
import run_g2_balanced_seed_axis as previous
import run_g2_joint_band_actual as prior
from creator_eval import joint_band_seed_axis as algorithm
from creator_eval.rod_fixture_finite import canonical_hash

ROOT = saved.ROOT
RUN_ID = 'g2-joint-band-seed-dev-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
BASE = ROOT / '.runtime/experiments/g2-multiview-continuous-dev-20261109-001'
PROTOCOL = ROOT / 'docs/experiments/2026-11-10-g2-joint-band-seed-protocol.md'
MAIN = ROOT / '.runtime/work-logs/20261110-g2-joint-band-actual-main-001.json'
MAIN_SHA = 'e6f8b40918ded2c0bd1fc8d601b7db657fa2ed768a3169824b77ebd5f1cc2316'
read, write, digest, require, relative = saved.read, saved.write, saved.digest, saved.require, saved.relative
FLAGS = previous.FLAGS
TRACKS = (('parent', 'parent_rows'), ('strategy', 'rows'))


VARIANTS = ('seed_projected', 'seed_rigid')
PRIMARY = 'seed_rigid'
JOINT_SOURCE = dict(run_id='g2-joint-band-actual-dev-20261110-001',
    plan_sha256='882392462f679d2cc8e4a0067e5a6ae3eaf7899790d08cbae43cc8a7d535063d',
    normal_sha256='3aaeef6c752078afdd14836ee4434430f226b5be4623a43d927544626b6ed064',
    evaluation_sha256='499cb8fb7205f74d026d7f9ed965e2d8299b6767b05fabfd77aa4ffac307285d')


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
    joint_plan_path = ROOT/'.runtime/experiments'/JOINT_SOURCE['run_id']/'plan.json'
    require(digest(joint_plan_path) == JOINT_SOURCE['plan_sha256'], 'Frozen actual-fit plan changed')
    joint_plan = read(joint_plan_path)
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
    direct[relative(joint_plan_path)] = JOINT_SOURCE['plan_sha256']
    direct[relative(MAIN)] = MAIN_SHA
    direct[relative(BASE/'plan.json')] = digest(BASE/'plan.json')
    previous.verify(direct)
    paths = {Path(__file__).resolve(), PROTOCOL,
        ROOT/'scripts/evaluate_g2_joint_band_seed.py', ROOT/'tests/test_g2_joint_band_seed_axis.py'}
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            p = Path(filename).resolve()
            if p.suffix == '.py' and p.is_relative_to(ROOT) and not any(
                    part.startswith('.venv') or part == '.local' for part in p.parts):
                paths.add(p)
    # Reuse the prior transitive dependency inventory without executing evaluation IO.
    # This snapshots code only; it does not rerun any historical tests.
    paths.update(ROOT/name for name in joint_plan['source_hashes'])
    hashes = {relative(p): digest(p) for p in sorted(paths)}
    require(all(name not in joint_plan['source_hashes'] or sha == joint_plan['source_hashes'][name]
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
            variants=list(VARIANTS), primary_variant=PRIMARY, historical_joint_actual_source=JOINT_SOURCE,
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
        expected_total_rows=480, expected_source_rows=240, **FLAGS))
    write(RUN/'frozen.json', dict(plan_sha256=digest(RUN/'plan.json'), source_count=len(hashes), input_count=len(direct)))
    print('PREPARED', len(hashes), len(direct), flush=True)


def frozen_plan():
    plan, frozen = read(RUN/'plan.json'), read(RUN/'frozen.json')
    require(digest(RUN/'plan.json') == frozen['plan_sha256'] and plan['algorithm_policy'] == algorithm.POLICY,
            'Frozen plan/policy changed')
    require(plan['config']['variants'] == list(VARIANTS) and plan['config']['primary_variant'] == PRIMARY,
        'Predeclared variants and primary method changed')
    previous.verify(plan['source_hashes'])
    previous.verify(plan['direct_hashes'])
    for name, sha in plan['source_hashes'].items():
        require(digest(RUN/'source_snapshot'/name) == sha, 'Source snapshot changed')
    return plan, frozen


class SeedInputs(prior.JointInputs):
    """Restore original seeds and their packed support identity beside actuals."""

    def restore(self, row):
        args = super().restore(row)
        args['seed_points'] = None
        evidence = args['evidence_binding']
        evidence['joint_seed'] = dict(applicable=False, seed_points_sha256=None)
        evidence['array_headers'] = evidence.pop('unused_array_headers')
        reference = row['seed_recovery']
        available = reference is not None
        evidence.update(version='joint-seed-input-restore-1', point_arrays_materialized=available,
            coordinate_semantic_hashes_recomputed=available, packed_mask_payload_hash_recomputed=available)
        if available:
            cached = self.cache[reference['scope_sha256']]
            receipt = cached['receipt']
            seed_artifact, mask_artifact = (receipt['artifacts'][name] for name in ('seed-points', 'packed-seed-mask'))
            if 'joint_seed_points' not in cached:
                seeds = np.load(self.check(ROOT/seed_artifact['path']), allow_pickle=False)
                mask = np.load(self.check(ROOT/mask_artifact['path']), allow_pickle=False)
                require(seeds.dtype == np.dtype('float64') and seeds.shape == (receipt['seed_count'], 3)
                    and np.isfinite(seeds).all() and canonical_hash(seeds) == receipt['seed_points_sha256'],
                    'Exact original seed coordinates required')
                require(mask.dtype == np.dtype('uint8')
                    and mask.shape == ((receipt['scope']['unique_input_count']+7)//8,)
                    and hashlib.sha256(mask.tobytes()).hexdigest() == receipt['support_set_sha256'],
                    'Original packed seed support identity changed')
                seeds.setflags(write=False)
                mask.setflags(write=False)
                cached.update(joint_seed_points=seeds, joint_seed_mask=mask)
                self.counts['point_arrays_materialized'] += 1
                self.counts['coordinate_semantic_hash_recomputations'] += 1
                self.counts['packed_mask_payloads_materialized'] = self.counts.get('packed_mask_payloads_materialized', 0)+1
            args['seed_points'] = cached['joint_seed_points']
            evidence['joint_seed'] = dict(applicable=True, seed_points_sha256=receipt['seed_points_sha256'],
                path=seed_artifact['path'], file_sha256=seed_artifact['file_sha256'], count=receipt['seed_count'],
                mask_path=mask_artifact['path'], mask_file_sha256=mask_artifact['file_sha256'],
                support_set_sha256=receipt['support_set_sha256'], scope_sha256=reference['scope_sha256'],
                receipt_sha256=reference['receipt_sha256'])
        return args

    def verify_unchanged(self):
        super().verify_unchanged()
        for cached in self.cache.values():
            if 'joint_seed_points' in cached:
                require(canonical_hash(cached['joint_seed_points']) == cached['receipt']['seed_points_sha256']
                    and hashlib.sha256(cached['joint_seed_mask'].tobytes()).hexdigest()
                        == cached['receipt']['support_set_sha256'], 'Seed coordinates or mask mutated')


def transform(row, restored, cache, counts):
    args = restored.restore(row)
    context = args['local_context'] if args['local_context'] is not None else restored.context
    evidence = args['evidence_binding']
    key = canonical_hash(dict(graph=row['graph'], context=evidence['context_content_fingerprint'],
        actual=evidence['joint_actual']['actual_points_sha256'], seed=evidence['joint_seed']['seed_points_sha256'],
        native=row['native_segments'], policy=algorithm.POLICY))
    if key not in cache:
        counts['fresh_transform_calls'] += 1
        try:
            binding = algorithm.input_binding(row['graph'], context, args['seed_points'],
                args['actual_points'], row['native_segments'])
            result = algorithm.refine_graph(row['graph'], binding=binding, context=context,
                seed_points=args['seed_points'], actual_points=args['actual_points'], native_segments=row['native_segments'])
            require(set(result['variants']) == set(VARIANTS), 'Both predeclared mappings required')
            counts['fresh_fit_calls'] += result['joint_band_seed_axis']['fresh_fit_calls']
            cache[key] = dict(result=result, input_binding=binding, error=None)
        except Exception as error:
            cache[key] = dict(result=None, input_binding=None, error=repr(error))
    else:
        counts['exact_input_reuses'] += 1
    return cache[key], evidence


def empty_variants():
    return {name: dict(rows=[], parent_rows=[]) for name in VARIANTS}


def normal():
    plan, frozen = frozen_plan()
    require(not (RUN/'started.json').exists(), 'No retry or overwrite')
    require(previous.environment() == plan['environment'], 'Environment changed')
    random.seed(0)
    np.random.seed(0)
    write(RUN/'started.json', dict(plan_sha256=frozen['plan_sha256'], **FLAGS))
    tick = time.perf_counter()
    output, cases, totals = empty_variants(), [], Counter()
    for res in saved.SOURCE_RUNS:
        for case in saved.CASES:
            start = time.perf_counter()
            folder = RUN/'cases'/str(res)/case
            source_path = saved.source_folder(res, case)/'normal.json'
            source_sha = digest(source_path)
            result, counts, cache = empty_variants(), Counter(), {}
            restored = source = case_error = None
            try:
                restored = SeedInputs(res, case)
                source = restored.normal
                for track, field in TRACKS:
                    for original in source[field]:
                        metadata = dict(source_row_sha256=canonical_hash(original), source_normal_sha256=source_sha,
                            track=track, input_binding=None, source_segments_sha256=canonical_hash(original['graph']['segments']))
                        transformed = None
                        error = None
                        try:
                            transformed, evidence = transform(original, restored, cache, counts)
                            error = transformed['error']
                            metadata.update(input_binding=transformed['input_binding'], evidence_binding=evidence)
                            if error is None:
                                shared = transformed['result']['joint_band_seed_axis']
                                metadata.update(shared_fit_receipt=shared, shared_fit_receipt_sha256=canonical_hash(shared))
                        except Exception as exc:
                            error = repr(exc)
                        for variant in VARIANTS:
                            row = copy.deepcopy(original)
                            graph = None if error is not None else transformed['result']['variants'][variant]
                            row.update(graph=copy.deepcopy(graph), error=error,
                                joint_band_seed_replay=dict(copy.deepcopy(metadata), variant=variant))
                            result[variant][field].append(row)
                restored.verify_unchanged()
                require(all(plan['direct_hashes'].get(n) == v for n, v in restored.hashes.items()),
                    'Restored file absent from frozen input inventory')
            except Exception as exc:
                case_error = repr(exc)
                if source is None:
                    source = read(source_path)
                for variant in VARIANTS:
                    for track, field in TRACKS:
                        result[variant][field] = [dict(copy.deepcopy(row), graph=None, error=case_error,
                            joint_band_seed_replay=dict(track=track, variant=variant,
                                source_row_sha256=canonical_hash(row), source_normal_sha256=source_sha,
                                input_binding=None)) for row in source[field]]
            failures = sum(row.get('error') is not None for variant in VARIANTS
                for _, field in TRACKS for row in result[variant][field])
            folder.mkdir(parents=True)
            write(folder/'normal.json', dict(variants=result, plan_sha256=frozen['plan_sha256'], **FLAGS))
            evidence = dict(process_res=res, case_id=case, source_normal_sha256=source_sha,
                source_folder=relative(saved.source_folder(res, case)), failed_rows=failures, error=case_error,
                direct_hashes={} if restored is None else restored.hashes, counts=dict(counts),
                input_counts={} if restored is None else dict(restored.counts),
                elapsed_seconds=time.perf_counter()-start, **FLAGS)
            write(folder/'case-evidence.json', evidence)
            cases.append(dict(evidence, normal_sha256=digest(folder/'normal.json'),
                evidence_sha256=digest(folder/'case-evidence.json')))
            for variant in VARIANTS:
                for _, field in TRACKS:
                    output[variant][field].extend(result[variant][field])
            totals.update(counts)
            print('SEED_CASE', res, case, failures, round(evidence['elapsed_seconds'], 3), flush=True)
    complete = all(len(output[v][f]) == 120 and {slot(r) for r in output[v][f]} == expected_slots()
        and all(r.get('error') is None for r in output[v][f]) for v in VARIANTS for _, f in TRACKS)
    totals.update(failed_rows=sum(c['failed_rows'] for c in cases), fresh_model_calls=0, source_input_rows=240, output_rows=480)
    write(RUN/'normal.json', dict(run_id=RUN_ID, variants=output, case_evidence=cases, counts=dict(totals),
        plan_sha256=frozen['plan_sha256'], execution_complete=complete, all_workers_complete=complete,
        evaluation_allowed=complete, elapsed_seconds=time.perf_counter()-tick, **FLAGS))
    write(RUN/'manifest.json', dict(run_id=RUN_ID, state='normal_complete' if complete else 'normal_failed',
        plan_sha256=frozen['plan_sha256'], normal_sha256=digest(RUN/'normal.json'),
        execution_complete=complete, evaluation_allowed=complete, **FLAGS))
    print('SEED_NORMAL', complete, flush=True)
    return 0 if complete else 1


def verify_support(original, metadata, plan):
    evidence, binding = metadata['evidence_binding'], metadata['input_binding']
    reference = original['seed_recovery']
    for field in ('joint_actual', 'joint_seed'):
        require(evidence[field]['applicable'] == (reference is not None), 'Support applicability changed')
    require(binding['actual_points_sha256'] == evidence['joint_actual']['actual_points_sha256']
        and binding['seed_points_sha256'] == evidence['joint_seed']['seed_points_sha256'], 'Support binding differs')
    if reference is None:
        return
    receipt = read(ROOT/reference['receipt_path'])
    require(digest(ROOT/reference['receipt_path']) == reference['receipt_sha256'], 'Support receipt changed')
    for field, name, hash_key, count_key in (
            ('joint_actual', 'actual-points', 'actual_points_sha256', 'actual_point_count'),
            ('joint_seed', 'seed-points', 'seed_points_sha256', 'seed_count')):
        item, artifact = evidence[field], receipt['artifacts'][name]
        require(item[hash_key] == reference[hash_key] == receipt[hash_key]
            and item['scope_sha256'] == reference['scope_sha256']
            and item['receipt_sha256'] == reference['receipt_sha256']
            and item['path'] == artifact['path'] and item['file_sha256'] == plan['direct_hashes'][artifact['path']]
            and item['count'] == receipt[count_key], 'Fit detached from original support')
    seed, mask = evidence['joint_seed'], receipt['artifacts']['packed-seed-mask']
    require(seed['mask_path'] == mask['path'] and seed['mask_file_sha256'] == plan['direct_hashes'][mask['path']]
        and seed['support_set_sha256'] == receipt['support_set_sha256'] == reference['support_set_sha256'],
        'Seed support mask detached')


def verify_complete():
    """Verify all 480 rows and shared-fit identities before historical score/GT IO."""
    plan, frozen = frozen_plan()
    value, manifest = read(RUN/'normal.json'), read(RUN/'manifest.json')
    require(value['run_id'] == manifest['run_id'] == RUN_ID
        and manifest['state'] == 'normal_complete' and value['execution_complete'] and value['evaluation_allowed']
        and digest(RUN/'normal.json') == manifest['normal_sha256']
        and manifest['plan_sha256'] == value['plan_sha256'] == frozen['plan_sha256'], 'Incomplete normal blocks evaluation')
    require(set(value['variants']) == set(VARIANTS), 'Exact two variants required')
    require(len(value['case_evidence']) == 10 and {(r['process_res'], r['case_id']) for r in value['case_evidence']}
        == {(res, case) for res in saved.SOURCE_RUNS for case in saved.CASES}, 'Complete case inventory required')
    for variant in VARIANTS:
        for _, field in TRACKS:
            rows = value['variants'][variant][field]
            require(len(rows) == 120 and {slot(r) for r in rows} == expected_slots(), 'Full unique row inventory required')
    shared_fits, paired = {}, {}
    for item in value['case_evidence']:
        res, case = item['process_res'], item['case_id']
        folder = RUN/'cases'/str(res)/case
        require(item['failed_rows'] == 0 and item['error'] is None and item['gt_read'] is False
            and digest(folder/'normal.json') == item['normal_sha256']
            and digest(folder/'case-evidence.json') == item['evidence_sha256'], 'Case completion binding failed')
        source_path = saved.source_folder(res, case)/'normal.json'
        require(digest(source_path) == item['source_normal_sha256'], 'Source normal changed')
        source, case_normal = read(source_path), read(folder/'normal.json')
        for track, field in TRACKS:
            old = {slot(r): r for r in source[field]}
            for variant in VARIANTS:
                rows = [r for r in value['variants'][variant][field] if r['process_res'] == res and r['case_id'] == case]
                require(len(rows) == 12 and canonical_hash(rows) == canonical_hash(case_normal['variants'][variant][field]),
                    'Case/aggregate mismatch')
                for row in rows:
                    original, metadata = old[slot(row)], row['joint_band_seed_replay']
                    require(row['error'] is None and row['graph']['state'] == 'complete' and row['native_state'] == 'complete'
                        and row['gt_read'] is False and metadata['track'] == track and metadata['variant'] == variant
                        and metadata['source_row_sha256'] == canonical_hash(original), 'Unbound or failed row')
                    receipt = row['graph']['joint_band_seed_axis']
                    shared, binding = metadata['shared_fit_receipt'], metadata['input_binding']
                    sha = canonical_hash(shared)
                    require(sha == metadata['shared_fit_receipt_sha256'] == receipt['shared_fit_receipt_sha256']
                        and shared['input_binding'] == binding and shared['policy'] == algorithm.POLICY
                        and receipt['variant'] == variant
                        and receipt['output_segments_sha256'] == canonical_hash(row['graph']['segments'])
                        and shared['output_segments_sha256'][variant] == receipt['output_segments_sha256']
                        and binding['parent_graph_sha256'] == canonical_hash(original['graph'])
                        and binding['native_segments_sha256'] == canonical_hash(original['native_segments'])
                        and binding['context_content_fingerprint'] == metadata['evidence_binding']['context_content_fingerprint'],
                        'Shared fit or variant detached from input/output')
                    verify_support(original, metadata, plan)
                    require(canonical_hash({k: v for k, v in row.items() if k not in ('graph', 'joint_band_seed_replay')})
                        == canonical_hash({k: v for k, v in original.items() if k != 'graph'}), 'Non-graph source fields changed')
                    pair_key = (track, *slot(row))
                    require(pair_key not in paired or paired[pair_key] == sha, 'Variant recomputed or changed shared fit')
                    paired[pair_key] = sha
                    fit_key = (res, case, canonical_hash(binding))
                    require(fit_key not in shared_fits or canonical_hash(shared_fits[fit_key]) == sha,
                        'Same input produced inconsistent shared fits')
                    shared_fits[fit_key] = shared
    require(len(paired) == 240 and len(shared_fits) == value['counts']['fresh_transform_calls']
        and sum(r['fresh_fit_calls'] for r in shared_fits.values()) == value['counts']['fresh_fit_calls'],
        'Shared optimization count inconsistent')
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


