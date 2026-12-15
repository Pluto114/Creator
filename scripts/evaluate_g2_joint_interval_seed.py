"""Evaluate the sealed interval-residual method with three fixed references.

Only the immutable sampled comparison with original decides the development
retention gate. Previous seed and consensus methods remain diagnostic references.
"""

import importlib
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_joint_multiview_seed as previous

reference, continuous = previous.reference, previous.continuous
TRACK_FIELDS = reference.TRACK_FIELDS
EPSILON, POLICY, metrics = reference.EPSILON, reference.POLICY, reference.metrics
read, write, digest, canonical, require = reference.read, reference.write, reference.digest, reference.canonical, reference.require
identity = previous.identity
ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'g2-joint-interval-seed-dev-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
METHOD = 'interval_seed_rigid'
CONSENSUS = 'consensus_seed_rigid'
MULTIVIEW = dict(run_id='g2-joint-multiview-seed-dev-20261110-001',
    plan_sha256='2b693342517f52164a199eef490e7599882bc93dfaad4939e6961c8296a04530',
    normal_sha256='9a4379f1b4631db63b2b01ba31a2de0b4458ee62772cad8d0eefcfeb6c2179ea',
    evaluation_sha256='1b251f917d46e842a04911a35529af3efa1b24c34f076065df55750da27c9e6f')


def bind_consensus(plan, declared, old_plan, normal, report):
    """Bind the added flat historical reference without reading files."""
    require(declared == MULTIVIEW, 'Only the predeclared consensus reference is allowed')
    require(old_plan['run_id'] == declared['run_id'] and old_plan['physical_policy'] == POLICY
        and old_plan['config']['primary_method'] == CONSENSUS
        and canonical(old_plan['truths']) == canonical(plan['truths'])
        and all(canonical(old_plan['config'][name]) == canonical(plan['config'][name])
            for name in ('source_runs', 'historical_joint_seed_source')),
        'Consensus reference plan/source/truth/method binding differs')
    require(normal['run_id'] == report['run_id'] == declared['run_id']
        and normal['plan_sha256'] == report['plan_sha256'] == declared['plan_sha256']
        and report['normal_sha256'] == declared['normal_sha256'] and normal['gt_read'] is False
        and all(normal[name] is True for name in ('execution_complete', 'evaluation_allowed'))
        and report['physical_policy'] == POLICY and report['continuous_policy'] == continuous.POLICY
        and report['quality_delta_epsilon'] == EPSILON
        and report['truth_hashes'] == {name: value['sha256'] for name, value in plan['truths'].items()}
        and report['primary_method'] == CONSENSUS and report['primary_selected_before_evaluation'] is True
        and report['score_based_method_selection'] is False,
        'Consensus reference normal/evaluation/policy binding differs')
    batch = {field: report[field] for _, field in TRACK_FIELDS}
    inherited = {tuple(row['row_key']): row['outputs'] for row in report['continuous_rows']}
    require(len(report['continuous_rows']) == len(inherited) == 240, 'Complete unique consensus continuous rows required')
    expected = set()
    for track, field in TRACK_FIELDS:
        originals = reference.verify_rows(normal[field])
        reference.verify_rows(batch[field])
        for row in batch[field]:
            key = identity(row, track)
            expected.add(key)
            require(all(name in row for name in reference.SCORED_FIELDS)
                and canonical({k: v for k, v in row.items() if k not in reference.SCORED_FIELDS})
                == canonical(originals[reference.key(row)]), 'Consensus score detached from entire normal row')
            require(set(inherited[key]) == {'common', 'native'}, 'Both consensus continuous outputs required')
            for output in ('common', 'native'):
                previous.previous.verify_continuous_output(inherited[key][output], row, output, report['continuous_score_cache'])
    require(set(inherited) == expected, 'Consensus continuous row identities differ')
    return batch, inherited


def load_consensus(plan):
    declared = plan['config']['historical_multiview_source']
    require(declared == MULTIVIEW, 'Consensus reference differs from the predeclared bytes')
    folder = ROOT / '.runtime/experiments' / declared['run_id']
    for filename in ('plan', 'normal', 'evaluation'):
        require(digest(folder / (filename+'.json')) == declared[filename+'_sha256'],
            'Historical consensus artifact changed: '+filename)
    return bind_consensus(plan, declared, *(read(folder / (filename+'.json')) for filename in ('plan', 'normal', 'evaluation')))


def build_report(normal, references, inherited, current):
    prior_names = ('original', 'seed_rigid')
    result = previous.build_report(normal, {name: references[name] for name in prior_names},
        {name: inherited[name] for name in prior_names}, current)
    comparisons = reference.build_comparisons(normal, references[CONSENSUS])
    summary = reference.summarize(normal, comparisons)
    summary.update(reference_family=CONSENSUS, diagnostic_reference_only=True,
        direct_residual_ablation_reference=True, included_in_primary_retention_gate=False)
    require(canonical(result['same_batch_common_controls']) == canonical(comparisons['same_batch_common_controls']),
        'The additional reference cannot change same-batch controls')
    diagnostic, native = [], []
    for track, field in TRACK_FIELDS:
        for row in normal[field]:
            key = identity(row, track)
            old, new = inherited[CONSENSUS][key], current[key]
            diagnostic.append(dict(row_key=list(key), reference_family=CONSENSUS,
                **previous.continuous_comparison(old['common']['head'], new['common']['head'])))
            native.append(dict(row_key=list(key), reference_family=CONSENSUS, applicable=new['native']['applicable'],
                continuous_exact=canonical(old['native']) == canonical(new['native'])))
    require(len(diagnostic) == len(native) == 240, 'Complete additional consensus comparison matrix required')
    result.update(sampled_vs_consensus_seed_rigid=comparisons['same_slot_common_comparisons'],
        finite_output_vs_consensus_seed_rigid=comparisons['finite_output_diagnostics'],
        native_vs_consensus_seed_rigid=comparisons['native_exact_comparisons'],
        versus_consensus_seed_rigid_summary=summary, continuous_vs_consensus_seed_rigid=diagnostic)
    result['continuous_native_exact'].extend(native)
    require(len(result['continuous_native_exact']) == 720, 'All three continuous native reference matrices required')
    result['continuous_summary']['by_reference'][CONSENSUS] = previous.continuous_summary(diagnostic)
    result['continuous_summary']['native_all_exact'] = all(row['continuous_exact'] for row in result['continuous_native_exact'])
    return result


def evaluate():
    started = time.perf_counter()
    runner = importlib.import_module('run_g2_joint_interval_seed')
    require(runner.RUN == RUN, 'Wrong joint-interval-seed run')
    plan, normal = runner.verify_complete()
    manifest = read(RUN / 'manifest.json')
    require(plan['physical_policy'] == POLICY and plan['config']['quality_delta_epsilon'] == EPSILON
        and plan['config']['primary_method'] == METHOD, 'Frozen sampled policy/epsilon and sole primary method required')
    require(normal['run_id'] == RUN_ID and normal['gt_read'] is False
        and manifest['normal_sha256'] == digest(RUN / 'normal.json')
        and manifest['plan_sha256'] == normal['plan_sha256'] == digest(RUN / 'plan.json')
        and all(data.get(name) is True for data in (normal, manifest) for name in ('execution_complete', 'evaluation_allowed')),
        'Complete verified 240-row normal seal required')
    for _, field in TRACK_FIELDS:
        reference.verify_rows(normal[field])
    require(plan['truths'] == reference.source_truth_declarations(plan), 'Frozen truth declarations differ')
    write(RUN / 'evaluation-started.json', dict(normal_sha256=manifest['normal_sha256'], primary_method=METHOD,
        scope='All 240 rows/source/native/seed/band/case bindings verified before historical evaluation or GT reads'))
    references, inherited = previous.load_references(plan)
    references[CONSENSUS], inherited[CONSENSUS] = load_consensus(plan)
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan['truths'].items():
        path = ROOT / declaration['path']
        require(digest(path) == declaration['sha256'], 'Declared GT changed')
        truth_hashes[cohort] = declaration['sha256']
        for item in read(path)['cases']:
            require(item['case_id'] not in truths, 'Duplicate truth case')
            truths[item['case_id']] = item['declared']
    require(set(truths) == set(reference.CASES), 'Complete truth inventory required')
    cache, counts, continuous_cache, continuous_counts = {}, Counter(), {}, Counter()
    for _, field in TRACK_FIELDS:
        metrics.score_all(normal[field], truths, cache, counts)
    require(sum(counts.values()) == 440, 'Complete 440 applicable sampled slots required')
    current = previous.previous.score_continuous_rows(normal, truths, continuous_cache, continuous_counts)
    comparison_report = build_report(normal, references, inherited, current)
    report = dict(run_id=RUN_ID, normal_sha256=manifest['normal_sha256'], plan_sha256=normal['plan_sha256'],
        primary_method=METHOD, primary_selected_before_evaluation=True, score_based_method_selection=False,
        physical_policy=POLICY, continuous_policy=continuous.POLICY, quality_delta_epsilon=EPSILON,
        truth_hashes=truth_hashes, **comparison_report, sampled_gate_reference='original',
        scoring_counts=dict(counts), continuous_scoring_counts=dict(continuous_counts), continuous_score_cache=continuous_cache,
        historical_reference=dict(original_source_runs=plan['config']['source_runs'],
            joint_seed_source=plan['config']['historical_joint_seed_source'],
            multiview_source=plan['config']['historical_multiview_source'],
            original_continuous_source=plan['config']['historical_continuous_source'],
            sampled_rows_reused=720, continuous_rows_reused=720, historical_fresh_score_calls=0),
        total_rows=240, sampled_new_applicable_geometry_slots=440, continuous_new_applicable_geometry_slots=440,
        continuous_replaces_legacy_gate=False, endpoint_or_component_gate_added=False, per_view_protection_gate_added=False,
        gt_read=True, new_model_calls=0, new_fit_calls=normal['counts']['fresh_fit_calls'],
        formal_G2_GO=False, stable_promotion_allowed=False, independent_test=False, blind_evaluation=False,
        full_photo_pipeline=False, elapsed_seconds=time.perf_counter()-started)
    write(RUN / 'evaluation.json', report)
    print(json.dumps({key: report[key] for key in ('primary_method', 'summary', 'versus_seed_rigid_summary',
        'versus_consensus_seed_rigid_summary', 'continuous_summary', 'scoring_counts', 'continuous_scoring_counts')}, ensure_ascii=False))


if __name__ == '__main__':
    evaluate()
