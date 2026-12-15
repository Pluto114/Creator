"""Score the sealed consensus-band/seed rigid method against fixed references.

The original sampled retention gate is unchanged. The previous seed_rigid
method and continuous/finite diagnostics cannot select or promote a method.
"""

import importlib
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_joint_band_seed as previous

reference, continuous = previous.reference, previous.continuous
TRACK_FIELDS = reference.TRACK_FIELDS
EPSILON, POLICY, metrics = reference.EPSILON, reference.POLICY, reference.metrics
read, write, digest, canonical, require = reference.read, reference.write, reference.digest, reference.canonical, reference.require
identity = previous.identity
continuous_comparison = previous.previous.continuous_comparison
continuous_summary = previous.previous.continuous_summary
ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'g2-joint-multiview-seed-dev-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
METHOD = 'consensus_seed_rigid'
JOINT_SEED = dict(run_id='g2-joint-band-seed-dev-20261110-001', variant='seed_rigid',
    plan_sha256='309f4d77a94343c222654c54c8f9ed80cb3f5363a004b4e13d729c124aa43d4e',
    normal_sha256='e6dd286aa226f1fdc6bb1c9cd93c92176b228581fdcca643ac532200981c2b14',
    evaluation_sha256='98b7d49d6645c929331417db83ac287e43f015e210b399d32d3a256a0e9218ef')


def bind_joint_seed(plan, declared, old_plan, normal, report):
    """Bind the exact predeclared nested variant; pure, with no file access."""
    require(declared == JOINT_SEED, 'Only the predeclared sealed seed_rigid reference is allowed')
    variant = declared['variant']
    require(old_plan['run_id'] == declared['run_id'] and old_plan['physical_policy'] == POLICY
        and old_plan['config']['variants'] == list(previous.VARIANTS)
        and old_plan['config']['primary_variant'] == variant
        and canonical(old_plan['truths']) == canonical(plan['truths'])
        and canonical(old_plan['config']['source_runs']) == canonical(plan['config']['source_runs']),
        'Historical seed plan/source/truth/method binding differs')
    require(normal['run_id'] == report['run_id'] == declared['run_id']
        and normal['plan_sha256'] == report['plan_sha256'] == declared['plan_sha256']
        and report['normal_sha256'] == declared['normal_sha256'] and normal['gt_read'] is False
        and all(normal[name] is True for name in ('execution_complete', 'evaluation_allowed'))
        and report['physical_policy'] == POLICY and report['continuous_policy'] == continuous.POLICY
        and report['quality_delta_epsilon'] == EPSILON
        and report['truth_hashes'] == {name: value['sha256'] for name, value in plan['truths'].items()}
        and report['primary_variant'] == variant and report['primary_selected_before_evaluation'] is True
        and report['score_based_variant_selection'] is False,
        'Historical seed normal/evaluation/policy binding differs')
    require(set(normal['variants']) == set(report['variants']) == set(previous.VARIANTS),
        'Exact sealed two-variant source inventory required')
    source, selected = normal['variants'][variant], report['variants'][variant]
    require(selected['mapping_variant'] == variant and selected['primary_method'] is True
        and selected['diagnostic_variant_only'] is False, 'Historical reference must be the frozen rigid primary variant')
    batch = {field: selected[field] for _, field in TRACK_FIELDS}
    inherited = {tuple(row['row_key']): row['outputs'] for row in selected['continuous_rows']}
    require(len(selected['continuous_rows']) == len(inherited) == 240, 'Unique complete seed_rigid continuous rows required')
    expected = set()
    for track, field in TRACK_FIELDS:
        originals = reference.verify_rows(source[field])
        reference.verify_rows(batch[field])
        for row in batch[field]:
            key = identity(row, track)
            expected.add(key)
            require(all(name in row for name in reference.SCORED_FIELDS)
                and canonical({k: v for k, v in row.items() if k not in reference.SCORED_FIELDS})
                == canonical(originals[reference.key(row)]), 'Historical score detached from entire selected-variant normal row')
            require(set(inherited[key]) == {'common', 'native'}, 'Both historical continuous outputs required')
            for output in ('common', 'native'):
                previous.verify_continuous_output(inherited[key][output], row, output, report['continuous_score_cache'])
    require(set(inherited) == expected, 'Historical seed_rigid continuous identities differ')
    return batch, inherited


def load_joint_seed(plan):
    declared = plan['config']['historical_joint_seed_source']
    require(declared == JOINT_SEED, 'Historical seed source differs from predeclared bytes/variant')
    folder = ROOT / '.runtime/experiments' / declared['run_id']
    for filename in ('plan', 'normal', 'evaluation'):
        require(digest(folder / (filename+'.json')) == declared[filename+'_sha256'],
            'Historical seed artifact changed: '+filename)
    artifacts = [read(folder / (filename+'.json')) for filename in ('plan', 'normal', 'evaluation')]
    return bind_joint_seed(plan, declared, *artifacts)


def load_references(plan):
    """Only called after runner verification and the evaluation-started seal."""
    original_normal = reference.load_source_normal(plan)
    original = reference.load_source_scores(plan, original_normal)
    original_continuous = previous.load_original_continuous(plan, original)
    seed, seed_continuous = load_joint_seed(plan)
    return {'original': original, 'seed_rigid': seed}, {'original': original_continuous, 'seed_rigid': seed_continuous}


def build_report(normal, references, inherited, current):
    comparisons = {name: reference.build_comparisons(normal, old) for name, old in references.items()}
    summaries = {name: reference.summarize(normal, value) for name, value in comparisons.items()}
    summaries['seed_rigid'].update(reference_family='seed_rigid', diagnostic_reference_only=True,
        included_in_primary_retention_gate=False)
    require(canonical(comparisons['original']['same_batch_common_controls'])
        == canonical(comparisons['seed_rigid']['same_batch_common_controls']),
        'Same-batch controls must not depend on historical reference')
    diagnostic, native, errors = {name: [] for name in references}, [], []
    for track, field in TRACK_FIELDS:
        for row in normal[field]:
            key = identity(row, track)
            for output in ('common', 'native'):
                if current[key][output]['scoring_error']:
                    errors.append(dict(row_key=list(key), output=output, error=current[key][output]['scoring_error']))
            for name in references:
                old = inherited[name][key]
                diagnostic[name].append(dict(row_key=list(key), reference_family=name,
                    **continuous_comparison(old['common']['head'], current[key]['common']['head'])))
                native.append(dict(row_key=list(key), reference_family=name,
                    applicable=current[key]['native']['applicable'],
                    continuous_exact=canonical(old['native']) == canonical(current[key]['native'])))
    require(all(len(values) == 240 for values in diagnostic.values()) and len(native) == 480,
        'Complete continuous reference matrices required')
    seed = comparisons['seed_rigid']
    return dict(rows=normal['rows'], parent_rows=normal['parent_rows'], **comparisons['original'],
        sampled_vs_seed_rigid=seed['same_slot_common_comparisons'],
        finite_output_vs_seed_rigid=seed['finite_output_diagnostics'], native_vs_seed_rigid=seed['native_exact_comparisons'],
        summary=summaries['original'], versus_seed_rigid_summary=summaries['seed_rigid'],
        development_retention_gate_passed=summaries['original']['development_retention_gate_passed'],
        continuous_rows=[dict(row_key=list(key), outputs=value) for key, value in current.items()],
        continuous_vs_original=diagnostic['original'], continuous_vs_seed_rigid=diagnostic['seed_rigid'],
        continuous_native_exact=native, continuous_summary=dict(
            by_reference={name: continuous_summary(values) for name, values in diagnostic.items()},
            error_count=len(errors), errors=errors, native_all_exact=all(row['continuous_exact'] for row in native)))


def evaluate():
    started = time.perf_counter()
    runner = importlib.import_module('run_g2_joint_multiview_seed')
    require(runner.RUN == RUN, 'Wrong joint-multiview-seed run')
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
        scope='All 240 new rows/source/native/seed/band/case bindings verified before historical evaluation or GT reads'))
    references, inherited = load_references(plan)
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
    require(sum(counts.values()) == 440, 'Complete 440 applicable sampled output slots required')
    current = previous.score_continuous_rows(normal, truths, continuous_cache, continuous_counts)
    comparison_report = build_report(normal, references, inherited, current)
    report = dict(run_id=RUN_ID, normal_sha256=manifest['normal_sha256'], plan_sha256=normal['plan_sha256'],
        primary_method=METHOD, primary_selected_before_evaluation=True, score_based_method_selection=False,
        physical_policy=POLICY, continuous_policy=continuous.POLICY, quality_delta_epsilon=EPSILON,
        truth_hashes=truth_hashes, **comparison_report,
        scoring_counts=dict(counts), continuous_scoring_counts=dict(continuous_counts), continuous_score_cache=continuous_cache,
        historical_reference=dict(original_source_runs=plan['config']['source_runs'],
            joint_seed_source=plan['config']['historical_joint_seed_source'],
            original_continuous_source=plan['config']['historical_continuous_source'],
            sampled_rows_reused=480, continuous_rows_reused=480, historical_fresh_score_calls=0),
        total_rows=240, sampled_new_applicable_geometry_slots=440, continuous_new_applicable_geometry_slots=440,
        continuous_replaces_legacy_gate=False, endpoint_or_component_gate_added=False, per_view_protection_gate_added=False,
        gt_read=True, new_model_calls=0, new_fit_calls=normal['counts']['fresh_fit_calls'],
        formal_G2_GO=False, stable_promotion_allowed=False, independent_test=False, blind_evaluation=False,
        full_photo_pipeline=False, elapsed_seconds=time.perf_counter()-started)
    write(RUN / 'evaluation.json', report)
    print(json.dumps({key: report[key] for key in ('primary_method', 'summary', 'versus_seed_rigid_summary',
        'continuous_summary', 'scoring_counts', 'continuous_scoring_counts')}, ensure_ascii=False))


if __name__ == '__main__':
    evaluate()
