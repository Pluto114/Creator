"""Evaluate two predeclared seed mappings after the complete 480-row seal.

Only seed_rigid is the primary method. The immutable sampled gate compares it
with the original outputs; projected mapping, joint-actual comparisons and all
continuous metrics remain diagnostics. Historical geometry is never rescored.
"""

import importlib
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_joint_band_actual as previous

reference, continuous = previous.reference, previous.continuous
TRACK_FIELDS = reference.TRACK_FIELDS
EPSILON, POLICY, metrics = reference.EPSILON, reference.POLICY, reference.metrics
read, write, digest, canonical, require = reference.read, reference.write, reference.digest, reference.canonical, reference.require
identity, continuous_head = previous.identity, previous.continuous_head
ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'g2-joint-band-seed-dev-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
VARIANTS = ('seed_projected', 'seed_rigid')
PRIMARY = 'seed_rigid'
JOINT_ACTUAL = dict(run_id='g2-joint-band-actual-dev-20261110-001',
    plan_sha256='882392462f679d2cc8e4a0067e5a6ae3eaf7899790d08cbae43cc8a7d535063d',
    normal_sha256='3aaeef6c752078afdd14836ee4434430f226b5be4623a43d927544626b6ed064',
    evaluation_sha256='499cb8fb7205f74d026d7f9ed965e2d8299b6767b05fabfd77aa4ffac307285d')


def verify_variants(plan, normal):
    """Pure inventory gate, before opening any evaluation or truth payload."""
    require(plan['config']['variants'] == list(VARIANTS)
        and plan['config']['primary_variant'] == PRIMARY
        and set(normal['variants']) == set(VARIANTS), 'Exactly the two predeclared mappings required')
    inventories = {}
    for variant in VARIANTS:
        inventories[variant] = {field: set(reference.verify_rows(normal['variants'][variant][field]))
            for _, field in TRACK_FIELDS}
    require(inventories[VARIANTS[0]] == inventories[VARIANTS[1]], 'Both mappings must cover identical slots')
    return inventories


def verify_continuous_output(value, row, output, cache):
    applicable = output == 'common' or row['variant'] != 'base'
    require(value['applicable'] is applicable, 'Historical continuous applicability differs')
    if not applicable:
        require(value == dict(applicable=False, score_key=None, scoring_error=None, head=None),
            'Base-native must remain unavailable')
        return
    segments = row['graph']['segments'] if output == 'common' else row['native_segments']
    key = canonical(dict(case_id=row['case_id'], segments=segments, policy=continuous.POLICY))
    require(value['score_key'] == key, 'Historical continuous geometry/cache binding differs')
    cached = cache[key]
    require(value['scoring_error'] == cached['scoring_error']
        and canonical(value['head']) == canonical(continuous_head(cached['score'])),
        'Historical continuous head/error detached from cached score')


def load_original_continuous(plan, original):
    declared = plan['config']['historical_continuous_source']
    folder = ROOT / '.runtime/experiments' / declared['run_id']
    require(digest(folder / 'evaluation.json') == declared['evaluation_sha256']
        and digest(folder / 'metric-inputs.json') == declared['metric_inputs_sha256'],
        'Historical continuous artifacts changed')
    catalog, report = read(folder / 'metric-inputs.json'), read(folder / 'evaluation.json')
    require(catalog['execution_complete'] is True and catalog['plan_sha256'] == declared['plan_sha256']
        and report['run_id'] == declared['run_id'] and report['plan_sha256'] == declared['plan_sha256']
        and report['normal_sha256'] == declared['normal_sha256']
        and report['metric_inputs_sha256'] == declared['metric_inputs_sha256']
        and report['sampled_policy'] == POLICY and report['continuous_policy'] == continuous.POLICY
        and report['quality_delta_epsilon'] == EPSILON
        and report['truth_hashes'] == {name: value['sha256'] for name, value in plan['truths'].items()},
        'Historical continuous policy/normal/catalog/truth differs')
    source_rows = [row for row in catalog['rows'] if row['family'] == 'original']
    scored_rows = [row for row in report['rows'] if row['family'] == 'original']
    sources = {identity(row, row['track']): row for row in source_rows}
    scored = {identity(row, row['track']): row for row in scored_rows}
    require(len(source_rows) == len(scored_rows) == len(sources) == len(scored) == 240,
        'Unique complete original continuous catalog required')
    inherited = {}
    for track, field in TRACK_FIELDS:
        for row in original[field]:
            key = identity(row, track)
            source, result = sources[key], scored[key]
            normal_sha = next(item['normal_sha256'] for item in plan['config']['source_runs']
                if item['process_res'] == row['process_res'])
            require(source['source_normal_sha256'] == normal_sha
                and source['source_row_sha256'] == canonical({k: v for k, v in row.items()
                    if k not in reference.SCORED_FIELDS}), 'Original continuous catalog detached from full normal row')
            require(canonical({k: v for k, v in result.items() if k not in ('sampled', 'continuous')}) == canonical(source),
                'Original continuous score detached from catalog record')
            for output in ('common', 'native'):
                state, segments = ((row['graph']['state'], row['graph']['segments']) if output == 'common'
                    else (row['native_state'], row['native_segments']))
                require(source[output+'_state'] == state and canonical(source[output+'_segments']) == canonical(segments)
                    and canonical(result['sampled'][output]) == canonical(row[output+'_evaluation']),
                    'Original continuous/sample geometry binding differs')
                verify_continuous_output(result['continuous'][output], row, output, report['continuous_score_cache'])
            inherited[key] = result['continuous']
    require(set(inherited) == set(sources) == set(scored), 'Original continuous slots differ')
    return inherited


def load_joint_actual(plan):
    declared = plan['config']['historical_joint_actual_source']
    require(declared == JOINT_ACTUAL, 'Only the predeclared sealed joint-actual reference is allowed')
    folder = ROOT / '.runtime/experiments' / declared['run_id']
    for filename in ('plan', 'normal', 'evaluation'):
        require(digest(folder / (filename+'.json')) == declared[filename+'_sha256'],
            'Historical joint-actual artifact changed: '+filename)
    old_plan, normal, report = [read(folder / (filename+'.json')) for filename in ('plan', 'normal', 'evaluation')]
    require(old_plan['run_id'] == declared['run_id'] and old_plan['physical_policy'] == POLICY
        and canonical(old_plan['truths']) == canonical(plan['truths'])
        and canonical(old_plan['config']['source_runs']) == canonical(plan['config']['source_runs']),
        'Joint-actual plan must use the same original sources and truths')
    # The sealed earlier normal schema omitted run_id; its exact file SHA and
    # plan SHA bind its identity. Validate an optional ID without requiring it.
    require(normal.get('run_id', declared['run_id']) == report['run_id'] == declared['run_id']
        and normal['plan_sha256'] == report['plan_sha256'] == declared['plan_sha256']
        and report['normal_sha256'] == declared['normal_sha256'] and normal['gt_read'] is False
        and all(normal[name] is True for name in ('execution_complete', 'evaluation_allowed'))
        and report['physical_policy'] == POLICY and report['continuous_policy'] == continuous.POLICY
        and report['quality_delta_epsilon'] == EPSILON
        and report['truth_hashes'] == {name: value['sha256'] for name, value in plan['truths'].items()},
        'Historical joint-actual source/policy/truth binding differs')
    batch = {field: report[field] for _, field in TRACK_FIELDS}
    inherited = {tuple(row['row_key']): row['outputs'] for row in report['continuous_rows']}
    require(len(report['continuous_rows']) == len(inherited) == 240, 'Unique complete joint-actual continuous rows required')
    expected = set()
    for track, field in TRACK_FIELDS:
        originals = reference.verify_rows(normal[field])
        reference.verify_rows(batch[field])
        for row in batch[field]:
            key = identity(row, track)
            expected.add(key)
            require(canonical({k: v for k, v in row.items() if k not in reference.SCORED_FIELDS})
                == canonical(originals[reference.key(row)]), 'Joint-actual score detached from entire normal row')
            require(set(inherited[key]) == {'common', 'native'}, 'Both historical outputs required')
            for output in ('common', 'native'):
                verify_continuous_output(inherited[key][output], row, output, report['continuous_score_cache'])
    require(set(inherited) == expected, 'Joint-actual continuous row identities differ')
    return batch, inherited


def load_references(plan):
    """Called only after all 480 new outputs pass the normal seal."""
    original_normal = reference.load_source_normal(plan)
    original = reference.load_source_scores(plan, original_normal)
    original_continuous = load_original_continuous(plan, original)
    joint_actual, joint_continuous = load_joint_actual(plan)
    return {'original': original, 'joint_actual': joint_actual}, {
        'original': original_continuous, 'joint_actual': joint_continuous}


def score_continuous_rows(batch, truths, cache, counts):
    before, rows = sum(counts.values()), {}
    for track, field in TRACK_FIELDS:
        for row in batch[field]:
            values = {}
            declaration = truths[row['case_id']]
            target = declaration['target']
            truth = target.get('segments', [target.get('endpoints')]) if target['present'] else []
            gaps = [declaration['gap_segment']] if 'gap_segment' in declaration else []
            for output in ('common', 'native'):
                if not row[output+'_evaluation']['applicable']:
                    values[output] = dict(applicable=False, score_key=None, scoring_error=None, head=None)
                    continue
                segments = row['graph']['segments'] if output == 'common' else row['native_segments']
                key = canonical(dict(case_id=row['case_id'], segments=segments, policy=continuous.POLICY))
                if key not in cache:
                    counts['fresh_geometry_score_calls'] += 1
                    try:
                        cache[key] = dict(score=continuous.score_continuous(segments, truth, gaps), scoring_error=None)
                    except Exception as exc:
                        cache[key] = dict(score=None, scoring_error=repr(exc))
                else:
                    counts['exact_geometry_reuses'] += 1
                cached = cache[key]
                values[output] = dict(applicable=True, score_key=key, scoring_error=cached['scoring_error'],
                    head=continuous_head(cached['score']))
            rows[identity(row, track)] = values
    require(sum(counts.values())-before == 440 and len(rows) == 240, 'Each mapping needs all 440 applicable continuous slots')
    return rows


def variant_report(variant, batch, references, inherited, current):
    comparisons = {name: reference.build_comparisons(batch, old) for name, old in references.items()}
    summaries = {name: reference.summarize(batch, value) for name, value in comparisons.items()}
    summaries['joint_actual'].update(reference_family='joint_actual', diagnostic_reference_only=True,
        included_in_primary_retention_gate=False)
    require(canonical(comparisons['original']['same_batch_common_controls'])
        == canonical(comparisons['joint_actual']['same_batch_common_controls']),
        'Same-batch controls must not depend on historical reference')
    diagnostic, native, errors = {name: [] for name in references}, [], []
    for track, field in TRACK_FIELDS:
        for row in batch[field]:
            key = identity(row, track)
            for output in ('common', 'native'):
                if current[key][output]['scoring_error']:
                    errors.append(dict(row_key=list(key), output=output, error=current[key][output]['scoring_error']))
            for name in references:
                old = inherited[name][key]
                diagnostic[name].append(dict(row_key=list(key), reference_family=name,
                    **previous.continuous_comparison(old['common']['head'], current[key]['common']['head'])))
                native.append(dict(row_key=list(key), reference_family=name,
                    applicable=current[key]['native']['applicable'],
                    continuous_exact=canonical(old['native']) == canonical(current[key]['native'])))
    require(all(len(values) == 240 for values in diagnostic.values()) and len(native) == 480,
        'Complete continuous comparison matrices required for each mapping')
    actual = comparisons['joint_actual']
    return dict(mapping_variant=variant, primary_method=variant == PRIMARY,
        diagnostic_variant_only=variant != PRIMARY, rows=batch['rows'], parent_rows=batch['parent_rows'],
        **comparisons['original'], sampled_vs_joint_actual=actual['same_slot_common_comparisons'],
        finite_output_vs_joint_actual=actual['finite_output_diagnostics'], native_vs_joint_actual=actual['native_exact_comparisons'],
        summary=summaries['original'], versus_joint_actual_summary=summaries['joint_actual'],
        development_retention_gate_passed=summaries['original']['development_retention_gate_passed'],
        included_in_primary_retention_gate=variant == PRIMARY,
        continuous_rows=[dict(row_key=list(key), outputs=value) for key, value in current.items()],
        continuous_vs_original=diagnostic['original'], continuous_vs_joint_actual=diagnostic['joint_actual'],
        continuous_native_exact=native, continuous_summary=dict(
            by_reference={name: previous.continuous_summary(values) for name, values in diagnostic.items()},
            error_count=len(errors), errors=errors, native_all_exact=all(row['continuous_exact'] for row in native)),
        sampled_new_applicable_geometry_slots=440, continuous_new_applicable_geometry_slots=440,
        continuous_replaces_legacy_gate=False, endpoint_or_component_gate_added=False)


def evaluate():
    started = time.perf_counter()
    runner = importlib.import_module('run_g2_joint_band_seed')
    require(runner.RUN == RUN, 'Wrong joint-band-seed run')
    plan, normal = runner.verify_complete()
    manifest = read(RUN / 'manifest.json')
    require(plan['physical_policy'] == POLICY and plan['config']['quality_delta_epsilon'] == EPSILON,
        'Frozen sampled physical policy and epsilon required')
    require(normal['run_id'] == RUN_ID and normal['gt_read'] is False
        and manifest['normal_sha256'] == digest(RUN / 'normal.json')
        and manifest['plan_sha256'] == normal['plan_sha256'] == digest(RUN / 'plan.json')
        and all(data.get(name) is True for data in (normal, manifest) for name in ('execution_complete', 'evaluation_allowed')),
        'Complete verified 480-row normal seal required')
    verify_variants(plan, normal)
    require(plan['truths'] == reference.source_truth_declarations(plan), 'Frozen truth declarations differ')
    write(RUN / 'evaluation-started.json', dict(normal_sha256=manifest['normal_sha256'], primary_variant=PRIMARY,
        scope='All 480 new outputs and source/native/shared-fit/case bindings verified before historical evaluation or GT reads'))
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
    cache, counts, continuous_cache, continuous_counts, variants = {}, Counter(), {}, Counter(), {}
    for variant in VARIANTS:
        batch = normal['variants'][variant]
        sampled_before, continuous_before = counts.copy(), continuous_counts.copy()
        for _, field in TRACK_FIELDS:
            metrics.score_all(batch[field], truths, cache, counts)
        sampled_delta = counts-sampled_before
        require(sum(sampled_delta.values()) == 440, 'Each mapping needs all 440 applicable sampled slots')
        current = score_continuous_rows(batch, truths, continuous_cache, continuous_counts)
        variants[variant] = variant_report(variant, batch, references, inherited, current)
        variants[variant].update(scoring_counts=dict(sampled_delta),
            continuous_scoring_counts=dict(continuous_counts-continuous_before))
    require(sum(counts.values()) == sum(continuous_counts.values()) == 880, 'Complete dual-mapping score slots required')
    primary_summary = variants[PRIMARY]['summary']
    report = dict(run_id=RUN_ID, normal_sha256=manifest['normal_sha256'], plan_sha256=normal['plan_sha256'],
        physical_policy=POLICY, continuous_policy=continuous.POLICY, quality_delta_epsilon=EPSILON,
        truth_hashes=truth_hashes, primary_variant=PRIMARY, diagnostic_variants=['seed_projected'],
        primary_selected_before_evaluation=True, score_based_variant_selection=False, variants=variants,
        summary=primary_summary, development_retention_gate_passed=primary_summary['development_retention_gate_passed'],
        scoring_counts=dict(counts), continuous_scoring_counts=dict(continuous_counts), continuous_score_cache=continuous_cache,
        historical_reference=dict(original_source_runs=plan['config']['source_runs'],
            joint_actual_source=plan['config']['historical_joint_actual_source'],
            original_continuous_source=plan['config']['historical_continuous_source'],
            sampled_rows_reused=480, continuous_rows_reused=480, historical_fresh_score_calls=0),
        total_rows=480, sampled_new_applicable_geometry_slots=880, continuous_new_applicable_geometry_slots=880,
        continuous_replaces_legacy_gate=False, endpoint_or_component_gate_added=False,
        gt_read=True, new_model_calls=0, new_fit_calls=normal['counts']['fresh_fit_calls'],
        fit_calls_shared_between_mappings=True, formal_G2_GO=False, stable_promotion_allowed=False,
        independent_test=False, blind_evaluation=False, full_photo_pipeline=False,
        elapsed_seconds=time.perf_counter()-started)
    write(RUN / 'evaluation.json', report)
    print(json.dumps(dict(primary_variant=PRIMARY, summary=primary_summary,
        variants={name: {key: value[key] for key in ('summary', 'versus_joint_actual_summary', 'continuous_summary')}
            for name, value in variants.items()}, scoring_counts=dict(counts),
        continuous_scoring_counts=dict(continuous_counts)), ensure_ascii=False))


if __name__ == '__main__':
    evaluate()
