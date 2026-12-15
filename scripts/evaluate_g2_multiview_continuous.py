"""Legacy gates plus a separate continuous diagnostic on 1440 sealed outputs."""
import copy
import json
import math
import time
from collections import Counter

import evaluate_g2_balanced_seed_axis as reference
import run_g2_multiview_continuous as runner
from creator_eval import continuous_segment_metrics as continuous

ROOT, RUN, FACTORS, FAMILIES = runner.ROOT, runner.RUN, runner.FACTORS, runner.FAMILIES
read, write, digest, canonical, require = runner.read, runner.write, runner.digest, runner.canonical_hash, runner.require
EPSILON, metrics = reference.EPSILON, reference.metrics
TRACK_FIELDS = reference.TRACK_FIELDS


def key(row):
    return row['family'], row['track'], *runner.slot(row)


def verify_normal():
    plan, frozen = runner.frozen_plan()
    normal, manifest, catalog = [read(RUN / name) for name in ('normal.json', 'manifest.json', 'metric-inputs.json')]
    require(manifest['state'] == 'normal_complete' and all(data.get(flag) is True for data in (normal, manifest)
        for flag in ('execution_complete', 'all_workers_complete', 'evaluation_allowed')),
        'Complete successful new normal required')
    require(all(data['gt_read'] is False for data in (normal, manifest, catalog)), 'Normal GT isolation changed')
    require(len(normal['rows']) == len(normal['parent_rows']) == 240
        and len(normal['workers']) == len(normal['case_evidence']) == 10, 'Complete 480 new output inventory required')
    require(all(normal['counts'].get(name) == 0 for name in ('failed_rows', 'failed_parent_rows', 'worker_failures',
        'fresh_rgb_calls', 'fresh_da3_calls', 'fresh_native_calls', 'fresh_reader_calls', 'fresh_association_searches', 'fresh_fit_calls')),
        'Execution or scope differs')
    require(manifest['normal_sha256'] == digest(RUN / 'normal.json')
        and manifest['metric_inputs_sha256'] == digest(RUN / 'metric-inputs.json')
        and manifest['plan_sha256'] == normal['plan_sha256'] == catalog['plan_sha256'] == frozen['plan_sha256'],
        'Aggregate output binding changed')
    require(runner.validate_catalog(catalog) and catalog['execution_complete']
        and canonical(runner.build_catalog(plan, normal)) == canonical(catalog), 'Complete exact 1440-source catalog required')
    originals = reference.load_source_normal(plan)
    candidate_sha = plan['config']['sealed_candidates']['normal_sha256']
    evidence = {(r['process_res'], r['case_id']): r for r in normal['case_evidence']}
    expected_cases = {(res, case) for res in runner.saved.SOURCE_RUNS for case in runner.CASES}
    require(set(evidence) == expected_cases and {(r['process_res'], r['case_id']) for r in normal['workers']} == expected_cases,
        'All ten unique workers and restoration receipts required')
    for worker in normal['workers']:
        res, case = worker['process_res'], worker['case_id']
        folder = runner.case_folder(res, case)
        require(worker['success'] and worker['exit_code'] == 0 and not worker['timed_out']
            and worker['process_tree_drained'] and worker['artifact_bindings_verified']
            and worker['case_path'] == runner.relative(folder), 'Case execution incomplete')
        completion = read(folder / 'completed.json')
        require(digest(folder / 'completed.json') == worker['completed_sha256']
            and completion['complete_execution'] and completion['failed_rows'] == 0, 'Case completion changed')
        for name in ('normal', 'case-evidence', 'output-binding'):
            field = {'normal': 'normal_sha256', 'case-evidence': 'case_evidence_sha256',
                     'output-binding': 'output_binding_sha256'}[name]
            require(digest(folder / (name + '.json')) == completion[field], 'Case bytes changed')
        require(completion['output_binding_sha256'] == worker['output_binding_sha256'], 'Case inventory detached')
        runner.verify_output_binding(folder)
        item = evidence[(res, case)]
        require(canonical(item) == canonical(read(folder / 'case-evidence.json'))
            and item['all_original_input_bindings_verified'] and item['failed_rows'] == 0 and item['error'] is None
            and item['point_coordinates_materialized'] is False and item['point_coordinate_semantics_recomputed'] is False
            and all(plan['direct_hashes'].get(name) == sha for name, sha in item['direct_hashes'].items())
            and item['sealed_candidate_normal_sha256'] == candidate_sha, 'Saved evidence verification changed')
        require(plan['direct_hashes'][item['source_folder'] + '/normal.json'] == item['source_normal_sha256'],
                'Case source normal detached')
        case_normal = read(folder / 'normal.json')
        for track, field in TRACK_FIELDS:
            actual = [r for r in normal[field] if (r['process_res'], r['case_id']) == (res, case)]
            require(len(actual) == 24 and canonical(actual) == canonical(case_normal[field]), 'Case/aggregate output differs')
    for track, field in TRACK_FIELDS:
        source = {runner.slot(r): r for r in originals[field]}
        expected = {(factor, *identity) for factor in FACTORS for identity in source}
        identities = [(r['factorial_variant'], *runner.slot(r)) for r in normal[field]]
        require(len(set(identities)) == len(identities) and set(identities) == expected, 'Incomplete unique new factor inventory')
        for row in normal[field]:
            old, receipt = source[runner.slot(row)], row['multiview_replay']
            require(row['error'] is None and row['gt_read'] is False and receipt['success'] and receipt['track'] == track
                and receipt['source_row_sha256'] == canonical(old) and receipt['old_graph_sha256'] == canonical(old['graph']),
                'Original row/graph identity changed')
            require(canonical({k: v for k, v in row.items() if k not in ('graph', 'factorial_variant', 'multiview_replay')})
                == canonical({k: v for k, v in old.items() if k != 'graph'}), 'Original data outside explicit output changed')
            binding = receipt['input_binding']
            output = row['graph']['multiview_evidence']
            require(canonical(binding) == canonical(output['input_binding'])
                and binding['factorial_variant'] == output['factorial_variant'] == row['factorial_variant']
                and binding['sealed_candidate_normal_sha256'] == candidate_sha
                and binding['old_graph_sha256'] == canonical(old['graph'])
                and canonical(binding['original_unified_input']) == canonical(old['unified_input_binding'])
                and binding['native_segments_sha256'] == canonical(old['native_segments'])
                and output['output_segments_sha256'] == canonical(row['graph']['segments']), 'New graph binding differs')
            require(type(receipt['reused']) is bool and math.isfinite(receipt['refiner_elapsed_seconds'])
                and receipt['refiner_elapsed_seconds'] >= 0, 'Invalid transform time/reuse receipt')
    return plan, normal, manifest, catalog, originals


def load_historical_scores(plan, originals):
    scores = {}
    previous = reference.load_source_scores(plan, originals)
    for track, field in TRACK_FIELDS:
        for row in previous[field]:
            scores[('original', track, *runner.slot(row))] = row
    declaration = plan['config']['historical_factorial_source']
    path = runner.HISTORICAL / 'evaluation.json'
    require(digest(path) == declaration['evaluation_sha256'], 'Frozen historical score changed')
    historical = read(path)
    require(historical['normal_sha256'] == declaration['normal_sha256']
        and historical['plan_sha256'] == declaration['plan_sha256']
        and historical['physical_policy'] == reference.POLICY and historical['quality_delta_epsilon'] == EPSILON,
        'Historical score policy/binding changed')
    require(historical['truth_hashes'] == {cohort: item['sha256']
        for cohort, item in reference.source_truth_declarations(plan).items()}, 'Historical truth declaration differs')
    for track, field in TRACK_FIELDS:
        for row in historical[field]:
            identity = (row['factorial_variant'], track, *runner.slot(row))
            require(identity not in scores, 'Duplicate historical scored row')
            scores[identity] = row
    require(len(scores) == 960, 'All 960 historical scored rows required')
    return scores, historical


def continuous_comparison(old, new):
    """Use direct uncovered arc length; never reconstruct it from precision."""
    available = old is not None and new is not None
    def delta(field):
        return None if not available or old[field] is None or new[field] is None else new[field] - old[field]
    recovery, false, gap = delta('recovery_fraction'), delta('false_predicted_length_m'), delta('guarded_gap_false_length_m')
    clean = available and old['false_predicted_length_m'] == 0.
    return dict(available=available, recovery_delta=recovery, false_length_delta_m=false, guarded_gap_delta_m=gap,
        clean_recovery_loss=bool(clean and old['recovery_fraction'] is not None and old['recovery_fraction'] > 0
            and recovery is not None and recovery < -EPSILON),
        recovery_loss=recovery is not None and recovery < -EPSILON,
        recovery_gain=recovery is not None and recovery > EPSILON,
        false_length_increase=false is not None and false > EPSILON,
        false_length_reduction=false is not None and false < -EPSILON,
        guarded_gap_increase=gap is not None and gap > EPSILON,
        guarded_gap_reduction=gap is not None and gap < -EPSILON,
        old=old, new=new)


def continuous_summary(comparisons):
    names = ('clean_recovery_loss', 'recovery_loss', 'recovery_gain', 'false_length_increase',
             'false_length_reduction', 'guarded_gap_increase', 'guarded_gap_reduction')
    counts = {name: sum(bool(row[name]) for row in comparisons) for name in names}
    return dict(comparisons=len(comparisons), unavailable=sum(not row['available'] for row in comparisons), **counts,
        protection=all(row['available'] and not any(row[name] for name in
            ('clean_recovery_loss', 'false_length_increase', 'guarded_gap_increase')) for row in comparisons),
        any_improvement=any(row['recovery_gain'] or row['false_length_reduction'] or row['guarded_gap_reduction'] for row in comparisons),
        diagnostic_only=True, replaces_legacy_gate=False)


def continuous_head(score):
    if score is None:
        return None
    return {name: score[name] for name in ('recovery_fraction', 'precision_fraction', 'false_predicted_length_m',
        'prediction_length_m', 'truth_length_m', 'guarded_gap_false_length_m', 'guarded_gap_interior_length_m')}


def family_summary(legacy, diagnostic, native, sampled_errors):
    native_sampled_exact = all(r['geometry_and_state_exact'] and r['sampled_exact'] for r in native)
    native_continuous_exact = all(r['continuous_exact'] for r in native)
    legacy_gate = not sampled_errors and native_sampled_exact and metrics.protected(legacy) and any(
        r['any_declared_improvement'] for r in legacy)
    return dict(legacy_sampled=dict(**reference.counts(legacy),
        recovery_loss=sum(r['recovery_loss'] for r in legacy), protection=metrics.protected(legacy),
        development_retention_gate_passed=legacy_gate), continuous_diagnostic=continuous_summary(diagnostic),
        native_geometry_and_sampled_exact=native_sampled_exact, continuous_native_exact=native_continuous_exact,
        native_exact=native_sampled_exact and native_continuous_exact)


def evaluate():
    started = time.perf_counter()
    plan, normal, manifest, catalog, originals = verify_normal()
    write(RUN / 'evaluation-started.json', dict(normal_sha256=manifest['normal_sha256'],
        metric_inputs_sha256=manifest['metric_inputs_sha256'], total_rows=1440, fresh_rows=480,
        scope='Complete sealed 480 new and 960 historical geometry rows verified before score/GT reads'))
    source_scores, historical = load_historical_scores(plan, originals)
    truths, truth_hashes = {}, {}
    for cohort, declaration in reference.source_truth_declarations(plan).items():
        path = ROOT / declaration['path']
        require(digest(path) == declaration['sha256'], 'Declared GT changed')
        truth_hashes[cohort] = declaration['sha256']
        for case in read(path)['cases']:
            require(case['case_id'] not in truths, 'Duplicate truth case')
            truths[case['case_id']] = case['declared']
    require(set(truths) == set(runner.CASES), 'Complete five-case truth required')
    sample_cache, sampled_counts = {}, Counter()
    for track, field in TRACK_FIELDS:
        metrics.score_all(normal[field], truths, sample_cache, sampled_counts)
        for row in normal[field]:
            source_scores[(row['factorial_variant'], track, *runner.slot(row))] = row
    require(len(source_scores) == 1440, 'Complete sampled row mapping required')
    records, continuous_cache, continuous_counts = [], {}, Counter()
    for record in catalog['rows']:
        row = source_scores[key(record)]
        unscored = {name: value for name, value in row.items() if name not in reference.SCORED_FIELDS}
        require(canonical(unscored) == record['source_row_sha256'], 'Sampled score detached from sealed source row')
        scored = dict(copy.deepcopy(record), sampled={}, continuous={})
        declaration = truths[record['case_id']]
        target = declaration['target']
        truth = target.get('segments', [target.get('endpoints')]) if target['present'] else []
        gaps = [declaration['gap_segment']] if 'gap_segment' in declaration else []
        for output in ('common', 'native'):
            sampled = row[output + '_evaluation']
            scored['sampled'][output] = sampled
            if not sampled['applicable']:
                scored['continuous'][output] = dict(applicable=False, score_key=None, scoring_error=None, head=None)
                continue
            identity = canonical(dict(case_id=record['case_id'], segments=record[output + '_segments'], policy=continuous.POLICY))
            if identity not in continuous_cache:
                continuous_counts['fresh_geometry_score_calls'] += 1
                try:
                    result = continuous.score_continuous(record[output + '_segments'], truth, gaps)
                    continuous_cache[identity] = dict(score=result, scoring_error=None)
                except Exception as exc:
                    continuous_cache[identity] = dict(score=None, scoring_error=repr(exc))
            else:
                continuous_counts['exact_geometry_reuses'] += 1
            result = continuous_cache[identity]
            scored['continuous'][output] = dict(applicable=True, score_key=identity,
                scoring_error=result['scoring_error'], head=continuous_head(result['score']))
        records.append(scored)
    indexed = {key(row): row for row in records}
    sampled_comparisons, continuous_comparisons, finite_diagnostics, native = [], [], [], []
    for row in records:
        if row['family'] == 'original':
            continue
        identity = key(row)
        old_id = ('original', *identity[1:])
        old, source, previous = indexed[old_id], source_scores[identity], source_scores[old_id]
        comparison = reference.detailed_comparison(previous, source, track=row['track'], category='vs_original_common')
        comparison['family'] = row['family']
        comparison['recovery_loss'] = comparison['recovery_delta'] is not None and comparison['recovery_delta'] < -EPSILON
        sampled_comparisons.append(comparison)
        continuous_comparisons.append(dict(family=row['family'], track=row['track'], row_key=list(identity),
            **continuous_comparison(old['continuous']['common']['head'], row['continuous']['common']['head'])))
        finite_diagnostics.append(dict(family=row['family'], **reference.finite_diagnostic(previous, source, row['track'])))
        native.append(dict(row_key=list(identity), geometry_and_state_exact=all(canonical(row[name]) == canonical(old[name])
            for name in ('native_state', 'native_source_state', 'native_segments')),
            sampled_exact=canonical(row['sampled']['native']) == canonical(old['sampled']['native']),
            continuous_exact=canonical(row['continuous']['native']) == canonical(old['continuous']['native'])))
    sampled_errors = [dict(row_key=list(key(row)), output=output, error=row['sampled'][output]['scoring_error'])
        for row in records for output in ('common', 'native') if row['sampled'][output]['scoring_error']]
    continuous_errors = [dict(row_key=list(key(row)), output=output, error=row['continuous'][output]['scoring_error'])
        for row in records for output in ('common', 'native') if row['continuous'][output]['scoring_error']]
    summaries, controls = {}, []
    for family in FAMILIES[1:]:
        legacy = [r for r in sampled_comparisons if r['family'] == family]
        new = [r for r in continuous_comparisons if r['family'] == family]
        unchanged = [r for r in native if r['row_key'][0] == family]
        require(len(legacy) == len(new) == len(unchanged) == 240, 'Complete per-family comparisons required')
        gate_errors = sampled_errors if family in FACTORS else [e for e in sampled_errors if e['row_key'][0] not in FACTORS]
        summaries[family] = dict(family_summary(legacy, new, unchanged, gate_errors), historical_family=family not in FACTORS)
        legacy_gate = summaries[family]['legacy_sampled']['development_retention_gate_passed']
        if family not in FACTORS:
            require(legacy_gate == historical['development_retention_gate_by_variant'][family], 'Historical gate changed')
        else:
            for row in records:
                if row['family'] != family or row['variant'] not in reference.METHODS:
                    continue
                identity = key(row)
                for arm in reference.CONTROLS:
                    control_id = (*identity[:4], arm, identity[5])
                    control = reference.detailed_comparison(source_scores[control_id], source_scores[identity],
                        track=row['track'], category='new_same_family_track_control')
                    controls.append(dict(family=family, **control))
    crop_checks = []
    for child_family, parent_family in (('finite_only', 'original'), ('combined', 'selection_only'),
                                        ('multiview_combined', 'multiview_selection')):
        for row in records:
            if row['family'] != child_family:
                continue
            old = indexed[(parent_family, *key(row)[1:])]
            change = continuous_comparison(old['continuous']['common']['head'], row['continuous']['common']['head'])
            crop_checks.append(dict(row_key=list(key(row)), parent_family=parent_family,
                false_length_nonincrease=change['false_length_delta_m'] is not None and change['false_length_delta_m'] <= EPSILON,
                gap_nonincrease=change['guarded_gap_delta_m'] is not None and change['guarded_gap_delta_m'] <= EPSILON,
                recovery_nonincrease=change['recovery_delta'] is not None and change['recovery_delta'] <= EPSILON,
                **change))
    require(len(sampled_comparisons) == len(continuous_comparisons) == len(native) == 1200
        and len(controls) == len(crop_checks) == 720, 'Complete comparison matrix required')
    report = dict(run_id=runner.RUN_ID, normal_sha256=manifest['normal_sha256'], plan_sha256=normal['plan_sha256'],
        metric_inputs_sha256=manifest['metric_inputs_sha256'], truth_hashes=truth_hashes,
        sampled_policy=reference.POLICY, continuous_policy=continuous.POLICY, quality_delta_epsilon=EPSILON,
        continuous_clean_reference='positive_recovery_and_exactly_zero_direct_uncovered_length',
        rows=records, continuous_score_cache=continuous_cache, sampled_vs_original=sampled_comparisons,
        continuous_vs_original=continuous_comparisons, finite_output_diagnostics=finite_diagnostics,
        native_exact_comparisons=native, new_common_controls=controls, continuous_crop_checks=crop_checks,
        summary=dict(total_rows=1440, fresh_normal_rows=480, historical_normal_rows_referenced=960,
            sampled_errors=sampled_errors, continuous_errors=continuous_errors,
            sampled_error_count=len(sampled_errors), continuous_error_count=len(continuous_errors),
            by_family=summaries, native_all_exact=all(v['native_exact'] for v in summaries.values()),
            continuous_crop_false_nonincrease=all(r['false_length_nonincrease'] for r in crop_checks),
            continuous_crop_gap_nonincrease=all(r['gap_nonincrease'] for r in crop_checks),
            continuous_crop_recovery_nonincrease=all(r['recovery_nonincrease'] for r in crop_checks)),
        sampled_scoring_counts=dict(sampled_counts), continuous_scoring_counts=dict(continuous_counts),
        historical_sampled_rows_reused=960, historical_fresh_sampled_score_calls=0,
        sampled_new_applicable_geometry_slots=880, continuous_applicable_geometry_slots=2640,
        gt_read=True, formal_G2_GO=False, stable_promotion_allowed=False, independent_test=False,
        blind_evaluation=False, full_photo_pipeline=False, continuous_replaces_legacy_gate=False,
        elapsed_seconds=time.perf_counter()-started)
    write(RUN / 'evaluation.json', report)
    print(json.dumps(report['summary'], ensure_ascii=False))


if __name__ == '__main__':
    evaluate()
