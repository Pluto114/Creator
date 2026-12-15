"""Score the complete sealed 240-row joint-band-actual experiment once.

Legacy sampled retention remains unchanged. Continuous diagnostics compare the
new outputs with the SHA-bound original and historical finite-only records;
historical sampled or continuous geometry is never rescored.
"""
import importlib
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_balanced_seed_axis as reference
from creator_eval import continuous_segment_metrics as continuous

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'g2-joint-band-actual-dev-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
TRACK_FIELDS = reference.TRACK_FIELDS
EPSILON, POLICY, metrics = reference.EPSILON, reference.POLICY, reference.metrics
read, write, digest, canonical, require = reference.read, reference.write, reference.digest, reference.canonical, reference.require


def identity(row, track):
    return (track, *reference.key(row))


def continuous_head(score):
    return None if score is None else {key: score[key] for key in
        ('recovery_fraction', 'precision_fraction', 'false_predicted_length_m', 'prediction_length_m',
         'truth_length_m', 'guarded_gap_false_length_m', 'guarded_gap_interior_length_m')}


def continuous_comparison(old, new):
    available = old is not None and new is not None
    def delta(field):
        return None if not available or old[field] is None or new[field] is None else new[field]-old[field]
    recovery, false, gap = [delta(name) for name in
        ('recovery_fraction', 'false_predicted_length_m', 'guarded_gap_false_length_m')]
    clean = available and old['false_predicted_length_m'] == 0.
    return dict(available=available, recovery_delta=recovery, false_length_delta_m=false, guarded_gap_delta_m=gap,
        clean_recovery_loss=bool(clean and old['recovery_fraction'] is not None and old['recovery_fraction'] > 0
            and recovery is not None and recovery < -EPSILON),
        recovery_loss=recovery is not None and recovery < -EPSILON,
        recovery_gain=recovery is not None and recovery > EPSILON,
        false_length_increase=false is not None and false > EPSILON,
        false_length_reduction=false is not None and false < -EPSILON,
        guarded_gap_increase=gap is not None and gap > EPSILON,
        guarded_gap_reduction=gap is not None and gap < -EPSILON, old=old, new=new)


def continuous_summary(rows):
    names = ('clean_recovery_loss', 'recovery_loss', 'recovery_gain', 'false_length_increase',
             'false_length_reduction', 'guarded_gap_increase', 'guarded_gap_reduction')
    return dict(comparisons=len(rows), unavailable=sum(not r['available'] for r in rows),
        **{name: sum(bool(r[name]) for r in rows) for name in names},
        protection=all(r['available'] and not any(r[name] for name in
            ('clean_recovery_loss', 'false_length_increase', 'guarded_gap_increase')) for r in rows),
        diagnostic_only=True, replaces_legacy_gate=False)


def load_references(plan):
    """Only called after runner verification and the evaluation-started seal."""
    truths = {cohort: value['sha256'] for cohort, value in plan['truths'].items()}
    original_normal = reference.load_source_normal(plan)
    original = reference.load_source_scores(plan, original_normal)
    historical = plan['config']['historical_factorial_source']
    folder = ROOT / '.runtime/experiments' / historical['run_id']
    require(digest(folder / 'evaluation.json') == historical['evaluation_sha256'], 'Historical sampled evaluation changed')
    report = read(folder / 'evaluation.json')
    require(report['run_id'] == historical['run_id'] and report['normal_sha256'] == historical['normal_sha256']
        and report['plan_sha256'] == historical['plan_sha256'] and report['physical_policy'] == POLICY
        and report['quality_delta_epsilon'] == EPSILON and report['truth_hashes'] == truths,
        'Historical sampled source/policy/truth binding differs')
    finite = {field: [r for r in report[field] if r['factorial_variant'] == 'finite_only'] for _, field in TRACK_FIELDS}
    for _, field in TRACK_FIELDS:
        reference.verify_rows(finite[field])
    declared = plan['config']['historical_continuous_source']
    folder = ROOT / '.runtime/experiments' / declared['run_id']
    require(digest(folder / 'evaluation.json') == declared['evaluation_sha256']
        and digest(folder / 'metric-inputs.json') == declared['metric_inputs_sha256'], 'Historical continuous artifacts changed')
    catalog, continuous_report = read(folder / 'metric-inputs.json'), read(folder / 'evaluation.json')
    require(catalog['execution_complete'] is True and catalog['plan_sha256'] == declared['plan_sha256']
        and continuous_report['run_id'] == declared['run_id']
        and continuous_report['plan_sha256'] == declared['plan_sha256']
        and continuous_report['normal_sha256'] == declared['normal_sha256']
        and continuous_report['metric_inputs_sha256'] == declared['metric_inputs_sha256']
        and continuous_report['sampled_policy'] == POLICY and continuous_report['continuous_policy'] == continuous.POLICY
        and continuous_report['quality_delta_epsilon'] == EPSILON and continuous_report['truth_hashes'] == truths,
        'Historical continuous policy/normal/catalog/truth differs')
    def relevant(row):
        return row['family'] in ('original', 'finite_only')
    catalog_rows = {(r['family'], *identity(r, r['track'])): r for r in catalog['rows'] if relevant(r)}
    scored_rows = {(r['family'], *identity(r, r['track'])): r for r in continuous_report['rows'] if relevant(r)}
    require(len(catalog_rows) == len(scored_rows) == 480
        and sum(relevant(r) for r in catalog['rows']) == sum(relevant(r) for r in continuous_report['rows']) == 480,
        'Unique complete original/finite historical catalog required')
    inherited = {}
    for family, batch in (('original', original), ('finite_only', finite)):
        for track, field in TRACK_FIELDS:
            for row in batch[field]:
                key = (family, *identity(row, track))
                source, scored = catalog_rows[key], scored_rows[key]
                expected_normal_sha = (historical['normal_sha256'] if family == 'finite_only' else
                    next(s['normal_sha256'] for s in plan['config']['source_runs'] if s['process_res'] == row['process_res']))
                require(source['source_normal_sha256'] == expected_normal_sha
                    and canonical({k: v for k, v in row.items() if k not in reference.SCORED_FIELDS}) == source['source_row_sha256'],
                    'Historical sampled row detached from sealed normal row')
                require(canonical({k: v for k, v in scored.items() if k not in ('sampled', 'continuous')}) == canonical(source),
                    'Continuous row detached from entire source catalog record')
                for output in ('common', 'native'):
                    state, segments = ((row['graph']['state'], row['graph']['segments']) if output == 'common'
                        else (row['native_state'], row['native_segments']))
                    require(source[output+'_state'] == state and canonical(source[output+'_segments']) == canonical(segments)
                        and canonical(scored['sampled'][output]) == canonical(row[output+'_evaluation']),
                        'Historical continuous/sample geometry binding differs')
                    value = scored['continuous'][output]
                    applicable = output == 'common' or row['variant'] != 'base'
                    require(value['applicable'] is applicable, 'Historical applicability differs')
                    if applicable:
                        score_key = canonical(dict(case_id=row['case_id'], segments=segments, policy=continuous.POLICY))
                        require(value['score_key'] == score_key, 'Historical continuous cache key differs')
                        cached = continuous_report['continuous_score_cache'][score_key]
                        require(value['scoring_error'] == cached['scoring_error']
                            and canonical(value['head']) == canonical(continuous_head(cached['score'])),
                            'Historical continuous head/error detached from cached score')
                    else:
                        require(value == dict(applicable=False, score_key=None, scoring_error=None, head=None),
                            'Base-native must remain unavailable')
                inherited[key] = scored['continuous']
    require(len(inherited) == 480, 'All historical heads required')
    return original, finite, inherited


def score_continuous_rows(normal, truths):
    cache, counts, rows = {}, Counter(), {}
    for track, field in TRACK_FIELDS:
        for row in normal[field]:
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
    require(sum(counts.values()) == 440 and len(rows) == 240, 'Complete 440 applicable continuous slots required')
    return rows, cache, counts


def evaluate():
    started = time.perf_counter()
    runner = importlib.import_module('run_g2_joint_band_actual')
    require(runner.RUN == RUN, 'Wrong joint-band-actual run')
    plan, normal = runner.verify_complete()
    manifest = read(RUN / 'manifest.json')
    require(plan['physical_policy'] == POLICY and plan['config']['quality_delta_epsilon'] == EPSILON,
        'Frozen sampled physical policy and epsilon required')
    require(manifest['normal_sha256'] == digest(RUN / 'normal.json')
        and manifest['plan_sha256'] == normal['plan_sha256'] == digest(RUN / 'plan.json')
        and all(data.get(name) is True for data in (normal, manifest) for name in ('execution_complete', 'evaluation_allowed')),
        'Complete verified normal seal required')
    for _, field in TRACK_FIELDS:
        reference.verify_rows(normal[field])
    require(plan['truths'] == reference.source_truth_declarations(plan), 'Frozen truth declarations differ')
    write(RUN / 'evaluation-started.json', dict(normal_sha256=manifest['normal_sha256'],
        scope='All 240 new outputs and source/native/case bindings verified before any historical evaluation or GT read'))
    original, finite, historical_continuous = load_references(plan)
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan['truths'].items():
        path = ROOT / declaration['path']
        require(digest(path) == declaration['sha256'], 'Declared GT changed')
        truth_hashes[cohort] = declaration['sha256']
        for item in read(path)['cases']:
            require(item['case_id'] not in truths, 'Duplicate truth case')
            truths[item['case_id']] = item['declared']
    require(set(truths) == set(reference.CASES), 'Complete truth inventory required')
    cache, counts = {}, Counter()
    for _, field in TRACK_FIELDS:
        metrics.score_all(normal[field], truths, cache, counts)
    require(sum(counts.values()) == 440, 'Complete 440 applicable sampled slots required')
    versus_original = reference.build_comparisons(normal, original)
    versus_finite = reference.build_comparisons(normal, finite)
    # This exact immutable sampled summary alone decides the legacy gate.
    summary = reference.summarize(normal, versus_original)
    finite_summary = reference.summarize(normal, versus_finite)
    finite_summary.update(reference_family='finite_only', diagnostic_reference_only=True,
                          included_in_primary_retention_gate=False)
    current_continuous, continuous_cache, continuous_counts = score_continuous_rows(normal, truths)
    diagnostic, native, errors = {'original': [], 'finite_only': []}, [], []
    for track, field in TRACK_FIELDS:
        for row in normal[field]:
            key, current = identity(row, track), current_continuous[identity(row, track)]
            for output in ('common', 'native'):
                if current[output]['scoring_error']:
                    errors.append(dict(row_key=list(key), output=output, error=current[output]['scoring_error']))
            for family in diagnostic:
                old = historical_continuous[(family, *key)]
                diagnostic[family].append(dict(row_key=list(key), reference_family=family,
                    **continuous_comparison(old['common']['head'], current['common']['head'])))
                native.append(dict(row_key=list(key), reference_family=family,
                    applicable=current['native']['applicable'], continuous_exact=canonical(old['native']) == canonical(current['native'])))
    require(all(len(v) == 240 for v in diagnostic.values()) and len(native) == 480,
        'Complete continuous comparison matrices required')
    # Exactly one same-batch controls set; finite reference does not change it.
    require(canonical(versus_original['same_batch_common_controls']) == canonical(versus_finite['same_batch_common_controls']),
        'Same-batch controls must not depend on historical reference')
    report = dict(run_id=RUN_ID, normal_sha256=manifest['normal_sha256'], plan_sha256=normal['plan_sha256'],
        physical_policy=POLICY, continuous_policy=continuous.POLICY, quality_delta_epsilon=EPSILON,
        truth_hashes=truth_hashes, rows=normal['rows'], parent_rows=normal['parent_rows'],
        **versus_original, sampled_vs_finite=versus_finite['same_slot_common_comparisons'],
        finite_output_vs_finite=versus_finite['finite_output_diagnostics'],
        native_vs_finite=versus_finite['native_exact_comparisons'], summary=summary,
        versus_finite_summary=finite_summary, development_retention_gate_passed=summary['development_retention_gate_passed'],
        continuous_rows=[dict(row_key=list(k), outputs=v) for k, v in current_continuous.items()],
        continuous_score_cache=continuous_cache, continuous_vs_original=diagnostic['original'],
        continuous_vs_finite=diagnostic['finite_only'], continuous_native_exact=native,
        continuous_summary=dict(by_reference={k: continuous_summary(v) for k, v in diagnostic.items()},
            error_count=len(errors), errors=errors, native_all_exact=all(r['continuous_exact'] for r in native)),
        scoring_counts=dict(counts), continuous_scoring_counts=dict(continuous_counts),
        historical_reference=dict(original_source_runs=plan['config']['source_runs'],
            finite_source=plan['config']['historical_factorial_source'], continuous_source=plan['config']['historical_continuous_source'],
            sampled_rows_reused=480, continuous_rows_reused=480, historical_fresh_score_calls=0),
        sampled_new_applicable_geometry_slots=440, continuous_new_applicable_geometry_slots=440,
        continuous_replaces_legacy_gate=False, endpoint_or_component_gate_added=False,
        gt_read=True, new_model_calls=0, new_fit_calls=normal['counts']['fresh_fit_calls'], formal_G2_GO=False, stable_promotion_allowed=False,
        independent_test=False, blind_evaluation=False, full_photo_pipeline=False,
        elapsed_seconds=time.perf_counter()-started)
    write(RUN / 'evaluation.json', report)
    print(json.dumps(dict(summary=summary, versus_finite_summary=finite_summary,
        continuous_summary=report['continuous_summary'], scoring_counts=dict(counts),
        continuous_scoring_counts=dict(continuous_counts)), ensure_ascii=False))


if __name__ == '__main__':
    evaluate()
