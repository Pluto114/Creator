"""Evaluate the frozen two-object synthetic held-out acceptance batch.

All six fresh workers must seal before truth access. The three scheduled batches
retain the old quality gate; output repeatability is distinct from strict traces
and neither a per-batch pass nor this report automatically grants formal G2 GO.
"""

import importlib
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_acceptance_756 as reference
from creator_eval.g2_acceptance_repeatability import OUTPUT_FIELDS, compare_repeatability

metrics, POLICY, EPSILON = reference.metrics, reference.POLICY, reference.EPSILON
ARMS, SCALES, METHODS, CONTROLS = metrics.ARMS, metrics.SCALES, metrics.METHODS, metrics.CONTROLS
read, write, digest, canonical, require = metrics.read, metrics.write, metrics.digest, metrics.canonical, metrics.require
ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'g2-limited-synthetic-acceptance-20261110-001'
RUN = ROOT / '.runtime/experiments' / RUN_ID
CASES = ('coatstand01', 'plantstand01')
SCHEDULE = ((504, 0), (504, 1), (756, 0))
TRACKS = (('parent', 'parent_rows'), ('strategy', 'rows'))
FLAGS = ('execution_complete', 'all_workers_complete', 'evaluation_allowed')


def key(row):
    require(type(row.get('process_res')) is int and type(row.get('repeat')) is int,
        'Integer resolution/repeat required')
    return tuple(row[name] for name in ('process_res', 'repeat', 'case_id', 'variant', 'fraction'))


def verify_inventory(normal):
    """Pure new-batch binding; failed or incomplete output blocks truth access."""
    require(normal.get('gt_read') is False and all(normal.get(name) is True for name in FLAGS),
        'Complete normal without GT access required')
    expected = {(res, rep, case, arm, scale) for res, rep in SCHEDULE for case in CASES for arm in ARMS for scale in SCALES}
    indexed = {}
    for track, field in TRACKS:
        rows = normal[field]
        require(isinstance(rows, list) and len(rows) == 72, 'All 72 rows per track required')
        identities = [key(row) for row in rows]
        require(len(set(identities)) == 72 and set(identities) == expected, 'Exact scheduled row inventory required')
        for row in rows:
            require(all(name in row for name in OUTPUT_FIELDS) and row['error'] is None and row.get('gt_read') is False
                and row['native_state'] == 'complete' and isinstance(row['native_source_state'], str)
                and isinstance(row['native_segments'], list) and isinstance(row['graph'], dict)
                and row['graph'].get('state') == 'complete' and isinstance(row['graph'].get('segments'), list),
                'Failed or incomplete output blocks evaluation')
        indexed[track] = dict(zip(identities, rows))
    expected_workers = {(res, rep, case) for res, rep in SCHEDULE for case in CASES}
    for field in ('workers', 'repeatability_cases'):
        records = normal[field]
        keys = [(row['process_res'], row['repeat'], row['case_id']) for row in records]
        require(len(records) == len(set(keys)) == 6 and set(keys) == expected_workers,
            'Six unique scheduled worker/receipt records required: '+field)
    require(all(row.get('success') is True and type(row.get('exit_code')) is int and row['exit_code'] == 0
        and row.get('timed_out') is False and row.get('process_tree_drained') is True for row in normal['workers']),
        'Every fresh worker must finish successfully before truth access')
    return indexed


def repeatability_504_input(normal):
    """Select the predeclared 504 repeats without changing old comparison rules."""
    verify_inventory(normal)
    selected = {name: normal[name] for name in FLAGS}
    selected['gt_read'] = False
    for field in ('rows', 'parent_rows', 'workers', 'repeatability_cases'):
        selected[field] = [row for row in normal[field] if row['process_res'] == 504]
    require(len(selected['rows']) == len(selected['parent_rows']) == 48
        and len(selected['workers']) == len(selected['repeatability_cases']) == 4,
        '504 repeat comparison must contain 96 output rows and four workers')
    return selected


def compare(old, new, output, old_track, new_track, category):
    result = reference.detailed_comparison(old, new, output,
        control_track=old_track, current_track=new_track, category=category)
    result.update(process_res=new['process_res'],
        control_full_key=list(key(old)), current_full_key=list(key(new)))
    return result


def comparisons(indexed):
    relative, controls, boundary, gains, cross, coverage = [], [], [], [], [], []
    for identity, row in indexed['strategy'].items():
        for output in ('common', 'native'):
            if output == 'native' and row['variant'] == 'base':
                continue
            relative.append(compare(indexed['parent'][identity], row, output, 'parent', 'strategy', 'same_batch_parent'))
    for track, rows in indexed.items():
        for identity, row in rows.items():
            res, rep, case, arm, scale = identity
            for output in ('common', 'native'):
                if res == 756 and (output == 'common' or arm != 'base'):
                    cross.append(compare(rows[(504, 0, case, arm, scale)], row, output, track, track, 'fixed_504_rep0_vs_756'))
            if arm not in METHODS:
                continue
            for output in ('common', 'native'):
                for control in CONTROLS:
                    if output == 'native' and control == 'base':
                        continue
                    controls.append(compare(rows[(res, rep, case, control, scale)], row, output, track, track, 'same_batch_control'))
                    if res == 756 and track == 'strategy':
                        coverage.append(reference.control_coverage(rows[(504, 0, case, arm, scale)],
                            rows[(504, 0, case, control, scale)], rows[(756, 0, case, control, scale)], output))
                if arm == 'baseline_boundary':
                    boundary.append(compare(rows[(res, rep, case, 'baseline', scale)], row, output, track, track, 'boundary_vs_baseline'))
            if arm != 'cylinder_support':
                gains.append(compare(rows[(res, rep, case, 'base', scale)], row, 'common', track, track, 'baseline_or_boundary_vs_base'))
    require(len(relative) == 132 and len(controls) == 360 and len(boundary) == len(gains) == 48
        and len(cross) == 88 and len(coverage) == 60, 'Complete planned comparison matrices required')
    return dict(relative_parent_comparisons=relative, same_batch_comparisons=controls,
        boundary_comparisons=boundary, base_gain_comparisons=gains,
        cross_resolution_comparisons=cross, strong_756_control_coverage=coverage)


def summarize_batches(normal, comparison):
    summaries = []
    for res, rep in SCHEDULE:
        def chosen(field, *, track=None, output=None):
            return [row for row in comparison[field] if row['process_res'] == res and row['repeat'] == rep
                and (track is None or row['current_track'] == track) and (output is None or row['output'] == output)]
        relative = chosen('relative_parent_comparisons')
        controls = chosen('same_batch_comparisons', track='strategy', output='common')
        gains = chosen('base_gain_comparisons', track='strategy')
        rows = [row for _, field in TRACKS for row in normal[field] if (row['process_res'], row['repeat']) == (res, rep)]
        errors = [dict(track=track, row_key=list(key(row)), output=output, error=row[output+'_evaluation']['scoring_error'])
            for track, field in TRACKS for row in normal[field] if (row['process_res'], row['repeat']) == (res, rep)
            for output in ('common', 'native') if row[output+'_evaluation']['scoring_error']]
        require(len(rows) == 48 and len(relative) == 44 and len(controls) == 36 and len(gains) == 8,
            'Complete per-batch old-gate inventory required')
        # Exact old quality rule; controls from the parent track remain diagnostics.
        passed = not errors and metrics.protected(relative) and metrics.protected(controls) and any(row['recovery_gain'] for row in gains)
        summaries.append(dict(process_res=res, repeat=rep, default_configuration=res == 504,
            total_rows=48, scoring_errors=len(errors), scoring_failures=errors, development_gate_passed=passed,
            relative_parent=metrics.count_comparisons(relative), same_batch_common_controls=metrics.count_comparisons(controls),
            native_control_diagnostics=metrics.count_comparisons(chosen('same_batch_comparisons', track='strategy', output='native')),
            parent_common_control_diagnostics=metrics.count_comparisons(chosen('same_batch_comparisons', track='parent', output='common')),
            baseline_or_boundary_vs_base=metrics.count_comparisons(gains),
            boundary_vs_baseline={output: metrics.count_comparisons(chosen('boundary_comparisons', track='strategy', output=output))
                for output in ('common', 'native')},
            empty_outputs={output: sum(row[output+'_evaluation']['empty'] for row in rows if row[output+'_evaluation']['applicable'])
                for output in ('common', 'native')}, native_inapplicable=sum(not row['native_evaluation']['applicable'] for row in rows)))
    return summaries


def evaluate():
    started = time.perf_counter()
    runner = importlib.import_module('run_g2_limited_synthetic_acceptance')
    require(runner.RUN == RUN, 'Wrong limited synthetic acceptance run')
    plan, normal, manifest = runner.verify_complete()
    require(normal['run_id'] == RUN_ID and manifest['normal_sha256'] == digest(RUN/'normal.json')
        and manifest['plan_sha256'] == normal['plan_sha256'] == digest(RUN/'plan.json')
        and all(manifest.get(name) is True for name in FLAGS), 'Complete normal seal required')
    require(plan['physical_policy'] == POLICY and plan['config']['quality_delta_epsilon'] == EPSILON
        and {case['case_id'] for case in plan['cases']} == set(CASES), 'Frozen original policy and two new assets required')
    indexed = verify_inventory(normal)
    repeatability = compare_repeatability(repeatability_504_input(normal), expected_case_ids=CASES, arms=ARMS, scales=SCALES)
    write(RUN/'repeatability-504.json', repeatability)
    require(repeatability['inventory_complete'] and repeatability['execution_successful'],
        'Incomplete repeatability inventory or execution blocks truth access')
    write(RUN/'evaluation-started.json', dict(normal_sha256=manifest['normal_sha256'],
        scope='All 144 scheduled rows and six workers sealed before first held-out GT read'))
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan['truths'].items():
        path = ROOT/declaration['path']
        require(digest(path) == declaration['sha256'], 'Predeclared held-out truth changed')
        truth_hashes[cohort] = declaration['sha256']
        for case in read(path)['cases']:
            require(case['case_id'] not in truths, 'Duplicate held-out truth case')
            truths[case['case_id']] = case['declared']
    require(set(truths) == set(CASES), 'Exactly the two held-out truth cases required')
    cache, counts = {}, Counter()
    for _, field in TRACKS:
        metrics.score_all(normal[field], truths, cache, counts)
    require(sum(counts.values()) == 264, 'All 264 applicable common/native scoring slots required')
    comparison = comparisons(indexed)
    summaries = summarize_batches(normal, comparison)
    default = [row for row in summaries if row['process_res'] == 504]
    result = dict(run_id=RUN_ID, normal_sha256=manifest['normal_sha256'], plan_sha256=normal['plan_sha256'],
        physical_policy=POLICY, quality_delta_epsilon=EPSILON, truth_hashes=truth_hashes,
        rows=normal['rows'], parent_rows=normal['parent_rows'], batch_summaries=summaries, **comparison,
        scoring_counts=dict(counts), total_rows=144, applicable_scoring_slots=264, native_inapplicable_slots=24,
        default_process_res=504, default_both_quality_gates_passed=all(row['development_gate_passed'] for row in default),
        strong_756_quality_gate_passed=next(row['development_gate_passed'] for row in summaries if row['process_res'] == 756),
        all_batch_quality_gates_passed=all(row['development_gate_passed'] for row in summaries),
        output_repeatability_504_passed=repeatability['output_repeatability_pass'],
        strict_trace_repeatability_504_passed=repeatability['repeatability_pass'],
        default_quality_and_output_repeatability_passed=all(row['development_gate_passed'] for row in default)
            and repeatability['output_repeatability_pass'],
        repeatability_path='repeatability-504.json', repeatability_sha256=digest(RUN/'repeatability-504.json'),
        strict_trace_required_for_output_evidence=False, old_strict_trace_conclusion_changed=False,
        synthetic_heldout=True, independent_capture=False, real_photo_generalization_verified=False,
        formal_G2_GO=False, stable_promotion_allowed=False, final_limited_claim_decision='reserved_for_root_review',
        denominator_scope='Two predeclared new synthetic assets; repeats/arms/scales/views are not additional independent objects',
        finite_structure_scope='All segments and full physical endpoint/boundary/segment-count diagnostics retained in rows and comparisons',
        cross_resolution_scope='756 versus predeclared 504 repeat zero; no per-case default switching or claimed new image information',
        gt_read=True, elapsed_seconds=time.perf_counter()-started)
    write(RUN/'evaluation.json', result)
    print(json.dumps({key: result[key] for key in ('batch_summaries', 'scoring_counts', 'output_repeatability_504_passed',
        'strict_trace_repeatability_504_passed', 'default_quality_and_output_repeatability_passed')}, ensure_ascii=False))


if __name__ == '__main__':
    evaluate()
