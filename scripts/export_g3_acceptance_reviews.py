"""Export all 32 predeclared normal-result views; no model, GT or scoring calls."""

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'creator_acceptance_payload', ROOT / 'blender_addon/creator_recon/bridge/acceptance_payload.py')
FORMAT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FORMAT)
RUN = ROOT / '.runtime/experiments' / FORMAT.RUN_ID
DECISION = ROOT / '.runtime/diagnostics/g2-limited-synthetic-root-20261110-001/final-decision.json'
DECISION_SHA = '724a11e0ed15ce0450cb09094ed9ccee67d6592b5006fa67e3946c1c1b7857a7'
SCHEDULE = ((504, 0), (504, 1), (756, 0))
ARMS = ('base', 'baseline', 'cylinder_support', 'depth_tls_single_span',
    'depth_ransac_single_span', 'baseline_boundary')
FLAGS = ('execution_complete', 'all_workers_complete', 'evaluation_allowed')
require = FORMAT.require


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_bound(path, expected):
    raw = Path(path).read_bytes()
    require(sha(raw) == expected, 'Sealed source changed: ' + str(path))
    return raw


def parse(raw):
    return json.loads(raw, object_pairs_hook=FORMAT.unique_object, parse_constant=FORMAT.reject_constant)


def evaluation_metadata(raw):
    """Decode only top-level identity/inventory and batch metadata, skipping row scores."""
    text, decoder = raw.decode('utf-8'), json.JSONDecoder(object_pairs_hook=FORMAT.unique_object,
        parse_constant=FORMAT.reject_constant)
    wanted = {'run_id', 'normal_sha256', 'plan_sha256', 'total_rows', 'applicable_scoring_slots', 'batch_summaries'}
    result, seen, position = {}, set(), 0

    def whitespace(index):
        while index < len(text) and text[index].isspace():
            index += 1
        return index

    def skip(index):
        if text[index] not in '[{':
            return decoder.raw_decode(text, index)[1]
        stack, quoted, escaped = [], False, False
        for end in range(index, len(text)):
            char = text[end]
            if quoted:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in '[{':
                stack.append(char)
            elif char in ']}':
                require(stack and stack.pop() == ( '[' if char == ']' else '{'), 'Malformed skipped JSON')
                if not stack:
                    return end + 1
        raise ValueError('Unterminated skipped JSON')

    position = whitespace(position)
    require(position < len(text) and text[position] == '{', 'Evaluation metadata object required')
    position += 1
    while True:
        position = whitespace(position)
        if text[position] == '}':
            position += 1
            break
        key, position = decoder.raw_decode(text, position)
        require(isinstance(key, str) and key not in seen, 'Duplicate evaluation top-level field')
        seen.add(key)
        position = whitespace(position)
        require(text[position] == ':', 'Missing JSON colon')
        position = whitespace(position + 1)
        if key in wanted:
            result[key], position = decoder.raw_decode(text, position)
        else:
            position = skip(position)
        position = whitespace(position)
        require(text[position] in ',}', 'Malformed top-level metadata delimiter')
        if text[position] == '}':
            position += 1
            break
        position += 1
    require(whitespace(position) == len(text) and set(result) == wanted, 'Incomplete evaluation metadata')
    result['batch_summaries'] = [{key: row[key] for key in
        ('process_res', 'repeat', 'total_rows', 'scoring_errors', 'development_gate_passed')}
        for row in result['batch_summaries']]
    return result


def identity(row):
    require(isinstance(row, dict) and type(row.get('process_res')) is int
        and type(row.get('repeat')) is int and type(row.get('fraction')) in (int, float), 'Typed row identity required')
    return tuple(row[key] for key in ('process_res', 'repeat', 'case_id', 'variant', 'fraction'))


def validate_sources(normal, manifest, decision, evaluation, hashes):
    evidence = decision.get('evidence_sha256', {})
    require(all(evidence.get(name) == hashes.get(name) for name in
        ('plan.json', 'normal.json', 'manifest.json', 'evaluation.json')),
        'Decision must bind the exact normal/manifest/plan/evaluation')
    require(decision.get('schema') == 'g2-root-scope-decision-1' and decision.get('run_id') == FORMAT.RUN_ID
        and decision.get('limited_synthetic_G2_GO') is True and decision.get('formal_G2_GO') is True
        and decision.get('acceptance_scope') == FORMAT.ACCEPTANCE_SCOPE
        and decision.get('default_process_res') == 504
        and decision.get('stable_promotion_allowed') is False
        and decision.get('independent_capture') is False, 'Signed limited synthetic decision required')
    require(manifest.get('state') == 'normal_complete'
        and normal.get('run_id') == evaluation.get('run_id') == FORMAT.RUN_ID
        and normal.get('gt_read') is False
        and manifest.get('normal_sha256') == evaluation.get('normal_sha256') == hashes['normal.json']
        and manifest.get('plan_sha256') == normal.get('plan_sha256') == evaluation.get('plan_sha256') == hashes['plan.json']
        and all(value.get(key) is True for value in (manifest, normal) for key in FLAGS),
        'Complete matching normal seal required')
    require(evaluation.get('total_rows') == 144 and evaluation.get('applicable_scoring_slots') == 264,
        'Complete evaluation metadata required')
    expected = {(res, rep, case, arm, fraction) for res, rep in SCHEDULE
        for case in FORMAT.CASES for arm in ARMS for fraction in FORMAT.FRACTIONS}
    indexed = {}
    for field in ('rows', 'parent_rows'):
        rows = normal.get(field)
        require(isinstance(rows, list) and len(rows) == 72, 'Complete normal track required')
        indexed[field] = {identity(row): row for row in rows}
        require(len(indexed[field]) == 72 and set(indexed[field]) == expected, 'Unique complete row inventory required')
        require(all(row.get('error') is None and row.get('gt_read') is False
            and row.get('cohort') == 'unseen_synthetic' and row['graph'].get('state') == 'complete'
            and row.get('native_state') == 'complete' for row in rows), 'Failed or foreign row cannot enter display batch')
    batches = evaluation['batch_summaries']
    require(isinstance(batches, list) and len(batches) == 3, 'Three scheduled batch statuses required')
    gate = {}
    for batch in batches:
        require(type(batch.get('process_res')) is int and type(batch.get('repeat')) is int
            and type(batch.get('development_gate_passed')) is bool and batch.get('total_rows') == 48
            and batch.get('scoring_errors') == 0, 'Malformed batch status metadata')
        key = (batch['process_res'], batch['repeat'])
        require(key not in gate, 'Duplicate batch status')
        gate[key] = batch['development_gate_passed']
    require(gate == {(504, 0): True, (504, 1): True, (756, 0): False}
        and decision.get('default_quality_gate_passes') == [True, True]
        and decision.get('strong_756_quality_gate_pass') is False, 'Frozen batch status or root scope differs')
    return indexed, gate


def geometry(row, representation):
    if representation == 'common':
        state, segments = row['graph']['state'], row['graph']['segments']
    else:
        state, segments = row['native_source_state'], row['native_segments']
    return dict(state=state, segments=copy.deepcopy(segments), geometry_sha256=FORMAT.digest(segments))


def build_payloads(normal, manifest, decision, evaluation, hashes, decision_sha):
    indexed, gates = validate_sources(normal, manifest, decision, evaluation, hashes)
    payloads = []
    for case in FORMAT.CASES:
        for res in FORMAT.RESOLUTIONS:
            for fraction in FORMAT.FRACTIONS:
                candidate = indexed['rows'][(res, 0, case, 'baseline', fraction)]
                for representation, comparison in FORMAT.PAIRS:
                    field = 'parent_rows' if comparison == 'parent' else 'rows'
                    arm = {'base': 'base', 'parent': 'baseline', 'ransac': 'depth_ransac_single_span'}[comparison]
                    control = indexed[field][(res, 0, case, arm, fraction)]
                    payload = dict(schema=FORMAT.SCHEMA, run_id=FORMAT.RUN_ID,
                        control_label=FORMAT.CONTROL_LABELS[comparison], coordinate_space=FORMAT.COORDINATE_SPACE,
                        source_normal_sha256=hashes['normal.json'], source_decision_sha256=decision_sha,
                        source_evaluation_sha256=hashes['evaluation.json'], case_id=case, process_res=res,
                        repeat=0, fraction=fraction, representation=representation, comparison=comparison,
                        acceptance_scope=FORMAT.ACCEPTANCE_SCOPE, research_status=FORMAT.RESEARCH_STATUS,
                        gate_status='PASSED_FIXED_BATCH' if gates[(res, 0)] else 'FAILED_FIXED_BATCH',
                        scope_applies_to_configuration=res == 504,
                        candidate=geometry(candidate, representation), control=geometry(control, representation))
                    payload['row_key'] = FORMAT.row_key(payload)
                    FORMAT.validate(payload)
                    scale = 'fine' if fraction == .0025 else 'coarse'
                    name = f'{case}-{res}-rep00-{scale}-{representation}-vs-{comparison}'
                    label = f'{case} / {res} / {scale} / {representation} / vs {comparison}'
                    payloads.append((name, label, payload))
    require(len(payloads) == len({name for name, _, _ in payloads}) == 32, 'All fixed 32 views required')
    return payloads


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def export(output):
    output = Path(output).resolve()
    require(not output.exists(), 'Export directory must be new')
    decision_raw = read_bound(DECISION, DECISION_SHA)
    decision = parse(decision_raw)
    evidence, hashes, sources = decision['evidence_sha256'], {}, {}
    for name in ('manifest.json', 'plan.json', 'normal.json', 'evaluation.json'):
        raw = read_bound(RUN / name, evidence[name])
        hashes[name] = sha(raw)
        if name != 'plan.json':
            sources[name] = evaluation_metadata(raw) if name == 'evaluation.json' else parse(raw)
    payloads = build_payloads(sources['normal.json'], sources['manifest.json'], decision,
        sources['evaluation.json'], hashes, sha(decision_raw))
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for name, label, payload in payloads:
        raw, filename = encoded(payload), name + '.review.json'
        require(len(raw) <= FORMAT.MAX_BYTES, 'Display payload exceeds viewer budget')
        with (output / filename).open('xb') as stream:
            stream.write(raw)
        entries.append(dict(id=name, label=label, path=filename, sha256=sha(raw)))
    catalog = dict(schema=FORMAT.CATALOG_SCHEMA, run_id=FORMAT.RUN_ID, entries=entries,
        source_normal_sha256=hashes['normal.json'], source_decision_sha256=sha(decision_raw),
        source_evaluation_sha256=hashes['evaluation.json'], candidate_variant='baseline', repeat=0,
        acceptance_scope=FORMAT.ACCEPTANCE_SCOPE,
        limitations='Two controlled synthetic objects with public metric fixture and explicit image marks. '
        'Only the default 504 configuration falls within the signed scope; the 756 batch failed. '
        'Saved geometry only: no new inference, real-photo generalization, full-object topology, or boundary-only gain. '
        'Empty/unresolved native results are retained. Batch status is not a per-row quality claim.',
        geometry_source='Normal only; evaluation contributes only sealed batch status metadata',
        new_model_calls=0, new_fits=0, new_scores=0, gt_reads=0)
    raw = encoded(catalog)
    with (output / 'catalog.json').open('xb') as stream:
        stream.write(raw)
    return dict(path=str(output), entries=len(entries), catalog_sha256=sha(raw),
        source_normal_sha256=hashes['normal.json'], new_model_calls=0, new_fits=0, new_scores=0, gt_reads=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(json.dumps(export(parser.parse_args().output), ensure_ascii=False, indent=2))
