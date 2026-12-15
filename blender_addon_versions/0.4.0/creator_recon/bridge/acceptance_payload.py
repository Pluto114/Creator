"""Bounded saved normal-result views of the fixed limited synthetic acceptance."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    'creator_acceptance_legacy_format', Path(__file__).with_name('review_payload.py'))
_LEGACY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_LEGACY)
digest, MAX_BYTES, MAX_SEGMENTS = _LEGACY.digest, _LEGACY.MAX_BYTES, _LEGACY.MAX_SEGMENTS
SCHEMA = 'creator-acceptance-review-1'
CATALOG_SCHEMA = 'creator-acceptance-catalog-1'
RUN_ID = 'g2-limited-synthetic-acceptance-20261110-001'
ACCEPTANCE_SCOPE = 'limited_synthetic_default_504'
RESEARCH_STATUS = 'G2_LIMITED_SYNTHETIC_RESEARCH_ONLY'
COORDINATE_SPACE = 'saved_method_coordinates_without_display_transform'
CASES = ('coatstand01', 'plantstand01')
RESOLUTIONS = (504, 756)
FRACTIONS = (.0025, .005)
PAIRS = (('common', 'base'), ('common', 'parent'), ('native', 'parent'), ('native', 'ransac'))
CONTROL_LABELS = {'base': 'same-batch strategy base', 'parent': 'same-batch baseline parent',
    'ransac': 'same-batch strategy RANSAC'}
FIELDS = {'schema', 'run_id', 'row_key', 'control_label', 'coordinate_space',
    'source_normal_sha256', 'source_decision_sha256', 'source_evaluation_sha256',
    'case_id', 'process_res', 'repeat', 'fraction', 'representation', 'comparison',
    'acceptance_scope', 'research_status', 'gate_status', 'scope_applies_to_configuration',
    'candidate', 'control'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def row_key(payload):
    return ' / '.join((payload['case_id'], str(payload['process_res']), 'rep-00', 'baseline',
        format(payload['fraction'], '.4f'), payload['representation'], payload['comparison']))


def _text(value, label):
    require(isinstance(value, str) and 0 < len(value) <= 512, 'Invalid ' + label)


def _sha(value, label):
    require(isinstance(value, str) and len(value) == 64
        and all(c in '0123456789abcdef' for c in value), 'Invalid ' + label)


def validate(payload):
    require(isinstance(payload, dict) and set(payload) == FIELDS, 'Exact acceptance review fields required')
    require(payload['schema'] == SCHEMA and payload['run_id'] == RUN_ID, 'Unsupported acceptance source')
    for key in ('row_key', 'control_label', 'coordinate_space', 'case_id', 'representation', 'comparison',
                'acceptance_scope', 'research_status', 'gate_status'):
        _text(payload[key], key)
    for key in ('source_normal_sha256', 'source_decision_sha256', 'source_evaluation_sha256'):
        _sha(payload[key], key)
    require(payload['case_id'] in CASES and type(payload['process_res']) is int
        and payload['process_res'] in RESOLUTIONS and type(payload['repeat']) is int and payload['repeat'] == 0,
        'Only fixed acceptance cases, resolutions and repeat zero are displayable')
    require(type(payload['fraction']) in (int, float) and math.isfinite(payload['fraction'])
        and payload['fraction'] in FRACTIONS, 'Fixed reading scale required')
    require((payload['representation'], payload['comparison']) in PAIRS, 'Unplanned comparison')
    require(payload['row_key'] == row_key(payload)
        and payload['control_label'] == CONTROL_LABELS[payload['comparison']], 'Display row identity differs')
    require(payload['coordinate_space'] == COORDINATE_SPACE
        and payload['acceptance_scope'] == ACCEPTANCE_SCOPE and payload['research_status'] == RESEARCH_STATUS,
        'Explicit limited synthetic scope required')
    applies = payload['process_res'] == 504
    require(type(payload['scope_applies_to_configuration']) is bool
        and payload['scope_applies_to_configuration'] == applies, '504 scope cannot be applied to 756')
    require(payload['gate_status'] == ('PASSED_FIXED_BATCH' if applies else 'FAILED_FIXED_BATCH'),
        'Batch status differs from this frozen acceptance')
    for role in ('candidate', 'control'):
        item = payload[role]
        require(isinstance(item, dict) and set(item) == {'state', 'segments', 'geometry_sha256'},
            'Exact geometry record required')
        _text(item['state'], role + ' state')
        _sha(item['geometry_sha256'], role + ' geometry SHA256')
        segments = item['segments']
        require(isinstance(segments, list) and len(segments) <= MAX_SEGMENTS, 'Segment budget exceeded')
        for segment in segments:
            require(isinstance(segment, list) and len(segment) == 2, 'Expected segment pair')
            for point in segment:
                require(isinstance(point, list) and len(point) == 3, 'Expected XYZ point')
                require(all(type(x) in (int, float) and math.isfinite(x) and abs(x) <= 1e8 for x in point),
                    'Invalid finite coordinate')
            require(segment[0] != segment[1], 'Zero-length segment')
        require(item['geometry_sha256'] == digest(segments), 'Geometry checksum differs')
    return payload


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON field')
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError('Nonfinite JSON constant: ' + value)


def load(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, 'Acceptance review exceeds 8 MiB')
    try:
        payload = json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('Invalid acceptance review JSON') from exc
    return validate(payload), hashlib.sha256(raw).hexdigest()
