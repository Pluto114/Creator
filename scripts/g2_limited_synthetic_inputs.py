"""Method-only loader for the predeclared two unseen synthetic objects."""
import copy
import importlib.metadata
import json
from pathlib import Path

import g2_dual_family_plan as original
import run_g1_object_rgb as rgb

ROOT = Path(__file__).resolve().parents[1]
SCENE_ID = 'g2-novel-objects-scenes-v1-20261110'
CASES = ('coatstand01', 'plantstand01')
METHOD = ROOT/'.runtime/experiments/g2-limited-synthetic-method-20261110-001/method-freeze.json'
METHOD_SHA = '56ba529335428533862cb674e35fa73d43c410f86f54582bd9c19b0c18a5bdc8'
MANIFEST = ROOT/'data/inputs'/SCENE_ID/'manifest.json'
MARKS = ROOT/'data/inputs'/SCENE_ID/'visual-marks.json'
RECEIPT = ROOT/'.runtime/experiments'/SCENE_ID/'prepared.json'
VIEW_IDS = [f'view_{i:02d}' for i in range(5)]
require = original.require


def prepare_inputs():
    """Load only allowed RGB/CAD/marks and truth identity, never truth content."""
    hashes = {}

    def bind(path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), 'Input must be within project')
        name, value = path.relative_to(ROOT).as_posix(), rgb.digest(path)
        require(expected is None or value == expected, 'Input binding differs: '+name)
        hashes[name] = value
        return value

    bind(METHOD, METHOD_SHA)
    frozen = rgb.read(METHOD)
    for name, expected in frozen['source_hashes'].items():
        require(rgb.digest(ROOT/name) == expected, 'Predeclared method changed: '+name)
    method = frozen['method']
    require(rgb.canonical_hash(method) == frozen['method_sha256'] == original.METHOD_SHA256,
        'Original fixed narrow method required')
    rgb.narrow_method_policy(method)
    bind(RECEIPT)
    receipt = rgb.read(RECEIPT)
    require(receipt['run_id'] == SCENE_ID, 'Generation receipt identity differs')
    bind(MANIFEST, receipt['input_sha256'])
    manifest = rgb.read(MANIFEST)
    require(manifest['run_id'] == SCENE_ID and [c['case_id'] for c in manifest['cases']] == list(CASES),
        'Complete predeclared new-object inventory required')
    require(manifest['provenance']['method_freeze_sha256'] == METHOD_SHA
        and manifest['provenance']['independent_capture'] is False,
        'Synthetic method-before-data lineage required')
    declared_cad = manifest['declared_cad']
    bind(ROOT/declared_cad['path'], declared_cad['sha256'])
    cad = rgb.read(ROOT/declared_cad['path'])
    rgb.validate_cad(cad)
    require(cad == frozen['cad'] and declared_cad['sha256'] == original.CAD_SHA256,
        'Same public calibration fixture CAD required')
    bind(MARKS)
    marked = rgb.read(MARKS)
    require(marked['scene_run_id'] == SCENE_ID and marked['method_freeze_sha256'] == METHOD_SHA
        and marked['source'] == 'assistant_visual_annotation_input_RGB_only'
        and marked['gt_used'] is False and marked['method_outputs_seen'] is False
        and [c['case_id'] for c in marked['cases']] == list(CASES), 'Pre-inference RGB-only marks required')
    anchors, cases = {}, []
    for source_case, marks in zip(manifest['cases'], marked['cases']):
        require(set(source_case) == {'case_id', 'target_request', 'frames'}, 'Unexpected target data in method case')
        require([f['view_id'] for f in source_case['frames']] == VIEW_IDS, 'Five ordered frames required')
        frames = []
        for source_frame in source_case['frames']:
            require(set(source_frame) == {'view_id', 'rgb', 'rgb_sha256', 'size_wh'}
                and source_frame['size_wh'] == [640, 480], 'Only original RGB frame metadata permitted')
            bind(ROOT/source_frame['rgb'], source_frame['rgb_sha256'])
            frames.append(dict(copy.deepcopy(source_frame), guide_xyxy=[[319.5, 20], [319.5, 459]],
                guide_source='fixed_screen_coordinates_independent_of_target_geometry'))
        views = {f['view_id']: f for f in frames}
        groups = {}
        for anchor in marks['anchors']:
            require(set(anchor) == {'view_id', 'xy', 'uncertainty_xy_px', 'rgb_sha256'}
                and anchor['view_id'] in views and anchor['rgb_sha256'] == views[anchor['view_id']]['rgb_sha256']
                and anchor['uncertainty_xy_px'] == [.5, .5] and len(anchor['xy']) == 2
                and 0 <= anchor['xy'][0] < 640 and 0 <= anchor['xy'][1] < 480,
                'Frozen visual mark detached from input RGB')
            groups.setdefault(anchor['view_id'], []).append(anchor)
        require(len(groups) == 2 and all(len(v) == 3 and len({a['xy'][1] for a in v}) == 3
            for v in groups.values()), 'Two views with three distinct mark rows required')
        anchors[source_case['case_id']] = copy.deepcopy(marks['anchors'])
        cases.append(dict(case_id=source_case['case_id'], frames=frames, cohort='unseen_synthetic',
            kind='unseen_synthetic', scene_run_id=SCENE_ID, target_request=source_case['target_request']))
    lock_path = ROOT/'configs/models.lock.json'
    bind(lock_path)
    for item in frozen['local_model']['files']:
        path = ROOT/item['path']
        require(path.is_file() and path.stat().st_size == item['bytes'], 'Pinned local model unavailable')
        if path.name != 'model.safetensors':
            bind(path, item['sha256'])
    distribution = importlib.metadata.distribution('depth-anything-3')
    installed = json.loads(distribution.read_text('direct_url.json') or '{}')
    require(installed.get('vcs_info', {}).get('commit_id') == frozen['local_model']['upstream_commit'],
        'Installed DA3 commit differs from predeclared method')
    truths = dict(unseen_synthetic=dict(scene_run_id=SCENE_ID,
        path=f'data/eval_gt/{SCENE_ID}/manifest.json', sha256=receipt['truth_sha256'],
        identity_source=RECEIPT.relative_to(ROOT).as_posix(), truth_read=False))
    return dict(cases=cases, cad=cad, method=method, method_sha256=frozen['method_sha256'],
        anchors=anchors, process_res=504, model='large', direct_hashes=hashes, truths=truths,
        original_case_ids=list(CASES), expected_frames=10, inherited_annotations=0, extra_annotations=12,
        source_policy='New frozen RGB/CAD and assistant RGB-only marks; no generator, target geometry, GT cameras or prior outputs.',
        local_model=frozen['local_model'], method_freeze_sha256=METHOD_SHA,
        gt_read=False, previous_outputs_used_as_reconstruction_inputs=False,
        synthetic_unseen_objects=True, independent_capture=False)
