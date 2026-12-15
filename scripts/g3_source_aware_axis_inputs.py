"""Restore one sealed 504/rep0 refiner input; never use its saved final graph.

The normal carrier contains final outputs. They are discarded immediately after
JSON decoding; only the allowlisted pre-refinement fields survive projection.
No model, chain search, regrouping, expansion or geometry fitting occurs here.
"""

import copy
import hashlib
import io
import json
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/src'))

import numpy as np  # noqa: E402
from creator_eval import rgb_candidate_readout, rgb_chain_support, unified_seed_axis  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402

SOURCE_RUN_ID = 'g2-limited-synthetic-acceptance-20261110-001'
RUN = ROOT / '.runtime/experiments' / SOURCE_RUN_ID
PLAN_SHA = '0fc47d3660c1f634fc3895d846a55aada4401c693fdbace72578e6fb5bd2cc2a'
NORMAL_SHA = 'fcd4445442f5cd2c24cd597fd2ff324f896d02b9d0ae1dc5d26d27a457a7dcde'
MANIFEST_SHA = '21a052b906496b8e203c187369ca2d403e143a3aacd0d61631f582a69e842964'
CASES = ('coatstand01', 'plantstand01')
ARMS = ('base', 'baseline', 'cylinder_support', 'depth_tls_single_span',
    'depth_ransac_single_span', 'baseline_boundary')
SCALES = (.0025, .005)
FIELDS = ('cohort', 'case_id', 'process_res', 'repeat', 'variant', 'fraction', 'error', 'gt_read',
    'base_snapshot_id', 'context_sha256', 'native_state', 'native_segments', 'seed_recovery',
    'pre_unified_graph', 'quantized_graph_sha256', 'pre_admission_graph', 'pre_admission_sha256',
    'unified_route', 'unified_input_binding')
CORE_SOURCES = ('unified_seed_axis.py', 'live_seed_axis.py', 'rejected_seed_axis.py',
    'rgb_quantized_band_admission.py', 'finite_mark_witness.py', 'rod_fixture_finite.py',
    'rgb_chain_support.py', 'rgb_candidate_readout.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def safe_path(name, folder):
    require(isinstance(name, str) and '\\' not in name and ':' not in name
        and not PurePosixPath(name).is_absolute()
        and all(part not in ('', '.', '..') for part in name.split('/')), 'Invalid saved-input path')
    path = ROOT.joinpath(*PurePosixPath(name).parts).resolve()
    require(path.is_relative_to(folder.resolve()) and path.name != 'native-flow.json', 'Saved input escaped its case')
    return path


def checked_bytes(path, expected, hashes, size=None):
    data = Path(path).read_bytes()
    value = hashlib.sha256(data).hexdigest()
    require(value == expected and (size is None or len(data) == size), 'Saved input changed: ' + str(path))
    hashes[relative(path)] = value
    return data


def project_normal(document):
    """Do not retain the final graph, scoring fields, or full original rows."""
    rows = {track: [{key: row[key] for key in FIELDS} for row in document[field]]
        for track, field in (('strategy', 'rows'), ('parent', 'parent_rows'))}
    workers = [{key: worker[key] for key in ('process_res', 'repeat', 'case_id', 'case_path',
        'success', 'artifact_bindings_verified', 'exit_code', 'timed_out', 'process_tree_drained',
        'output_binding_sha256', 'completion_sha256')} for worker in document['workers']]
    return dict(run_id=document['run_id'], plan_sha256=document['plan_sha256'], gt_read=document['gt_read'],
        **{key: document[key] for key in ('execution_complete', 'all_workers_complete', 'evaluation_allowed')},
        rows=rows, workers=workers)


def restore_context(source, saved, intrinsics, extrinsics, base_manifest):
    """Restore array representations of frozen RGB membership; no pair search."""
    frames, association, binding = source['frames'], saved['association'], saved['source_binding']
    require(saved['gt_read'] is False and source['gt_read_during_inference'] is False
        and canonical_hash(association) == saved['sha256'] == binding['context_sha256']
        and canonical_hash(frames) == association['evidence_sha256'] == binding['evidence_sha256'],
        'Saved RGB/context identity differs')
    metadata = base_manifest['metadata']['frames']
    sizes = [frame['prediction_size_wh'] for frame in metadata]
    require(len(frames) == len(metadata) == 5 and all(size == sizes[0] for size in sizes)
        and [frame['frame_id'] for frame in metadata] == [frame['view_id'] for frame in frames]
        and all(frame['size_wh'] == frames[0]['size_wh'] for frame in frames), 'Original frame geometry differs')
    require(intrinsics.dtype == extrinsics.dtype == np.dtype('float32')
        and intrinsics.shape == (5, 3, 3) and extrinsics.shape == (5, 3, 4)
        and np.isfinite(intrinsics).all() and np.isfinite(extrinsics).all(), 'Exact exported cameras required')
    scale = np.asarray(sizes[0], float) / np.asarray(frames[0]['size_wh'], float)
    lifted = np.diag([*(1 / scale), 1.]) @ intrinsics.astype(float)
    lifted[:, :2, 2] -= .5
    cameras = copy.deepcopy(source['cameras'])
    require(len(cameras) == 5, 'Five exported cameras required')
    for camera, calibration, extrinsic in zip(cameras, lifted, extrinsics.astype(float)):
        camera.update(K_index=calibration.tolist(), world_to_camera_cv=extrinsic.tolist(),
            camera_source='exact_conditioned_prediction_export_lifted_to_original_RGB')
    require(canonical_hash(cameras) == association['cameras_sha256'] == binding['cameras_sha256'],
        'Restored exported cameras differ')
    views, members = rgb_candidate_readout.support_views(frames, cameras), []
    for frame, view in zip(frames, views):
        require(canonical_hash(frame['observations']) == frame['observation_sha256']
            and canonical_hash(frame['pool']) == frame['pool_sha256'], 'Original RGB pool changed')
        if not association['fallback_to_raw_union']:
            lines = np.asarray([item['line'] for item in frame['pool']['candidates']], float).reshape(-1, 3)
            norms = np.linalg.norm(lines[:, :2], axis=1)
            require(np.isfinite(lines).all() and np.all(norms > 1e-12), 'Invalid frozen image lines')
            members.append(rgb_chain_support._row_members(frame, lines / norms[:, None], view,
                association['policy']['row_inlier_distance_px']))
    return dict(views=views, row_members=members, association=association, sha256=saved['sha256'], raw_frames=frames)


class SavedInputs:
    """Pinned normal projection; used case receipts/arrays are reread per restore."""

    def __init__(self, resolution=504, repeat=0):
        require(type(resolution) is int and resolution == 504 and type(repeat) is int and repeat == 0,
            'This delivery adapter supports only default 504 repeat zero')
        self.resolution, self.repeat, self._hashes = resolution, repeat, {}
        plan = json.loads(checked_bytes(RUN / 'plan.json', PLAN_SHA, self._hashes))
        manifest = json.loads(checked_bytes(RUN / 'manifest.json', MANIFEST_SHA, self._hashes))
        # Projection is the immediate consumer of the decoded normal carrier.
        normal = project_normal(json.loads(checked_bytes(RUN / 'normal.json', NORMAL_SHA, self._hashes)))
        require(plan['run_id'] == normal['run_id'] == SOURCE_RUN_ID
            and manifest['state'] == 'normal_complete' and manifest['normal_sha256'] == NORMAL_SHA
            and manifest['plan_sha256'] == normal['plan_sha256'] == PLAN_SHA and normal['gt_read'] is False
            and all(value[key] is True for value in (normal, manifest)
                for key in ('execution_complete', 'all_workers_complete', 'evaluation_allowed')),
            'Complete pinned source normal required')
        frozen_core = {key: value for key, value in plan['source_hashes'].items()
            if key.startswith('experiments/src/creator_eval/') and key.endswith('.py')}
        require(all('experiments/src/creator_eval/' + name in frozen_core for name in CORE_SOURCES),
            'Frozen method and context source inventory required')
        # Include transitive child fitters, not only the dispatch entry points.
        for key, expected in frozen_core.items():
            checked_bytes(ROOT / key, expected, self._hashes)
        self._frozen_core_count = len(frozen_core)
        self._rows, self._workers = {}, {}
        for track, rows in normal['rows'].items():
            require(len(rows) == 72, 'Complete source track required')
            for row in rows:
                if (row['process_res'], row['repeat']) == (resolution, repeat):
                    key = (row['case_id'], track, row['variant'], row['fraction'])
                    require(key not in self._rows and row['error'] is None and row['gt_read'] is False
                        and row['native_state'] == 'complete' and row['cohort'] == 'unseen_synthetic', 'Invalid source row')
                    self._rows[key] = row
        expected = {(case, track, arm, scale) for case in CASES for track in ('parent', 'strategy')
            for arm in ARMS for scale in SCALES}
        require(set(self._rows) == expected, 'All 48 default slots required')
        for worker in normal['workers']:
            if (worker['process_res'], worker['repeat']) == (resolution, repeat):
                require(worker['case_id'] not in self._workers and worker['success'] is True
                    and worker['artifact_bindings_verified'] is True and worker['exit_code'] == 0
                    and worker['timed_out'] is False and worker['process_tree_drained'] is True,
                    'Successfully completed source worker required')
                self._workers[worker['case_id']] = worker
        require(set(self._workers) == set(CASES), 'Both completed default workers required')

    def inventory(self):
        return [dict(case_id=case, track=track, variant=arm, fraction=scale,
            route=self._rows[(case, track, arm, scale)]['unified_route'])
            for case, track, arm, scale in sorted(self._rows)]

    def restore(self, case_id, *, track='strategy', variant='baseline', fraction=.0025):
        require(type(fraction) in (int, float) and (case_id, track, variant, fraction) in self._rows,
            'Unknown default saved-input row')
        row = copy.deepcopy(self._rows[(case_id, track, variant, fraction)])
        graph, pre = row['pre_unified_graph'], row['pre_admission_graph']
        require(canonical_hash(graph) == row['quantized_graph_sha256']
            and canonical_hash(pre) == row['pre_admission_sha256'], 'Saved input graph changed')
        branch = unified_seed_axis.route(graph, pre)
        require(branch == row['unified_route'], 'Saved branch differs')
        worker, hashes = self._workers[case_id], dict(self._hashes)
        folder = RUN / '504/rep-00/cases' / case_id
        require(worker['case_path'] == relative(folder), 'Worker identity/path differs')
        completed = json.loads(checked_bytes(folder / 'completed.json', worker['completion_sha256'], hashes))
        binding = json.loads(checked_bytes(folder / 'output-binding.json', worker['output_binding_sha256'], hashes))
        require(completed['complete_execution'] is True and completed['failed_rows'] == 0
            and completed['output_binding_sha256'] == worker['output_binding_sha256']
            and completed['plan_sha256'] == PLAN_SHA, 'Source completion differs')

        def read_case(name):
            path = safe_path(name, folder)
            record = binding['files'][relative(path)]
            return checked_bytes(path, record['sha256'], hashes, record['bytes'])

        seeds = actual = local = None
        camera_receipt = None
        reference = row['seed_recovery']
        if branch == 'passthrough':
            require(reference is None, 'Passthrough cannot carry reconstruction arrays')
        else:
            require(isinstance(reference, dict), 'Original seed receipt required')
            receipt_raw = read_case(reference['receipt_path'])
            require(hashlib.sha256(receipt_raw).hexdigest() == reference['receipt_sha256'], 'Seed reference differs')
            receipt = json.loads(receipt_raw)
            saved = json.loads(read_case(relative(folder / 'context.json')))
            source = json.loads(read_case(relative(folder / 'rgb.json')))
            base = json.loads(read_case(relative(folder / 'bundle/base/manifest.json')))
            require(receipt['source_binding'] == saved['source_binding'] and receipt['gt_read'] is False
                and receipt['verified_actual_count_and_hash'] is True
                and receipt['scope_sha256'] == reference['scope_sha256'] == canonical_hash(receipt['scope'])
                and row['context_sha256'] == saved['sha256']
                and row['base_snapshot_id'] == base['content_id'] == saved['source_binding']['base_snapshot_id'],
                'Seed/context/base scope differs')
            prediction = folder / 'depth/prediction.npz'
            prediction_record = binding['files'][relative(prediction)]
            require(prediction.stat().st_size == prediction_record['bytes']
                and base['metadata']['source_prediction_sha256'] == prediction_record['sha256'],
                'Camera archive/base declaration differs')
            with np.load(prediction, allow_pickle=False) as archive:
                intrinsics, extrinsics = archive['intrinsics'], archive['extrinsics']
            require(prediction.stat().st_size == prediction_record['bytes'], 'Camera archive size changed')
            context = restore_context(source, saved, intrinsics, extrinsics, base)
            camera_receipt = dict(path=relative(prediction), sealed_file_sha256=prediction_record['sha256'],
                bytes=prediction_record['bytes'], full_file_sha256_reverified=False,
                read_members=['intrinsics', 'extrinsics'], depth_conf_images_read=False,
                member_content_sha256=dict(intrinsics=canonical_hash(intrinsics), extrinsics=canonical_hash(extrinsics)),
                restored_cameras_sha256=saved['source_binding']['cameras_sha256'])
            require(set(receipt['artifacts']) == {'seed-points', 'actual-points', 'packed-seed-mask'}, 'Exact saved array inventory required')
            arrays = {}
            for name, artifact in receipt['artifacts'].items():
                raw = read_case(artifact['path'])
                require(hashlib.sha256(raw).hexdigest() == artifact['file_sha256'], 'Seed array reference differs')
                arrays[name] = np.load(io.BytesIO(raw), allow_pickle=False)
            seeds, actual, packed = [arrays[name] for name in ('seed-points', 'actual-points', 'packed-seed-mask')]
            for name, array, count in (('seed_points', seeds, 'seed_count'), ('actual_points', actual, 'actual_point_count')):
                require(array.dtype == np.dtype('float64') and array.shape == (receipt[count], 3)
                    and np.isfinite(array).all() and canonical_hash(array) == receipt[name + '_sha256'], 'Saved points differ')
            scope, selected = receipt['scope'], (pre if branch == 'rejected_seed' else graph)['selected_readout']
            require(packed.dtype == np.dtype('uint8') and packed.shape == ((scope['unique_input_count'] + 7) // 8,)
                and hashlib.sha256(packed.tobytes()).hexdigest() == scope['support_set_sha256'] == receipt['support_set_sha256']
                and int(np.unpackbits(packed, bitorder='little', count=scope['unique_input_count']).sum()) == len(seeds),
                'Saved seed membership differs')
            expected_scope = dict(cohort=row['cohort'], case_id=case_id, process_res=504,
                base_snapshot_id=row['base_snapshot_id'], base_path=saved['source_binding']['base_path'],
                context_sha256=saved['sha256'], context_path=relative(folder / 'context.json'),
                derived_frames_sha256=saved['source_binding']['evidence_sha256'],
                native_segments_sha256=canonical_hash(row['native_segments']), voxel_size_m=graph['voxel_size'],
                origin=[0., 0., 0.], selected_candidate=(pre if branch == 'rejected_seed' else graph)['selected_candidate'],
                support_set_sha256=selected['support_set_sha256'], actual_points_sha256=selected['actual_points_sha256'],
                actual_point_count=selected['actual_point_count'], unique_input_count=graph['unique_count'],
                full_curve_sample_count=graph['full_curve_sample_count'], supported_curve_sample_count=graph['supported_curve_sample_count'])
            require(scope == expected_scope and all(reference[key] == receipt[key] for key in
                ('seed_count', 'actual_point_count', 'seed_points_sha256', 'actual_points_sha256', 'support_set_sha256')),
                'Seed reference detached from selected input')
            assignments = receipt['selected_assignments']
            require(canonical_hash(assignments) == receipt['selected_assignments_sha256'], 'Original assignments changed')
            local = dict(context, association=dict(context['association'], assignments=assignments, chain_count=len(assignments)))
        restored = unified_seed_axis.input_binding(graph, pre, seeds, actual, local)
        require(restored == row['unified_input_binding'] and restored['route'] == branch,
            'Complete original refiner input binding differs')
        provenance = dict(source_run_id=SOURCE_RUN_ID, source_normal_sha256=NORMAL_SHA, source_plan_sha256=PLAN_SHA,
            source_manifest_sha256=MANIFEST_SHA, track=track, row_identity=[504, 0, case_id, variant, fraction],
            projected_input_row_sha256=canonical_hash(row), original_input_binding=restored,
            actual_reverified_file_sha256=hashes, camera_archive=camera_receipt,
            frozen_core_source_count=self._frozen_core_count,
            source_normal_carrier_contains_final_graph=True, final_graph_discarded_immediately_after_decode=True,
            final_graph_used_as_input=False, native_flow_reads=0, gt_evaluation_decision_reads=0,
            new_model_search_fit_calls=0, arrays_restored=branch != 'passthrough',
            restoration_scope='Saved pre-unified/pre-admission graphs and exact saved points, assignments and RGB/camera array representations; no base cloud, depth, search or final candidate input',
            context_restorer='New g3_source_aware_axis_inputs adapter; existing frozen support_views/_row_members only')
        return dict(graph=graph, pre_admission_graph=pre, seeds=seeds, actual=actual, context=local,
            binding=restored, route=branch, source_receipt=provenance)
