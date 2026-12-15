"""Package sealed G2 evidence without scoring or rereading large intermediates."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'g2-limited-synthetic-acceptance-20261110-001'
RUN = f'.runtime/experiments/{RUN_ID}'
SCENE = 'g2-novel-objects-scenes-v1-20261110'
PRODUCER = f'.runtime/experiments/{SCENE}'
METHOD = '.runtime/experiments/g2-limited-synthetic-method-20261110-001/method-freeze.json'
README = 'docs/experiments/2026-11-10-g2-limited-synthetic-package.md'
FLAGS = ('execution_complete', 'all_workers_complete', 'evaluation_allowed')
EXTERNAL_SUFFIXES = {'.npz', '.npy', '.ply', '.pcd', '.safetensors', '.pt', '.pth', '.bin'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def member_name(name):
    """Only canonical repository-relative names may become package members."""
    require(isinstance(name, str) and name and '\\' not in name and ':' not in name,
        'Invalid package member name')
    path = PurePosixPath(name)
    require(not path.is_absolute() and all(part not in ('', '.', '..') for part in name.split('/')),
        'Package member escapes its root')
    return path.as_posix()


def local(root, name):
    path = root.joinpath(*PurePosixPath(member_name(name)).parts)
    require(path.resolve().is_relative_to(root.resolve()), 'Resolved path escapes its root')
    return path


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def sha_format(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid SHA256')
    return value


def read(path, expected=None):
    payload = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(payload).hexdigest() == sha_format(expected), 'Receipt SHA differs: ' + str(path))
    return json.loads(payload)


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


class Inventory:
    def __init__(self):
        self.files = {}
        self.external = {}

    def add(self, name, *, expected=None, role='evidence'):
        name = member_name(name)
        path = local(ROOT, name)
        require(path.is_file(), 'Required package file missing: ' + name)
        record = dict(path=name, bytes=path.stat().st_size, sha256=sha256(path), role=role)
        require(expected is None or record['sha256'] == sha_format(expected), 'Frozen file changed: ' + name)
        if name in self.files:
            require(self.files[name]['sha256'] == record['sha256'], 'Conflicting package member: ' + name)
        else:
            self.files[name] = record
        return record

    def omit(self, name, expected, size, basis):
        name = member_name(name)
        path = local(ROOT, name)
        require(path.is_file(), 'Declared external artifact missing: ' + name)
        observed = path.stat().st_size
        require(size is None or observed == size, 'External artifact size changed: ' + name)
        record = dict(path=name, bytes=observed, sha256=sha_format(expected), sha256_basis=basis,
            content_rehashed_by_packager=False,
            size_basis='packaging_stat_only' if size is None else 'sealed_receipt_and_packaging_stat',
            included=False)
        require(name not in self.external or self.external[name] == record, 'Conflicting external receipt')
        self.external[name] = record


def sealed_evidence(evaluation_sha):
    """No runner import: its verifier would rehash prediction/point-cloud arrays."""
    frozen = read(local(ROOT, RUN + '/frozen-manifest.json'))
    require(frozen['state'] == 'frozen', 'Frozen plan required')
    plan = read(local(ROOT, RUN + '/plan.json'), frozen['plan_sha256'])
    manifest = read(local(ROOT, RUN + '/manifest.json'))
    require(manifest['state'] == 'normal_complete' and all(manifest.get(k) is True for k in FLAGS),
        'Completed sealed normal required before packaging')
    normal = read(local(ROOT, RUN + '/normal.json'), manifest['normal_sha256'])
    require(plan['run_id'] == normal['run_id'] == RUN_ID and normal['gt_read'] is False
        and manifest['plan_sha256'] == normal['plan_sha256'] == frozen['plan_sha256']
        and all(normal.get(k) is True for k in FLAGS)
        and len(normal['rows']) == len(normal['parent_rows']) == 72
        and len(normal['workers']) == 6, 'Incomplete normal package inventory')
    evaluation = read(local(ROOT, RUN + '/evaluation.json'), evaluation_sha)
    require(evaluation['run_id'] == RUN_ID and evaluation['normal_sha256'] == manifest['normal_sha256']
        and evaluation['plan_sha256'] == frozen['plan_sha256'] and evaluation['gt_read'] is True
        and evaluation['total_rows'] == 144 and evaluation['applicable_scoring_slots'] == 264
        and len(evaluation['rows']) == len(evaluation['parent_rows']) == 72,
        'Complete externally sealed evaluation required before truth packaging')
    require(evaluation['repeatability_path'] == 'repeatability-504.json', 'Unexpected repeatability member')
    repeatability = read(local(ROOT, RUN + '/repeatability-504.json'), evaluation['repeatability_sha256'])
    require(repeatability['inventory_complete'] and repeatability['execution_successful'],
        'Complete repeatability execution inventory required')
    return plan, normal, manifest, evaluation


def collect(plan, normal, manifest, evaluation, evaluation_sha, conclusions):
    inventory = Inventory()
    for name, expected in plan['source_hashes'].items():
        inventory.add(RUN + '/source_snapshot/' + member_name(name), expected=expected, role='frozen_method_source')
    for name, expected in plan['direct_hashes'].items():
        require(Path(name).suffix not in EXTERNAL_SUFFIXES, 'A large binary entered normal input copying')
        inventory.add(name, expected=expected, role='frozen_normal_input')
    inventory.add(METHOD, expected=plan['method_freeze_sha256'], role='method_preseal')
    inventory.add(plan['config']['protocol_path'], role='protocol')
    required = ('plan.json', 'frozen-manifest.json', 'frozen-config.json', 'environment.json', 'manifest.json',
        'normal.json', 'normal-started.json', 'normal-timing.json', 'evaluation-started.json',
        'evaluation.json', 'repeatability-504.json')
    for name in required:
        expected = {'plan.json': manifest['plan_sha256'], 'normal.json': manifest['normal_sha256'],
            'evaluation.json': evaluation_sha, 'repeatability-504.json': evaluation['repeatability_sha256']}.get(name)
        inventory.add(RUN + '/' + name, expected=expected)
    for worker in normal['workers']:
        require(worker['success'] and worker['artifact_bindings_verified'] and worker['exit_code'] == 0
            and not worker['timed_out'] and worker['process_tree_drained'], 'Incomplete worker')
        folder = f"{RUN}/{worker['process_res']}/rep-{worker['repeat']:02d}/cases/{worker['case_id']}"
        require(worker['case_path'] == folder, 'Worker path differs from batch identity')
        bindings = ('completed.json', 'output-binding.json', 'repeatability-case.json', 'normal.json')
        fields = ('completion_sha256', 'output_binding_sha256', 'repeatability_case_sha256', 'normal_sha256')
        for name, field in zip(bindings, fields):
            inventory.add(folder + '/' + name, expected=worker[field], role='worker_receipt')
        binding = read(local(ROOT, folder + '/output-binding.json'), worker['output_binding_sha256'])
        for name, record in binding['files'].items():
            require(member_name(name).startswith(folder + '/'), 'Worker artifact outside its folder')
            if Path(name).suffix.lower() in EXTERNAL_SUFFIXES:
                inventory.omit(name, record['sha256'], record['bytes'], folder + '/output-binding.json')
            else:
                copied = inventory.add(name, expected=record['sha256'], role='worker_evidence')
                require(copied['bytes'] == record['bytes'], 'Worker file size differs')
        native = binding['native_flow']
        require(native['path'] == folder + '/native-flow.json', 'Unexpected native-flow path')
        inventory.omit(native['path'], native['sha256'], None, folder + '/output-binding.json:native_flow')
        inventory.add(f"{RUN}/{worker['process_res']}/rep-{worker['repeat']:02d}/normal.json")
    # Supervisor logs/ownership/capture receipts are small top-level run artifacts.
    for path in sorted(local(ROOT, RUN).iterdir()):
        if path.is_file() and (path.suffix == '.log' or path.name.endswith(('-capture.json', '-owner.json'))):
            inventory.add(path.relative_to(ROOT).as_posix(), role='supervision')
    for model in plan['local_model']['files']:
        if Path(model['path']).suffix.lower() in EXTERNAL_SUFFIXES:
            inventory.omit(model['path'], model['sha256'], model['bytes'], RUN + '/plan.json:local_model')
        else:
            inventory.add(model['path'], expected=model['sha256'], role='model_metadata')
    prepared_name = PRODUCER + '/prepared.json'
    require(prepared_name in plan['direct_hashes'], 'Producer receipt was not bound before normal')
    prepared = read(local(ROOT, prepared_name), plan['direct_hashes'][prepared_name])
    require(prepared['run_id'] == SCENE and prepared['state'] == 'prepared', 'Wrong producer receipt')
    for name, expected in prepared['source_sha256'].items():
        inventory.add(PRODUCER + '/source_snapshot/' + member_name(name), expected=expected, role='frozen_producer_source')
    for name, field in (('generation-freeze.json', 'generation_freeze_sha256'),
                        ('generation-checks.json', 'generation_checks_sha256')):
        inventory.add(PRODUCER + '/' + name, expected=prepared[field], role='producer_receipt')
    for path in sorted(local(ROOT, PRODUCER).iterdir()):
        if path.is_file() and path.suffix in ('.json', '.log'):
            inventory.add(path.relative_to(ROOT).as_posix(), role='producer_receipt')
    input_name = member_name(prepared['input_manifest_path'])
    input_manifest = read(local(ROOT, input_name), prepared['input_sha256'])
    input_folder = str(PurePosixPath(input_name).parent)
    provenance = input_manifest['provenance']
    inventory.add(provenance['source_manifest_path'], expected=provenance['source_manifest_sha256'], role='input_provenance')
    for name, expected in input_manifest['fixture_artwork_sha256'].items():
        inventory.add(input_folder + '/' + member_name(name), expected=expected, role='fixture_artwork')
    # First truth content access occurs here, after all normal/evaluation seals above.
    for cohort, truth in plan['truths'].items():
        require(evaluation['truth_hashes'][cohort] == truth['sha256'] == prepared['truth_sha256']
            and truth['path'] == prepared['truth_manifest_path'], 'GT declaration differs from sealed evaluation')
        inventory.add(truth['path'], expected=truth['sha256'], role='evaluation_truth')
        truth_folder = str(PurePosixPath(member_name(truth['path'])).parent)
        hashes_name = truth_folder + '/artifact_hashes.json'
        inventory.add(hashes_name, expected=prepared['truth_artifacts_sha256'], role='truth_receipt')
        for name, expected in read(local(ROOT, hashes_name), prepared['truth_artifacts_sha256']).items():
            inventory.add(truth_folder + '/' + member_name(name), expected=expected, role='evaluation_truth')
    for name in conclusions:
        inventory.add(name, role='final_conclusion_supplied_by_root')
    inventory.add(README, role='package_instructions')
    inventory.add(Path(__file__).resolve().relative_to(ROOT).as_posix(), role='post_run_packager')
    require(not (set(inventory.files) & set(inventory.external)), 'A file is both copied and external')
    return inventory


def copy_checked(source, target, record):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
            outgoing.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    require(size == record['bytes'] and digest.hexdigest() == record['sha256'], 'Member changed while copying')


def verify_package(output):
    output = output.resolve()
    completed = read(output / 'package-complete.json')
    manifest = read(output / 'package-manifest.json', completed['manifest_sha256'])
    files = manifest['files']
    names = [member_name(record['path']) for record in files]
    require(len(names) == len(set(names)) == completed['member_count'], 'Duplicate or missing package member')
    actual = {path.relative_to(output).as_posix() for path in output.rglob('*') if path.is_file()}
    require(actual == set(names) | {'package-manifest.json', 'package-complete.json'}, 'Package inventory differs')
    for record in files:
        path = local(output, record['path'])
        require(path.stat().st_size == record['bytes'] and sha256(path) == record['sha256'], 'Package member changed')
    require(sum(record['bytes'] for record in files) == completed['member_bytes'], 'Package byte count differs')
    return dict(package_integrity_verified=True, member_count=len(files), member_bytes=completed['member_bytes'],
        external_artifacts=len(manifest['external_artifacts']), algorithm_acceptance_decided_by_packager=False)


def build(output, evaluation_sha, conclusions):
    output = output.resolve()
    require(output.drive.lower() == ROOT.drive.lower() and not output.exists(), 'Use a new output directory on the project drive')
    require(conclusions and all(Path(name).suffix.lower() == '.md' for name in conclusions), 'Final conclusion Markdown path required')
    plan, normal, manifest, evaluation = sealed_evidence(sha_format(evaluation_sha))
    inventory = collect(plan, normal, manifest, evaluation, evaluation_sha, conclusions)
    output.mkdir(parents=True, exist_ok=False)
    try:
        files = [inventory.files[name] for name in sorted(inventory.files)]
        for record in files:
            copy_checked(local(ROOT, record['path']), local(output, record['path']), record)
        package = dict(schema='g2-limited-synthetic-evidence-package-1', run_id=RUN_ID,
            source_workspace=str(ROOT), created_at=datetime.now(timezone.utc).isoformat(),
            plan_sha256=manifest['plan_sha256'], normal_sha256=manifest['normal_sha256'],
            evaluation_sha256=evaluation_sha, conclusion_paths=conclusions, files=files,
            external_artifacts=[inventory.external[name] for name in sorted(inventory.external)],
            scope='Two synthetic held-out assets; evidence package, not full intermediate-data or installed-runtime distribution',
            synthetic_heldout=True, independent_capture=False, algorithm_acceptance_decided_by_packager=False,
            scoring_or_model_calls=0, external_content_rehashed=False,
            exclusion_policy='Model weights and worker array/point-cloud/native-flow payloads use existing SHA receipts and stat sizes')
        write(output / 'package-manifest.json', package)
        write(output / 'package-complete.json', dict(manifest_sha256=sha256(output / 'package-manifest.json'),
            member_count=len(files), member_bytes=sum(record['bytes'] for record in files),
            algorithm_acceptance_decided_by_packager=False))
        return verify_package(output)
    except Exception as exc:
        write(output / 'package-failed.json', dict(error=repr(exc), partial_package_preserved=True))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('build', 'verify'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluation-sha256')
    parser.add_argument('--conclusion', nargs='+', help='Final root-supplied repository-relative Markdown paths')
    args = parser.parse_args()
    result = (build(args.output, args.evaluation_sha256, args.conclusion) if args.stage == 'build'
        else verify_package(args.output))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
