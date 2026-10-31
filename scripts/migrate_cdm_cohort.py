"""Hash-pinned, phased NAS migration. Default verify is read-only; no recursive delete.

Run on Spark with a reviewed private plan. Apply only after stopping the old
candidate; delete only after an independently produced validation evidence bundle.
Historical experiment files are never rewritten. No data bytes are copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import uuid


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def path_at(root, relative):
    value = PurePosixPath(relative)
    if value.is_absolute() or '..' in value.parts or str(value) != relative:
        raise ValueError('unsafe_relative_path')
    path = root / relative
    for item in [root, *path.parents, path]:
        if item.is_symlink():
            raise ValueError('symlink_forbidden')
    return path


def inventory(root):
    found = set()
    if not root.exists():
        return found
    for base, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            if (Path(base) / name).is_symlink():
                raise ValueError('symlink_forbidden')
        found.update(str((Path(base) / name).relative_to(root)) for name in names)
    return found


def verify(plan, root):
    old = path_at(root, plan['old_root'])
    canonical = path_at(root, plan['canonical_root'])
    if old == canonical or old in canonical.parents or canonical in old.parents:
        raise ValueError('overlapping_roots')
    expected_sources = set()
    planned_destinations = {}
    for op in plan['operations']:
        if op['destination'] in planned_destinations and planned_destinations[op['destination']] != op['sha256']:
            raise ValueError('conflicting_destination_hashes')
        planned_destinations[op['destination']] = op['sha256']
    for op in plan['operations']:
        source, destination = path_at(root, op['source']), path_at(root, op['destination'])
        if old not in source.parents or canonical not in destination.parents:
            raise ValueError('out_of_scope_operation')
        if '/inputs/' in op['destination'] and not destination.exists():
            raise ValueError('new_input_file_forbidden')
        expected_sources.add(str(source.relative_to(old)))
        for path in [source, destination]:
            if path.exists() and (not path.is_file() or digest(path) != op['sha256']):
                raise ValueError('file_hash_drift')
        if not source.exists() and not destination.exists():
            raise ValueError('missing_source_and_destination')
        if source.exists() and source.stat().st_dev != canonical.stat().st_dev:
            raise ValueError('cross_filesystem_move_forbidden')
    if inventory(old) - expected_sources:
        raise ValueError('untracked_old_files')
    for name, expected in plan['protected_files'].items():
        if digest(path_at(root, name)) != expected:
            raise ValueError('protected_input_or_lock_drift')
    for item in plan['metadata']:
        path = path_at(root, item['path'])
        if canonical not in path.parents or '/inputs/' in item['path'] or item['path'] in planned_destinations:
            raise ValueError('metadata_scope_invalid')
        if hashlib.sha256(item['content_utf8'].encode()).hexdigest() != item['sha256']:
            raise ValueError('generated_metadata_drift')
        if path.exists() and digest(path) not in {item.get('old_sha256'), item['sha256']}:
            raise ValueError('metadata_source_drift')
        if item.get('backup'):
            backup = path_at(root, item['backup'])
            if canonical not in backup.parents:
                raise ValueError('backup_scope_invalid')
            if backup.exists() and digest(backup) != item['old_sha256']:
                raise ValueError('metadata_backup_drift')
    return {'status': 'verified', 'old_files_present': len(inventory(old)),
            'mapped_files': len(plan['operations']), 'unique_destination_files': len(planned_destinations),
            'old_bytes': sum(op['bytes'] for op in plan['operations']), 'data_copy_bytes': 0,
            'metadata_writes': len(plan['metadata']), 'protected_files': len(plan['protected_files'])}


def require_old_candidate_stopped(plan):
    for identifier in plan.get('old_container_ids', []):
        result = subprocess.run(['docker', 'inspect', identifier], capture_output=True, text=True)
        if result.returncode:
            missing = {prefix + kind + ': ' + identifier.lower()
                       for prefix in ['error: ', 'error response from daemon: ']
                       for kind in ['no such object', 'no such container']}
            if result.stdout.strip() in {'', '[]'} and result.stderr.strip().lower() in missing:
                continue
            raise ValueError('candidate_state_unavailable')
        if any(item['State']['Running'] for item in json.loads(result.stdout)):
            raise ValueError('old_candidate_still_running')


def apply(plan, root):
    verify(plan, root)
    require_old_candidate_stopped(plan)
    for op in plan['operations']:
        source, destination = path_at(root, op['source']), path_at(root, op['destination'])
        if destination.exists():
            continue  # Byte-identical copies stay in old root until verified deletion.
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.rename(source, destination)
        if digest(destination) != op['sha256']:
            raise ValueError('post_move_hash_drift')
    for item in plan['metadata']:
        path = path_at(root, item['path'])
        if path.exists() and digest(path) == item['sha256']:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if item.get('old_sha256'):
            backup = path_at(root, item['backup'])
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                os.rename(path, backup)
        temporary = path.with_name('.ama-migration-' + uuid.uuid4().hex + '.tmp')
        with temporary.open('x', encoding='utf-8') as handle:
            handle.write(item['content_utf8'])
        temporary.chmod(0o644)
        os.replace(temporary, path)
    result = verify(plan, root)
    for op in plan['operations']:
        if digest(path_at(root, op['destination'])) != op['sha256']:
            raise ValueError('destination_verification_failed')
    for item in plan['metadata']:
        if digest(path_at(root, item['path'])) != item['sha256']:
            raise ValueError('metadata_verification_failed')
    return {**result, 'status': 'applied_old_root_retained'}


def delete_verified_old_root(plan, root, evidence, plan_sha256):
    verify(plan, root)
    require_old_candidate_stopped(plan)
    required = ['locks_unchanged', 'new_candidate_same_image_data', 'standard_replay_equal',
                'canonical_preflight_ready', 'original_predictions_unchanged', 'no_active_experiments']
    if evidence.get('plan_sha256') != plan_sha256 or not all(evidence.get(k) is True for k in required):
        raise ValueError('independent_validation_required')
    reports = evidence.get('reports', {})
    if not reports or any(digest(Path(path)) != expected for path, expected in reports.items()):
        raise ValueError('validation_report_hash_drift')
    for op in plan['operations']:
        if digest(path_at(root, op['destination'])) != op['sha256']:
            raise ValueError('destination_verification_failed')
    for item in plan['metadata']:
        if digest(path_at(root, item['path'])) != item['sha256']:
            raise ValueError('metadata_verification_failed')
    old = path_at(root, plan['old_root'])
    # Only manifest-listed, hash-verified remaining duplicates are removed.
    for op in plan['operations']:
        source = path_at(root, op['source'])
        if source.exists():
            source.unlink()
    if old.exists():
        for base, dirs, names in os.walk(old, topdown=False, followlinks=False):
            if names:
                raise ValueError('unexpected_file_before_directory_removal')
            Path(base).rmdir()
    return {'status': 'old_root_deleted', 'data_copy_bytes': 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--nas-root', required=True, type=Path)
    parser.add_argument('--phase', choices=['verify', 'apply', 'delete'], default='verify')
    parser.add_argument('--expected-plan-sha256')
    parser.add_argument('--verification-evidence', type=Path)
    args = parser.parse_args(argv)
    plan_hash = digest(args.plan)
    plan = json.loads(args.plan.read_text())
    if plan.get('schema') != 'ama-cdm-cohort-migration-plan-v1':
        raise ValueError('plan_schema_invalid')
    if args.phase != 'verify':
        if sys.platform != 'linux' or str(args.nas_root) != '/mnt/nas/data':
            raise ValueError('writes_require_spark_nas_mount')
        if args.expected_plan_sha256 != plan_hash:
            raise ValueError('explicit_reviewed_plan_hash_required')
    if args.phase == 'verify':
        result = verify(plan, args.nas_root)
    elif args.phase == 'apply':
        result = apply(plan, args.nas_root)
    else:
        if args.verification_evidence is None:
            raise ValueError('independent_validation_required')
        result = delete_verified_old_root(plan, args.nas_root,
            json.loads(args.verification_evidence.read_text()), plan_hash)
    print(json.dumps({**result, 'plan_sha256': plan_hash}))


if __name__ == '__main__':
    main()
