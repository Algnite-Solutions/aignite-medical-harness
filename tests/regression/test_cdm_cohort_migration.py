from tests.support import REPO
"""Migration safety and byte preservation without NAS, Docker, or clinical data."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE = REPO / 'scripts/migrate_cdm_cohort.py'
spec = importlib.util.spec_from_file_location('cdm_cohort_migration', MODULE)
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / 'nas'
    old = 'processed/ama-regression-cohorts'
    canonical = 'processed/ama_benchmark/regression/mimic-cdm/sample'
    for name, value in [(old + '/cohort/a.txt', 'payload'), (old + '/cohort/b.txt', 'payload'),
                        (canonical + '/inputs/dataset.json', 'input'), (canonical + '/manifest.json', 'old')]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    checksum = migration.digest(root / old / 'cohort/a.txt')
    plan = {'schema': 'ama-cdm-cohort-migration-plan-v1', 'old_root': old, 'canonical_root': canonical,
        'old_container_ids': [], 'protected_files': {canonical + '/inputs/dataset.json': migration.digest(root / canonical / 'inputs/dataset.json')},
        'operations': [{'source': old + '/cohort/' + name, 'destination': canonical + '/tools/payload.txt',
                        'sha256': checksum, 'bytes': 7} for name in ['a.txt', 'b.txt']],
        'metadata': [{'path': canonical + '/manifest.json', 'backup': canonical + '/provenance/old-manifest.json',
                      'old_sha256': migration.digest(root / canonical / 'manifest.json'),
                      'content_utf8': 'new', 'sha256': __import__('hashlib').sha256(b'new').hexdigest()}]}
    return root, plan


def test_dry_run_writes_nothing(prepared):
    root, plan = prepared
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert migration.verify(plan, root)['data_copy_bytes'] == 0
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_apply_is_idempotent_and_preserves_inputs_old_metadata_and_duplicate(prepared):
    root, plan = prepared
    assert migration.apply(plan, root)['status'] == 'applied_old_root_retained'
    migration.apply(plan, root)
    canonical = root / plan['canonical_root']
    assert (canonical / 'inputs/dataset.json').read_text() == 'input'
    assert (canonical / 'tools/payload.txt').read_text() == 'payload'
    assert (canonical / 'manifest.json').read_text() == 'new'
    assert (canonical / 'provenance/old-manifest.json').read_text() == 'old'
    assert (root / plan['old_root'] / 'cohort/b.txt').exists()


def test_delete_requires_independent_validation_and_exact_report_hash(prepared, tmp_path):
    root, plan = prepared
    migration.apply(plan, root)
    with pytest.raises(ValueError, match='independent_validation_required'):
        migration.delete_verified_old_root(plan, root, {}, 'reviewed')
    report = tmp_path / 'validation.json'
    report.write_text('independently verified')
    evidence = {k: True for k in ['locks_unchanged', 'new_candidate_same_image_data', 'standard_replay_equal',
                                  'canonical_preflight_ready', 'original_predictions_unchanged', 'no_active_experiments']}
    evidence.update(plan_sha256='reviewed', reports={str(report): migration.digest(report)})
    report.write_text('changed')
    with pytest.raises(ValueError, match='validation_report_hash_drift'):
        migration.delete_verified_old_root(plan, root, evidence, 'reviewed')
    evidence['reports'][str(report)] = migration.digest(report)
    assert migration.delete_verified_old_root(plan, root, evidence, 'reviewed')['status'] == 'old_root_deleted'
    assert not (root / plan['old_root']).exists()
    assert (root / plan['canonical_root'] / 'tools/payload.txt').read_text() == 'payload'


def test_untracked_file_blocks_apply_and_delete(prepared):
    root, plan = prepared
    (root / plan['old_root'] / 'new-file.txt').write_text('unknown')
    with pytest.raises(ValueError, match='untracked_old_files'):
        migration.apply(plan, root)


def test_source_drift_and_conflicting_destinations_block_before_move(prepared):
    root, plan = prepared
    (root / plan['operations'][0]['source']).write_text('changed')
    with pytest.raises(ValueError, match='file_hash_drift'):
        migration.apply(plan, root)
    plan['operations'][1]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='conflicting_destination_hashes'):
        migration.verify(plan, root)


def test_symlinks_and_traversal_forbidden(prepared):
    root, plan = prepared
    with pytest.raises(ValueError, match='unsafe_relative_path'):
        migration.path_at(root, '../outside')
    (root / plan['old_root'] / 'link').symlink_to(root / plan['canonical_root'])
    with pytest.raises(ValueError, match='symlink_forbidden'):
        migration.verify(plan, root)


def test_writes_from_mac_or_other_mount_forbidden(prepared, tmp_path):
    root, plan = prepared
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='writes_require_spark_nas_mount'):
        migration.main(['--plan', str(path), '--nas-root', str(root), '--phase', 'apply',
                        '--expected-plan-sha256', migration.digest(path)])


@pytest.mark.parametrize('error', ['error: no such object: owned', 'Error: No such object: owned'])
def test_exact_removed_owned_candidate_is_stopped(monkeypatch, error):
    monkeypatch.setattr(migration.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=1, stderr=error, stdout='[]'))
    migration.require_old_candidate_stopped({'old_container_ids': ['owned']})


@pytest.mark.parametrize('error', ['Cannot connect to Docker daemon', 'error: no such object: another'])
def test_docker_state_errors_are_not_treated_as_stopped(monkeypatch, error):
    monkeypatch.setattr(migration.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=1, stderr=error, stdout='[]'))
    with pytest.raises(ValueError, match='candidate_state_unavailable'):
        migration.require_old_candidate_stopped({'old_container_ids': ['owned']})
