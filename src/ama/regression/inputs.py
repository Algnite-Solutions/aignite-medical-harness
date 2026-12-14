"""Input-only locks and explicit NAS artifact roots; no evaluator/tool IO."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field

from ..data import load_dataset, validate_visible_files
from .config import REGISTRY, SAMPLE_LOCKS, RegressionError, Strict

BASE_FILES = {'dataset.json', 'episodes.jsonl', 'instructions.txt'}
FORBIDDEN = {'targets.jsonl', 'eval.json', 'grading_prompts.yaml', 'judge-replies.json', 'provenance.jsonl', 'cases.jsonl',
             'lab_mapping.json', 'patients.jsonl', 'snapshot', 'evaluator', 'tool_data_files.json', 'scoring-lock.json'}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class InputLock(Strict):
    schema_name: Literal['ama-regression-input-v1'] = Field(alias='schema')
    benchmark: str
    suite: Literal['sample', 'full']
    version: str
    scorer: str
    source_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    episode_ids: list[str]
    expected_turns: dict[str, list[str]]
    files: dict[str, str]
    artifact_files: dict[str, str]


def no_symlinks(path: Path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise RegressionError('unsafe_input_path')


def relative_path(relative: str):
    raw = PurePosixPath(relative)
    if '\\' in relative or raw.is_absolute() or '..' in raw.parts or str(raw) != relative:
        raise RegressionError('unsafe_input_path')
    if set(raw.parts) & FORBIDDEN or any(part.startswith('eval.') and part.endswith('.json') for part in raw.parts):
        raise RegressionError('forbidden_input_resource')
    return raw


def input_file(root: Path, relative: str) -> Path:
    relative_path(relative)
    if relative not in BASE_FILES:
        raise RegressionError('forbidden_input_resource')
    path = root / relative
    no_symlinks(path)
    if not path.is_file():
        raise RegressionError('input_file_missing')
    return path


def artifact_file(root: Path | None, relative: str) -> Path:
    """Map an artifacts/... logical path to one explicitly declared image root."""
    raw = relative_path(relative)
    if (len(raw.parts) < 2 or raw.parts[0] != 'artifacts'
            or raw.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.gif'}):
        raise RegressionError('forbidden_input_resource')
    if root is None:
        raise RegressionError('artifact_root_not_configured')
    no_symlinks(root)
    if root.name != 'artifacts' or not root.is_dir():
        raise RegressionError('artifact_root_invalid')
    path = root.joinpath(*raw.parts[1:])
    no_symlinks(path)
    if root.resolve() not in path.resolve().parents or not path.is_file():
        raise RegressionError('input_file_missing')
    return path


def inspect_inputs(root: Path, artifact_root: Path | None = None):
    no_symlinks(root)
    # Only local metadata is enumerated. NAS image roots are accessed solely by
    # the explicit image allowlist; evaluation and tools are never traversed.
    present = set()
    for path in root.iterdir():
        no_symlinks(path)
        if path.name == 'input-lock.json' and path.is_file():
            continue
        # macOS writes AppleDouble metadata alongside files on the shared NAS.
        # The lock is checked separately. Only BASE_FILES are mounted in the runner.
        if (path.name.startswith('._') and path.name[2:] in BASE_FILES | {'input-lock.json'}
                and path.is_file() and (root / path.name[2:]).is_file()):
            with path.open('rb') as stream:
                if stream.read(8) == bytes.fromhex('00051607 00020000'):
                    continue
        # A real, explicit container mount is allowed, never a symlink fallback.
        if (artifact_root is not None and path.name == 'artifacts' and path.is_dir()
                and path.absolute() == artifact_root.absolute()):
            continue
        input_file(root, path.name)
        present.add(path.name)
    for relative in BASE_FILES:
        input_file(root, relative)
    ds = load_dataset(root, with_targets=False)
    for members in ds.info.splits.values():
        if len(members) != len(set(members)):
            raise RegressionError('input_structure_invalid')
    artifacts = set()
    image_occurrences = 0
    for ep in ds.episodes:
        for turn in ep.turns:
            for ev in turn.evidence:
                if ev.file:
                    artifact_file(artifact_root, ev.file)
                    artifacts.add(ev.file)
                    image_occurrences += 1
    # The actual files were checked above against the explicit external root.
    validate_visible_files(ds, check_files=False)
    if present != BASE_FILES:
        raise RegressionError('input_file_set_drift')
    return ds, artifacts, image_occurrences


def verify_inputs(root: Path, *, lock_sha256: str, benchmark: str, suite: str, version: str,
                  scorer: str, artifact_root: Path | None = None):
    no_symlinks(root)
    if artifact_root is not None and artifact_root.name != 'artifacts':
        raise RegressionError('artifact_root_invalid')
    if root.name != 'inputs':
        raise RegressionError('input_directory_invalid')
    path = root / 'input-lock.json'
    no_symlinks(path)
    if digest(path) != lock_sha256:
        raise RegressionError('input_lock_drift')
    lock = InputLock.model_validate(read_json(path))
    if (lock.benchmark, lock.suite, lock.version, lock.scorer) != (benchmark, suite, version, scorer):
        raise RegressionError('input_lock_scope_mismatch')
    if suite == 'sample' and benchmark in SAMPLE_LOCKS and lock.source_lock_sha256 != SAMPLE_LOCKS[benchmark]:
        raise RegressionError('source_lock_drift')
    if benchmark == 'mimic-cdm' and suite == 'full':
        raise RegressionError('full_scope_unregistered')
    if set(lock.files) != BASE_FILES:
        raise RegressionError('input_file_set_drift')
    # Validate every declared path before hashing any lock-driven resource.
    for relative in lock.files:
        input_file(root, relative)
    for relative in lock.artifact_files:
        artifact_file(artifact_root, relative)
    ds, artifacts, images = inspect_inputs(root, artifact_root)
    ids = [ep.id for ep in ds.episodes]
    turns = {ep.id: [t.id for t in ep.turns] for ep in ds.episodes}
    if ids != lock.episode_ids or turns != lock.expected_turns or ds.info.splits != {suite: ids}:
        raise RegressionError('cohort_or_turn_drift')
    spec = REGISTRY[benchmark]
    count = getattr(spec, suite + '_count')
    if count is not None and len(ids) != count:
        raise RegressionError('cohort_size_invalid')
    if set(lock.artifact_files) != artifacts:
        raise RegressionError('input_file_set_drift')
    if (any(digest(input_file(root, rel)) != sha for rel, sha in lock.files.items())
            or any(digest(artifact_file(artifact_root, rel)) != sha for rel, sha in lock.artifact_files.items())):
        raise RegressionError('input_content_drift')
    return {'episodes': len(ids), 'turns': sum(map(len, turns.values())),
            'images': images, 'unique_images': len(artifacts)}
