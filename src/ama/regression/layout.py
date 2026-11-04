"""Portable NAS suite bindings; loading never reads evaluator or tool resources."""
from pathlib import Path, PurePosixPath

from ..catalog import REGISTRY, suite_directory
from .config import RegressionError, Scope, Site
from .inputs import digest, no_symlinks, read_json


def _relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value or str(path) != value:
        raise RegressionError('resource_layout_invalid')
    return path


def load_scope(nas_root, benchmark, suite):
    directory = suite_directory(nas_root, benchmark, suite)
    no_symlinks(directory)
    manifest_path = directory / 'manifest.json'
    no_symlinks(directory / 'prepared.json')
    marker = read_json(directory / 'prepared.json')
    no_symlinks(manifest_path)
    if (marker.get('schema') != 'ama-regression-prepared-v1'
            or marker.get('benchmark') != benchmark or marker.get('suite') != suite
            or marker.get('manifest_sha256') != digest(manifest_path)):
        raise RegressionError('prepared_manifest_drift')
    manifest = read_json(manifest_path)
    if (manifest.get('schema') != 'ama-evaluation-suite-v1' or manifest.get('benchmark') != benchmark
            or manifest.get('suite') != suite or manifest.get('resource_base') != 'nas_root'):
        raise RegressionError('prepared_manifest_scope_mismatch')
    scope = Scope.model_validate(manifest['scope'])
    Site.model_validate({'schema': 'ama-regression-site-v1', 'benchmarks': {
        benchmark: {'enabled': False, suite: scope.model_dump()}}})
    prefix = Path('processed') / 'ama-evaluation' / benchmark / suite
    if (scope.inputs.directory != str(prefix / 'inputs')
            or scope.evaluation.directory != str(prefix / 'evaluation')
            or marker.get('input_lock_sha256') != scope.inputs.lock_sha256
            or marker.get('scoring_lock_sha256') != scope.evaluation.lock_sha256
            or scope.scorer != REGISTRY[benchmark].scorer):
        raise RegressionError('resource_layout_invalid')
    for value in (scope.inputs.directory, scope.inputs.artifact_root, scope.evaluation.directory,
                  scope.evaluation.targets_file, scope.evaluation.rules_file,
                  scope.tool_data.resource_root if scope.tool_data else None):
        if value:
            _relative(value)
    # Shared targets/tool files may remain in the source directory, but never inputs.
    input_prefix = str(prefix / 'inputs') + '/'
    if any(value.startswith(input_prefix) for value in
           (scope.evaluation.targets_file, scope.evaluation.rules_file)):
        raise RegressionError('resource_layout_invalid')
    return scope


def resource_base(site, base):
    if not site.nas_root:
        return base
    root = Path(site.nas_root).expanduser()
    return root if root.is_absolute() else base / root



def resolve_scope(site, base, benchmark, suite):
    scope = getattr(site.benchmarks[benchmark], suite)
    if not site.nas_root:
        return scope
    prepared = load_scope(base, benchmark, suite)
    if scope is None:
        return prepared
    # Runtime model/budget can be supplied without changing prepared identity.
    identity_fields = {'model', 'budget'}
    if scope.model_dump(exclude=identity_fields) != prepared.model_dump(exclude=identity_fields):
        raise RegressionError('prepared_scope_binding_mismatch')
    return scope

def bind_site(site, base, suite, names=None):
    """Resolve an optional NAS root and fill only explicitly enabled missing scopes."""
    if not site.nas_root:
        return site, base
    root = resource_base(site, base)
    site = site.model_copy(deep=True)
    for name, entry in site.benchmarks.items():
        if entry.enabled and (names is None or name in names):
            setattr(entry, suite, resolve_scope(site, root, name, suite))
    return site, root
