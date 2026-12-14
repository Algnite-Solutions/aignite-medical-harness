"""Explicit CDM initialization and immutable read-only tool registration.

Run initialization on the tools host, with a managed output on its data volume.
It creates a derived SQLite index, never modifies NAS inputs or reads targets.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3
from urllib.parse import quote
from typing import Annotated, Literal

from pydantic import Field

from ..data import load_dataset
from ..importers.mimic_cdm import LAB_COLUMNS, TABLES, load_cases, make_case_tools
from ..regression.inputs import digest, no_symlinks, read_json, verify_inputs
from .protocol import PROTOCOL, DataIdentity, RemoteError, Strict, canonical, schema_digest, tool_specs


class InitConfig(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-tools-init-v1$')
    input_directory: str
    input_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    tool_source: str
    tool_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    data_version: str = Field(min_length=1)
    output_directory: str


class Registration(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-tools-registration-v1$')
    protocol: Literal['ama-tools-v1'] = PROTOCOL
    adapter: str
    adapter_version: str
    data_version: str
    source_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    input_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    tool_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_files: dict[str, Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]]
    database_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    tool_schema_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    episodes: int = Field(gt=0)
    turns: int = Field(gt=0)


class ToolSession:
    def __init__(self, tools):
        self.tools = tools

    def release(self, turn_id, evidence_ids, images):
        """images map IDs to session-local files; adapters must not see future inputs."""

    def close(self):
        pass


class CDMAdapter:
    name = 'mimic-cdm'
    version = 'mimic-cdm-read-v1'
    image_tools = False

    def definitions(self, data):
        with data.connect() as db:
            row = db.execute('SELECT episode_id FROM cases ORDER BY episode_id LIMIT 1').fetchone()
        if row is None:
            raise RemoteError('data_not_ready')
        return tool_specs(self.open(data, row[0], None).tools)

    def open(self, data, episode_id, work_directory):
        # A fresh, per-session case copy. No process-global mutable source cache.
        payload = {'cases': {episode_id: data.case(episode_id)}, 'mapping': data.mapping()}
        return ToolSession(make_case_tools(deepcopy(payload), episode_id))


ADAPTERS = {CDMAdapter.name: CDMAdapter}


def _write_store(directory, cases, mapping, turns):
    db = sqlite3.connect(directory / 'data.sqlite3')
    try:
        db.executescript('''CREATE TABLE cases(episode_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE turns(episode_id TEXT NOT NULL, ordinal INTEGER NOT NULL, turn_id TEXT NOT NULL,
                   evidence TEXT NOT NULL, PRIMARY KEY(episode_id, ordinal), UNIQUE(episode_id,turn_id));''')
        with db:
            db.executemany('INSERT INTO cases VALUES(?,?)', [(eid, json.dumps(value)) for eid, value in cases.items()])
            db.execute('INSERT INTO metadata VALUES(?,?)', ('mapping', json.dumps(mapping)))
            db.executemany('INSERT INTO turns VALUES(?,?,?,?)', turns)
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RemoteError('database_invalid')
    finally:
        db.close()


def initialize(config: InitConfig):
    inputs, source, out = map(Path, (config.input_directory, config.tool_source, config.output_directory))
    for path in (inputs, source, out.parent):
        no_symlinks(path)
    if out.exists() or out.is_symlink():
        raise RemoteError('output_exists')
    if any(p.resolve() == out.resolve() or p.resolve() in out.resolve().parents for p in (inputs, source)):
        raise RemoteError('output_overlaps_source')
    lock = read_json(inputs / 'input-lock.json')
    if lock.get('source_lock_sha256') != config.source_lock_sha256:
        raise RemoteError('source_identity_mismatch')
    from ..catalog import REGISTRY
    spec = REGISTRY['mimic-cdm']
    if lock['version'] != spec.sample_version:
        raise RemoteError('source_identity_mismatch')
    verify_inputs(inputs, lock_sha256=config.input_lock_sha256, benchmark='mimic-cdm', suite='sample',
                  version=spec.sample_version, scorer=spec.scorer)
    ds = load_dataset(inputs, with_targets=False)
    tool_lock = inputs.parent / 'tools' / 'tool-data.json'
    no_symlinks(tool_lock)
    if digest(tool_lock) != config.tool_lock_sha256:
        raise RemoteError('tool_identity_mismatch')
    tool_identity = read_json(tool_lock)
    expected_files = tool_identity.get('files', {})
    for name in ('cases.jsonl', 'lab_mapping.json'):
        no_symlinks(source / name)
        if not (source / name).is_file():
            raise RemoteError('tool_identity_mismatch')
    if (tool_identity.get('input_lock_sha256') != config.input_lock_sha256
            or tool_identity.get('source_lock_sha256') != config.source_lock_sha256
            or tool_identity.get('status') != 'prepared'
            or tool_identity.get('source_version') != lock.get('version')
            or tool_identity.get('transform_version') != 'ama-regression-projection-v1'
            or tool_identity.get('data_sha256') != canonical(expected_files)
            or set(expected_files) != {'cases.jsonl', 'lab_mapping.json'}
            or any(digest(source / name) != sha for name, sha in expected_files.items())):
        raise RemoteError('tool_identity_mismatch')
    data = load_cases(source)
    ids = [ep.id for ep in ds.episodes]
    if ds.info.name != 'open_qa' or not set(ids) <= data['cases'].keys():
        raise RemoteError('cohort_mismatch')
    # The canonical source can cover the entire cohort. Register only locked admissions.
    data['cases'] = {eid: data['cases'][eid] for eid in ids}
    # Source mapping retains descriptive rows with no itemid. The established
    # CDM adapter ignores these rows; only nonempty codes must be unique.
    mapped = {row['itemid'] for row in data['mapping'] if row['itemid']}
    if len(mapped) != sum(bool(row['itemid']) for row in data['mapping']) or any(
            set(row) != set(LAB_COLUMNS) or not all(isinstance(x, str) for x in row.values())
            for row in data['mapping']):
        raise RemoteError('case_data_invalid')
    turns = []
    for ep in ds.episodes:
        case = data['cases'][ep.id]
        if (set(case) != {'hadm_id', 'hpi', 'pe', 'labs', 'microbiology', 'imaging'}
                or not all(isinstance(case[k], str) for k in ('hadm_id', 'hpi', 'pe'))):
            raise RemoteError('case_data_invalid')
        for key, table in [('labs', 'laboratory_tests'), ('microbiology', 'microbiology'),
                           ('imaging', 'radiology_reports')]:
            if not isinstance(case[key], list) or any(
                    not isinstance(row, dict) or set(row) != set(TABLES[table])
                    or row['hadm_id'] != ep.id or not all(isinstance(x, str) for x in row.values())
                    for row in case[key]):
                raise RemoteError('case_data_invalid')
        if (len(ep.turns) != 1 or len(ep.turns[0].evidence) != 1
                or ep.turns[0].evidence[0].id != 'hpi' or ep.turns[0].evidence[0].file
                or ep.turns[0].evidence[0].text != case['hpi']
                or not {'pe', 'labs', 'microbiology', 'imaging'} <= case.keys()
                or not {row['itemid'] for row in case['labs']} <= mapped):
            raise RemoteError('case_data_invalid')
        turns.append((ep.id, 0, ep.turns[0].id, json.dumps([{'id': 'hpi'}])))
    adapter = CDMAdapter()
    specs = tool_specs(make_case_tools(data, ids[0]))
    out.mkdir(parents=True, exist_ok=False)
    try:
        _write_store(out, data['cases'], data['mapping'], turns)
        registration = Registration.model_validate({
            'schema': 'ama-tools-registration-v1', 'adapter': adapter.name, 'adapter_version': adapter.version,
            'data_version': config.data_version, 'source_lock_sha256': config.source_lock_sha256,
            'input_lock_sha256': config.input_lock_sha256,
            'source_files': expected_files, 'tool_lock_sha256': config.tool_lock_sha256,
            'database_sha256': digest(out / 'data.sqlite3'), 'tool_schema_sha256': schema_digest(specs),
            'episodes': len(ids), 'turns': len(turns)})
        (out / 'registration.json').write_text(json.dumps(registration.model_dump(by_alias=True), indent=2) + '\n')
        RegisteredData(out, digest(out / 'registration.json'))  # validate actual persisted bytes before publishing
        for p in out.iterdir():
            p.chmod(0o444)
    except BaseException:
        shutil.rmtree(out)
        raise
    return {'stage': 'tools_initialization', 'acceptance': 'not_run', 'status': 'prepared',
            'adapter': adapter.name, 'episodes': len(ids), 'turns': len(turns),
            'registration_sha256': digest(out / 'registration.json')}


class RegisteredData:
    def __init__(self, directory, registration_sha256, adapters=None):
        self.directory = Path(directory)
        self.registration_sha256 = registration_sha256
        for path in (self.directory, self.directory / 'registration.json', self.directory / 'data.sqlite3'):
            no_symlinks(path)
        if digest(self.directory / 'registration.json') != registration_sha256:
            raise RemoteError('registration_identity_mismatch')
        self.registration = Registration.model_validate(read_json(self.directory / 'registration.json'))
        r = self.registration
        factories = ADAPTERS if adapters is None else adapters
        if r.protocol != PROTOCOL or r.adapter not in factories:
            raise RemoteError('adapter_unsupported')
        self.adapter = factories[r.adapter]()
        if self.adapter.version != r.adapter_version or digest(self.directory / 'data.sqlite3') != r.database_sha256:
            raise RemoteError('data_identity_mismatch')
        with self.connect() as db:
            if (db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok'
                    or db.execute('SELECT count(*) FROM cases').fetchone()[0] != r.episodes
                    or db.execute('SELECT count(*) FROM turns').fetchone()[0] != r.turns):
                raise RemoteError('database_invalid')
        self.specs = self.adapter.definitions(self)
        if schema_digest(self.specs) != r.tool_schema_sha256:
            raise RemoteError('tool_schema_mismatch')

    @contextmanager
    def connect(self):
        uri = 'file:' + quote(str((self.directory / 'data.sqlite3').resolve())) + '?mode=ro&immutable=1'
        connection = sqlite3.connect(uri, uri=True)
        try:
            yield connection
        finally:
            connection.close()

    def case(self, episode_id):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM cases WHERE episode_id=?', (episode_id,)).fetchone()
        if row is None:
            raise RemoteError('episode_unknown', 404)
        return json.loads(row[0])

    def mapping(self):
        with self.connect() as db:
            return json.loads(db.execute("SELECT value FROM metadata WHERE key='mapping'").fetchone()[0])

    def turns(self, episode_id):
        with self.connect() as db:
            rows = db.execute('SELECT turn_id,evidence FROM turns WHERE episode_id=? ORDER BY ordinal', (episode_id,)).fetchall()
        if not rows:
            raise RemoteError('episode_unknown', 404)
        return [{'turn_id': turn, 'evidence': json.loads(evidence)} for turn, evidence in rows]

    def identity(self):
        r = self.registration
        return DataIdentity(version=r.data_version, registration_sha256=self.registration_sha256,
                            database_sha256=r.database_sha256, source_lock_sha256=r.source_lock_sha256,
                            input_lock_sha256=r.input_lock_sha256, adapter=r.adapter, adapter_version=r.adapter_version)
