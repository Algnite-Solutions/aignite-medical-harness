"""Only released observations and successful diagnostic evidence enter a job."""
from __future__ import annotations

import copy
from pathlib import Path

from .files import SOURCE_LIMIT, digest, json_bytes, source_bytes, write_bytes, stage_file


class ResearchContextProvider:
    def __init__(self, episode_id, dataset_folder, inputs):
        self.episode_id = episode_id
        self.folder = Path(dataset_folder)
        self.inputs = inputs
        self.turn_id = None
        self.released = []
        self.resources = {}
        self.ids = set()

    def release(self, turn):
        self.turn_id = turn.id
        row = {'turn_id': turn.id, 'observation': turn.observation, 'evidence': []}
        for evidence in turn.evidence:
            item = evidence.model_dump(exclude_none=True)
            self.ids.add(evidence.id)
            if evidence.file:
                name = 'resources/' + digest(evidence.file.encode())[:20] + Path(evidence.file).suffix
                self.resources[name] = self.folder / evidence.file
                item['file'] = '/input/' + name
            row['evidence'].append(item)
        self.released.append(row)

    def diagnostic_result(self, name, result, *, request_id=None):
        if result.status != 'ok':
            return
        self.ids.update(result.evidence_ids)
        row = {'tool': name, 'evidence_ids': list(result.evidence_ids), 'text': result.text, 'files': []}
        if request_id is not None:
            row['tool_request_id'] = request_id
        for path in result.images:
            key = 'resources/' + digest(str(path).encode())[:20] + Path(path).suffix
            self.resources[key] = Path(path)
            row['files'].append('/input/' + key)
        self.released.append(row)

    def materialize(self, destination: Path, check_deadline=None):
        if self.turn_id is None:
            raise ValueError('research requires a released observation')
        destination.mkdir(mode=0o700)
        identities = {}
        for name, source in self.resources.items():
            if check_deadline is not None:
                check_deadline()
            raw = source_bytes(source)
            write_bytes(destination, name, raw)
            identities[name] = digest(raw)
        staged_bytes = 0
        for item in self.inputs:
            name = 'cohort/' + item.name
            sha, size = stage_file(item.path, destination / name, max_bytes=512 * 1024 * 1024 - staged_bytes,
                                   check_deadline=check_deadline)
            staged_bytes += size
            if sha != item.sha256:
                raise ValueError('configured research input hash mismatch: ' + item.name)
            identities[name] = item.sha256
        snapshot = {'schema': 'ama-research-context-v1', 'episode_id': self.episode_id,
                    'turn_id': self.turn_id, 'released': copy.deepcopy(self.released),
                    'cohort_files': ['/input/cohort/' + x.name for x in self.inputs]}
        raw = json_bytes(snapshot)
        write_bytes(destination, 'context.json', raw)
        identities['context.json'] = digest(raw)
        identity = {'files': identities, 'sha256': digest(json_bytes(identities))}
        write_bytes(destination, 'bundle.json', json_bytes(identity))
        return identity
