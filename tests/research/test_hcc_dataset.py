"""The HCC export uses current AMA delegation, with no HCC-specific runtime."""
import json
import os
from pathlib import Path

import pytest

from ama.hcc_dataset import prepare_case
from ama.research.config import ResearchConfig
from ama.runner import execute
from tests.research.test_research import SyntheticRuntime
from tests.support.fakes import FakeModel, call, calls
from tests.support.hcc import imported

CODE = '''import json
from pathlib import Path
target = json.loads(Path('/input/cohort/target.json').read_text())
rows = [json.loads(line) for line in Path('/input/cohort/cohort.jsonl').read_text().splitlines()]
assert 'endpoint' not in target
assert target['id'] not in {r['id'] for r in rows}
assert len(rows) == 5 and any(not r['features'] for r in rows)
assert all('MVI' not in r['clinical'] for r in rows)
n, survival, risk = len(rows), 1., 0.
for time in sorted({r['endpoint']['time_days'] for r in rows if r['endpoint']['time_days'] <= 730}):
    same = [r['endpoint'] for r in rows if r['endpoint']['time_days'] == time]
    rec = sum(r['event'] == 'recurrence' for r in same)
    events = sum(r['event'] != 'censored' for r in same)
    risk += survival * rec / n
    survival *= 1 - events / n
    n -= len(same)
Path('result.json').write_text(json.dumps({'findings': {'risk_730d': risk, 'research_patients': len(rows)},
    'method': 'Executed Aalen-Johansen cohort cumulative incidence at day 730.',
    'limitations': ['Synthetic engineering smoke; population prior, not individualized performance.'],
    'artifacts': ['analysis.py']}))
'''


class LocalRuntime(SyntheticRuntime):
    def execute(self, command):
        # Test-only mapping for a deterministic script; production keeps /input.
        script = self.work / 'analysis.py'
        if script.exists():
            script.write_text(script.read_text().replace('/input/', str(self.root / 'input') + '/'))
        return super().execute(command)


class Parent(FakeModel):
    def complete(self, history, tools=None):
        self.requests.append((history, tools))
        results = [m for m in history if m['role'] == 'tool' and 'research:' in m.get('content', '')]
        if not results:
            return calls(call('research_run', '{"question":"Check authorized cohort and target, then compute the synthetic cohort cumulative incidence."}', 'research'))
        eid = json.loads(results[0]['content'].split('\nCiteable')[0])['evidence_id']
        return {'role': 'assistant', 'content': json.dumps({'answer': {'risk_730d': .2},
            'citations': [eid], 'reasoning_summary': 'Executed synthetic research yields a cohort prior of 0.2; not individualized.'})}


def run_smoke(tmp_path, monkeypatch, real_docker):
    import ama.research.session as module
    source, fixture = imported(tmp_path)
    prepared = prepare_case(source, fixture['ids'][0], tmp_path / 'visible',
        image=os.environ.get('AMA_RESEARCH_IMAGE', 'ama-scientific-research:swerex-1.4.0'))
    child = FakeModel(
        calls(call('sandbox_write_file', json.dumps({'path': 'analysis.py', 'text': CODE}), 'write')),
        calls(call('sandbox_exec', '{"command":"python3 analysis.py"}', 'execute')),
        calls(call('research_submit', '{"path":"result.json"}', 'submit')))
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    if not real_docker:
        monkeypatch.setattr(module, 'DockerRuntime', LocalRuntime)
    run = execute(prepared['inputs_directory'], Parent(), research_config=ResearchConfig.load(prepared['research_config']),
                  runs_root=tmp_path / 'runs')
    row = json.loads((run / 'decisions.jsonl').read_text().splitlines()[0])
    assert row['decision']['answer'] == {'risk_730d': .2}
    assert row['output_validation']['strict_compliance']
    sealed = next((run / 'research').glob('*/sealed/submission.json'))
    assert json.loads(sealed.read_text())['findings'] == {'risk_730d': .2, 'research_patients': 5}
    snapshot = next((run / 'research').glob('*/input/context.json')).read_text()
    assert 'targets.jsonl' not in snapshot and 'identity' not in snapshot


def test_hcc_native_research_contract(tmp_path, monkeypatch):
    run_smoke(tmp_path, monkeypatch, False)


@pytest.mark.research_docker
@pytest.mark.skipif(os.environ.get('RUN_RESEARCH_DOCKER') != '1', reason='explicit Docker opt-in required')
def test_hcc_real_docker_smoke(tmp_path, monkeypatch):
    run_smoke(tmp_path, monkeypatch, True)
