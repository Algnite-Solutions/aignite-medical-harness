"""Request recovery with real transports and synthetic data, never a paid API."""
import io
import json
import ssl
import threading
import time
import urllib.error
from email.utils import formatdate
from http.client import IncompleteRead, RemoteDisconnected
from types import SimpleNamespace

import pytest

from ama.agent import Agent
from ama.data import Turn
from ama.model import Model, ModelError, connection_model_error
from ama.responses_model import response_input
from ama.research.budget import Deadline, retry_delay
from ama.research.context import ResearchContextProvider
from ama.research.display import ResearchDisplay
from ama.research.session import ResearchSession
from tests.research.test_research import SyntheticRuntime, child_model, config
from tests.research.test_responses import model as responses_model
from tests.support.fakes import FakeModel, call, calls


def transient():
    return connection_model_error('Responses connection failed: ', RemoteDisconnected())


def session_for(tmp_path, monkeypatch, child, *, callback=None, **limits):
    import ama.research.session as module
    provider = ResearchContextProvider('synthetic', tmp_path, [])
    provider.release(Turn(id='t1', evidence=[]))
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    session = ResearchSession(config(**limits), provider,
                              SimpleNamespace(run_dir=tmp_path, manifest={}),
                              Deadline(900, 30), on_progress=callback)
    session.waits = []
    monkeypatch.setattr(session, '_wait_for_retry', session.waits.append)
    return session


def events(session):
    return [json.loads(line) for line in session.events.read_text().splitlines()]


def transport_script(monkeypatch, replies):
    replies = iter(replies)
    requests = []

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        reply = next(replies)
        if isinstance(reply, BaseException):
            raise reply
        output = [{'type': 'function_call', 'call_id': c['id'], **c['function']}
                  for c in reply.get('tool_calls', [])]
        if reply.get('content'):
            output.append({'type': 'message', 'role': 'assistant',
                           'content': [{'type': 'output_text', 'text': reply['content']}]})
        return io.BytesIO(json.dumps({'status': 'completed', 'output': output, 'service_tier': 'flex',
                                     'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15}}).encode())

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    return requests


@pytest.mark.parametrize('error', [RemoteDisconnected(), IncompleteRead(b'partial'), TimeoutError(),
    urllib.error.HTTPError('https://unused.invalid', 503, 'busy', {'Retry-After': '3'}, None)])
def test_transport_failure_after_execution_recovers_and_seals_without_replay(tmp_path, monkeypatch, error):
    replies = list(child_model().replies)
    requests = transport_script(monkeypatch, [*replies[:2], error, replies[2]])
    output = []
    session = session_for(tmp_path, monkeypatch, responses_model(monkeypatch),
                          callback=ResearchDisplay('basic', output.append), child_calls=4)
    result = session.run('Calculate the synthetic mean.')
    assert result.status == 'ok' and result.evidence_ids
    assert session.runtime.closed and len(session.runtime.executions) == 1
    assert (session.root / 'sealed/submission.json').exists()
    assert not (session.root / 'work/MUST_NOT_EXECUTE').exists()
    assert len(requests) == len(session.child.calls) == 4
    assert session.child.calls[2]['error'] and session.child.calls[2]['usage'] is None
    assert sum(c['usage']['total_tokens'] for c in session.child.calls if c['usage']) == 45
    assert all(r['service_tier'] == 'flex' and r['store'] is False for r in requests)
    before, after = requests[2]['input'], requests[3]['input']
    assert before == after[:-1]  # accepted responses, results and budgets never rewritten
    retry_budget = json.loads(after[-1]['content'].split('current budget: ')[1])
    assert retry_budget['model_calls'] == {'limit': 4, 'used': 3, 'remaining': 1}
    assert retry_budget['executions']['used'] == 1
    for request, attempt in zip(requests, session.child.calls):
        assert request['input'] == response_input(session.child.history[:attempt['message_index']])
    assert session.waits == ([3] if isinstance(error, urllib.error.HTTPError) else [1])
    assert '保留已有工作' in '\n'.join(output) and '已返回封存证据' in '\n'.join(output)
    assert sum(e['kind'] == 'research_finished' for e in events(session)) == 1
    assert events(session)[-1]['usage_complete'] is False


def test_repeated_disconnect_stops_after_two_retries_retains_work(tmp_path, monkeypatch):
    replies = list(child_model().replies)
    child = FakeModel(*replies[:2], transient(), transient(), transient(), replies[2])
    session = session_for(tmp_path, monkeypatch, child)
    assert session.run('Synthetic').status == 'error'
    assert len(child.requests) == 5 and session.waits == [1, 2]
    assert len(session.runtime.executions) == 1 and session.runtime.closed
    assert (session.root / 'work/result.json').exists() and not (session.root / 'sealed').exists()
    errors = [e for e in events(session) if e['kind'] == 'research_model_error']
    assert [e['status'] for e in errors] == ['scheduled', 'scheduled', 'retry_exhausted']
    assert [e['calls_remaining'] for e in errors] == [37, 36, 35]
    trajectory = json.loads((session.root / 'trajectory.json').read_text())
    assert sum(bool(c['error']) for c in trajectory['model_calls']) == 3


def test_retry_first_request_refreshes_initial_budget_and_resets_after_success(tmp_path, monkeypatch):
    replies = list(child_model().replies)
    child = FakeModel(transient(), replies[0], transient(), replies[1], replies[2])
    session = session_for(tmp_path, monkeypatch, child, model_retries=1)
    assert session.run('Synthetic').status == 'ok'
    initial = json.loads(child.requests[1][0][-1]['content'].split('current budget: ')[1])
    assert initial['model_calls']['used'] == 1 and initial['model_calls']['remaining'] == 39
    assert session.waits == [1, 1] and len(session.runtime.executions) == 1


@pytest.mark.parametrize('limits,status', [({'model_retries': 0}, 'retry_exhausted'),
                                         ({'child_calls': 1}, 'call_limit')])
def test_retry_off_and_call_budget_are_hard_limits(tmp_path, monkeypatch, limits, status):
    child = FakeModel(transient(), 'must not be called')
    session = session_for(tmp_path, monkeypatch, child, **limits)
    assert session.run('Synthetic').status == 'error'
    assert len(child.requests) == 1 and not session.waits
    assert next(e for e in events(session) if e['kind'] == 'research_model_error')['status'] == status


def test_backoff_cannot_use_cleanup_reserve(tmp_path, monkeypatch):
    session = session_for(tmp_path, monkeypatch, FakeModel(transient()))
    session.deadline.end = time.monotonic() + session.deadline.reserve + .5
    assert session.run('Synthetic').status == 'error'
    assert not session.waits and session.runtime.closed
    assert next(e for e in events(session) if e['kind'] == 'research_model_error')['status'] == 'insufficient_time'


def test_cancel_during_backoff_does_not_send_again(tmp_path, monkeypatch):
    child = FakeModel(transient(), 'never')
    session = session_for(tmp_path, monkeypatch, child)
    def cancel(_):
        raise KeyboardInterrupt()
    monkeypatch.setattr(session, '_wait_for_retry', cancel)
    with pytest.raises(KeyboardInterrupt):
        session.run('Synthetic')
    assert len(child.requests) == 1 and session.runtime.closed
    assert json.loads((session.root / 'trajectory.json').read_text())['model_calls'][0]['error']


def test_outer_deadline_never_retries_still_running_request_or_executes_late_tools(tmp_path, monkeypatch):
    gate = threading.Event()
    class Slow(FakeModel):
        def complete(self, history, tools=None):
            self.requests.append(history)
            gate.wait(1)
            return calls(call('sandbox_exec', '{"command":"touch LATE"}', 'late'))
    child = Slow()
    session = session_for(tmp_path, monkeypatch, child)
    session.deadline = Deadline(.05, 0)
    try:
        assert session.run('Synthetic').status == 'error'
        assert len(child.requests) == 1 and not session.waits
        assert session.child.model.failed and session.runtime.closed
        assert not session.runtime.executions
    finally:
        gate.set()


@pytest.mark.parametrize('api', ['chat', 'responses'])
@pytest.mark.parametrize('status,code,retryable', [
    (400, None, False), (401, None, False), (403, None, False), (404, None, False),
    (408, None, True), (409, None, True), (429, 'rate_limit_exceeded', True),
    (429, 'insufficient_quota', False), (429, 'project_spend_limit_exceeded', False),
    (500, None, True), (502, None, True), (503, None, True), (504, None, True),
])
def test_http_classification_without_transport_retry_or_error_body_leak(monkeypatch, api, status, code, retryable):
    monkeypatch.setenv('SYNTHETIC_KEY', 'test-only')
    client = responses_model(monkeypatch) if api == 'responses' else Model('synthetic', {
        'base_url': 'https://unused.invalid', 'model': 'test', 'api_key_env': 'SYNTHETIC_KEY'})
    count = []
    def fail(request, timeout):
        count.append(1)
        raise urllib.error.HTTPError(request.full_url, status, 'secret error body', {'Retry-After': '7'},
             io.BytesIO(json.dumps({'error': {'code': code, 'message': 'secret error body'}}).encode()))
    monkeypatch.setattr('urllib.request.urlopen', fail)
    with pytest.raises(ModelError) as caught:
        client.complete([{'role': 'user', 'content': 'Synthetic'}])
    assert caught.value.retryable is retryable and caught.value.rate_limit_headers['retry-after'] == '7'
    assert 'secret' not in str(caught.value) and len(count) == 1


@pytest.mark.parametrize('api', ['chat', 'responses'])
def test_invalid_response_and_certificate_failure_are_not_retried(tmp_path, monkeypatch, api):
    monkeypatch.setenv('SYNTHETIC_KEY', 'test-only')
    client = responses_model(monkeypatch) if api == 'responses' else Model('synthetic', {
        'base_url': 'https://unused.invalid', 'model': 'test', 'api_key_env': 'SYNTHETIC_KEY'})
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **kw: io.BytesIO(b'not json'))
    session = session_for(tmp_path, monkeypatch, client)
    assert session.run('Synthetic').status == 'error'
    assert len(session.child.calls) == 1 and not session.waits
    error = connection_model_error('Connection failed: ', urllib.error.URLError(ssl.SSLCertVerificationError()))
    assert error.retryable is False


def test_generic_agent_keeps_no_retry_default():
    child = FakeModel(transient(), 'never')
    with pytest.raises(ModelError):
        Agent(child).chat('Synthetic')
    assert len(child.requests) == 1


def test_retry_after_dates_malformed_and_config_bounds():
    error = ModelError('busy', rate_limit_headers={'retry-after': '12'})
    assert retry_delay(error, 1) == 12
    error.rate_limit_headers['retry-after'] = formatdate(time.time() + 40, usegmt=True)
    assert 38 < retry_delay(error, 1) <= 40
    for invalid in ['NaN', 'inf', '-1', 'garbage']:
        error.rate_limit_headers['retry-after'] = invalid
        assert retry_delay(error, 2) == 2
    for invalid in [-1, 4, True, 1.5]:
        with pytest.raises(ValueError):
            config(model_retries=invalid)
