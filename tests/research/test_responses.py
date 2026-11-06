import io
import json
import urllib.error

import pytest

from ama.agent import Agent
from ama.model import ModelError
from ama.responses_model import ResponsesModel
from ama.tools import Tool


def model(monkeypatch):
    monkeypatch.setenv('SYNTHETIC_KEY', 'test-only')
    return ResponsesModel('generic', {'api': 'responses', 'base_url': 'https://api.openai.com/v1',
            'api_key_env': 'SYNTHETIC_KEY', 'model': 'explicit-user-model', 'service_tier': 'flex',
            'reasoning_effort': 'high', 'max_output_tokens': 4096})


def test_full_reasoning_replay_tool_call_id_and_no_fallback(monkeypatch):
    responses = [
        {'id': 'r1', 'status': 'completed', 'service_tier': 'flex', 'output': [
            {'id': 'reasoning', 'type': 'reasoning', 'encrypted_content': 'encrypted-fixture', 'summary': []},
            {'id': 'item-id', 'type': 'function_call', 'call_id': 'call-id', 'name': 'add', 'arguments': '{"a":2,"b":3}'}],
         'usage': {'input_tokens': 10, 'output_tokens': 20, 'total_tokens': 30}},
        {'id': 'r2', 'status': 'completed', 'service_tier': 'flex', 'output': [
            {'id': 'text-item', 'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': '5'}]}],
         'usage': {'input_tokens': 30, 'output_tokens': 2, 'total_tokens': 32}}]
    requests = []
    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps(responses[len(requests)-1]).encode())
    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    m = model(monkeypatch)
    agent = Agent(m, tools=[Tool('add', 'Add', {'type': 'object'}, lambda a,b: a+b)])
    assert agent.chat('Add') == '5'
    assert requests[1]['input'][1:3] == responses[0]['output']
    assert requests[1]['input'][3] == {'type': 'function_call_output', 'call_id': 'call-id', 'output': '5'}
    assert all(r['store'] is False and r['service_tier'] == 'flex' and r['model'] == 'explicit-user-model' for r in requests)
    assert all(r['parallel_tool_calls'] is False for r in requests)
    assert sum(c['usage']['total_tokens'] for c in agent.calls) == 62


def test_http_429_not_retried_or_tier_changed(monkeypatch):
    requests=[]
    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        raise urllib.error.HTTPError(request.full_url, 429, 'busy', {}, None)
    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    with pytest.raises(ModelError) as caught:
        model(monkeypatch).complete([{'role':'user','content':'synthetic'}])
    assert caught.value.http_status == 429
    assert len(requests)==1 and requests[0]['service_tier']=='flex'
