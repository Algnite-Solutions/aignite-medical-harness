import json
import urllib.request
import pytest
from ama.model import Model

OPTIONS = {'top_p': .95, 'top_k': 20, 'min_p': 0.0,
           'presence_penalty': 1.5, 'repetition_penalty': 1.0}

def model(monkeypatch, **options):
    monkeypatch.setenv('SYNTHETIC_KEY', 'fixture')
    return Model('synthetic', {'base_url': 'https://unused.invalid/v1', 'model': 'synthetic',
                              'api_key_env': 'SYNTHETIC_KEY', **options})

class Response:
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def read(self): return b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'

@pytest.mark.parametrize('options', [{}, OPTIONS])
def test_optional_fields_sent_exactly_and_defaults_absent(monkeypatch, options):
    seen=[]
    def respond(request, timeout):
        seen.append(json.loads(request.data)); return Response()
    monkeypatch.setattr(urllib.request, 'urlopen', respond)
    client=model(monkeypatch, temperature=1, max_tokens=8096,
                 chat_template_kwargs={'enable_thinking': True}, **options)
    client.complete([{'role':'user','content':'synthetic'}])
    assert {key:seen[0][key] for key in OPTIONS if key in seen[0]} == options
    assert seen[0]['temperature'] == 1
    assert seen[0]['max_tokens'] == 8096
    assert seen[0]['chat_template_kwargs'] == {'enable_thinking':True}


def test_chat_completion_budget_and_storage_fields(monkeypatch):
    seen = []

    def respond(request, timeout):
        seen.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(urllib.request, 'urlopen', respond)
    client = model(monkeypatch, temperature=1, max_completion_tokens=4096,
                   reasoning_effort='medium', store=False)
    client.complete([{'role': 'user', 'content': 'synthetic'}])
    assert seen[0]['temperature'] == 1
    assert seen[0]['max_completion_tokens'] == 4096
    assert seen[0]['reasoning_effort'] == 'medium'
    assert seen[0]['store'] is False
    assert 'max_tokens' not in seen[0]

@pytest.mark.parametrize('key,value', [
    ('top_p',0),('top_p',1.01),('top_p',True),('top_p','0.95'),('top_p',float('nan')),
    ('min_p',-.1),('min_p',1.01),('min_p',False),
    ('presence_penalty',-2.1),('presence_penalty',2.1),('presence_penalty',float('inf')),
    ('repetition_penalty',0),('repetition_penalty',-1),('repetition_penalty',True),
    ('top_k',0),('top_k',-2),('top_k',1.0),('top_k',True)])
def test_invalid_options_rejected_before_request(monkeypatch,key,value):
    with pytest.raises(ValueError,match=f'invalid model option: {key}'):
        model(monkeypatch,**{key:value})

@pytest.mark.parametrize('key,value', [
    ('top_p',1),('top_p',.01),('min_p',0),('min_p',1),
    ('presence_penalty',-2),('presence_penalty',2),('repetition_penalty',.5),
    ('top_k',-1),('top_k',1)])
def test_valid_boundaries(monkeypatch,key,value):
    assert model(monkeypatch,**{key:value}).config[key] == value
