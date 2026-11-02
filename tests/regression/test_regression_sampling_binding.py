import pytest
from pydantic import ValidationError
from ama.regression.config import ModelConfig

BASE={'alias':'synthetic','base_url':'https://unused.invalid/v1','model':'synthetic',
      'api_key_env':'SYNTHETIC_KEY','vision':True,'tools':True}
OPTIONS={'top_p':.95,'top_k':20,'min_p':0.,'presence_penalty':1.5,'repetition_penalty':1.}

def test_optional_sampling_binding_and_request_projection():
    c=ModelConfig(**BASE,**OPTIONS)
    assert {k:c.request_config()[k] for k in OPTIONS} == OPTIONS
    assert not any(k in ModelConfig(**BASE).request_config() for k in OPTIONS)

@pytest.mark.parametrize('key,value', [
 ('top_p',0),('top_p',1.01),('top_p',True),('top_p','0.95'),('top_p',float('nan')),
 ('min_p',-.1),('min_p',1.01),('min_p',False),
 ('presence_penalty',-2.1),('presence_penalty',2.1),('presence_penalty',float('inf')),
 ('repetition_penalty',0),('repetition_penalty',-1),('repetition_penalty',True),
 ('top_k',0),('top_k',-2),('top_k',1.0),('top_k',True)])
def test_binding_rejects_invalid_sampling(key,value):
    with pytest.raises(ValidationError):ModelConfig(**BASE,**{key:value})

def test_site_binding_reaches_wire_without_losing_sampling(monkeypatch):
    import json
    import urllib.request
    from ama.model import Model
    captured=[]
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'
    def respond(request,timeout):
        captured.append(json.loads(request.data));return Response()
    monkeypatch.setenv('SYNTHETIC_KEY','fixture')
    monkeypatch.setattr(urllib.request,'urlopen',respond)
    bound=ModelConfig(**BASE,**OPTIONS,temperature=1.,max_tokens=8096,
                      chat_template_kwargs={'enable_thinking':True})
    client=Model(bound.alias,bound.request_config())
    client.complete([{'role':'user','content':'synthetic binding fixture'}])
    assert {key:captured[0][key] for key in OPTIONS} == OPTIONS
    assert captured[0]['temperature'] == 1.
    assert captured[0]['max_tokens'] == 8096
    assert captured[0]['chat_template_kwargs'] == {'enable_thinking':True}
    assert 'vision' not in captured[0] and 'tools' not in captured[0]
