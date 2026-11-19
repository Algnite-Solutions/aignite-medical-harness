import hashlib
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from ama.agent import Agent
from ama.image_analysis_tools import make_image_analysis_tool
from ama.image_service import ImageServiceClient
from tests.support.fakes import FakeModel, call, calls


def response(path, score=.87):
    return dict(answer='A focal opacity.', analysis='image-1: a focal opacity is visible.',
                confidence=score, confidence_details={'confidence':score,'status':'experimental_transfer',
                'modality':'xray','scope':'OmniMedVQA X-ray'}, model='Qwen3.5-9B',
                image_ids=['image-1'], image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                request_id='a'*32, usage={'total_tokens':70}, model_config={'temperature':1},
                trace={'reasoning_content':'Private visual reasoning.', 'finish_reason':'stop',
                       'content':'Raw visual model JSON.'})


@pytest.fixture
def endpoint(tmp_path):
    image = tmp_path/'scan.png'
    image.write_bytes(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/lJ8AAAAASUVORK5CYII='))
    state = dict(value=response(image), requests=[], fail_first=False)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def do_POST(self):
            state['requests'].append({'path':self.path, 'key':self.headers.get('Idempotency-Key'),
                                     'body':json.loads(self.rfile.read(int(self.headers['Content-Length'])))})
            failed = state['fail_first'] and len(state['requests']) == 1
            self.send_response(503 if failed else 200)
            value = json.loads(json.dumps(state['value']))
            if self.path.startswith('/v1/experts/') and not state.get('wrong_expert'):
                value['confidence_details'].update(modality=self.path.split('/')[3],
                                                   routing_source='agent_selected_expert')
            raw = json.dumps({'error':'busy','retryable':True} if failed else value).encode()
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield state, image, f'http://127.0.0.1:{server.server_port}'
    server.shutdown();server.server_close();thread.join()


def test_remote_answer_score_provenance_and_reasoning_separation(endpoint):
    state,image,url = endpoint
    tool = make_image_analysis_tool(service_url=url)
    tool.on_images({'image-1':image})
    result = tool.invoke(json.dumps({'query':'What is visible?','image_ids':['image-1']}))
    value = json.loads(result.text)
    assert value['answer'] == 'A focal opacity.' and value['confidence'] == .87
    assert value['confidence_details']['modality'] == 'xray'
    assert 'model_config' not in value and 'path' not in value['images'][0]
    assert 'model_config' in result.metadata
    assert result.metadata['reasoning_content'] == 'Private visual reasoning.'
    assert 'Private visual reasoning.' not in result.text
    assert result.evidence_ids == ['image-1'] and result.images == []
    body = state['requests'][0]['body']
    assert set(body) == {'query','image_id','image_base64','mime_type'}
    assert 'reference' not in body and 'gold' not in body
    again = tool.invoke(json.dumps({'query':'What is visible?','image_ids':['image-1']}))
    assert json.loads(again.text)['cached'] and len(state['requests']) == 1


def test_explicit_service_environment_applies_to_search_model_factory(endpoint,monkeypatch):
    state,image,url = endpoint
    monkeypatch.setenv('AMA_IMAGE_SERVICE_URL',url)
    tool=make_image_analysis_tool(model_factory=lambda:pytest.fail('Service must own visual inference'))
    tool.on_images({'image-1':image})
    value=json.loads(tool.invoke(json.dumps({'query':'Inspect.','image_ids':['image-1']})).text)
    assert value['confidence']==.87 and len(state['requests'])==1


def test_client_transport_retry_keeps_same_idempotency_key(endpoint, monkeypatch):
    state,image,url = endpoint
    state['fail_first'] = True
    monkeypatch.setattr('ama.image_service.time.sleep', lambda *_:None)
    assert ImageServiceClient(url).analyze('Read the image.','image-1',image)['confidence'] == .87
    assert len(state['requests']) == 2
    assert len({r['key'] for r in state['requests']}) == 1


def test_client_preserves_png_bytes_with_jpg_filename(endpoint):
    state, image, url = endpoint
    renamed = image.with_suffix('.jpg')
    renamed.write_bytes(image.read_bytes())
    ImageServiceClient(url).analyze('Inspect original pixels.', 'image-1', renamed)
    request = state['requests'][0]['body']
    assert request['mime_type'] == 'image/png'
    assert base64.b64decode(request['image_base64']) == image.read_bytes()


def test_unknown_bytes_fail_before_any_network_request(endpoint):
    state, image, url = endpoint
    image.write_bytes(b'GIF89a')
    with pytest.raises(ValueError, match='PNG/JPEG'):
        ImageServiceClient(url).analyze('Inspect.', 'image-1', image)
    assert not state['requests']


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1,1.1,True,'0.7'])
def test_invalid_confidence_is_not_exposed_as_success(endpoint,value):
    state,image,url = endpoint
    state['value']['confidence'] = value
    tool = make_image_analysis_tool(service_url=url)
    tool.on_images({'image-1':image})
    result = tool.invoke(json.dumps({'query':'Inspect.','image_ids':['image-1']}))
    assert 'error' in json.loads(result.text) and not result.evidence_ids


def test_unknown_domain_can_return_answer_with_null_confidence(endpoint):
    state,image,url = endpoint
    state['value']['confidence'] = None
    state['value']['confidence_details'] = {'confidence':None,'status':'unavailable','reason':'unsupported modality'}
    tool = make_image_analysis_tool(service_url=url);tool.on_images({'image-1':image})
    result = json.loads(tool.invoke(json.dumps({'query':'Inspect.','image_ids':['image-1']})).text)
    assert result['answer'] and result['confidence'] is None


def test_service_may_not_substitute_another_image(endpoint):
    state,image,url = endpoint
    state['value']['image_sha256'] = '0'*64
    tool = make_image_analysis_tool(service_url=url);tool.on_images({'image-1':image})
    result = tool.invoke(json.dumps({'query':'Inspect.','image_ids':['image-1']}))
    assert 'different image' in json.loads(result.text)['error'] and not result.evidence_ids


@pytest.mark.parametrize('score',[.01,.99])
def test_agent_receives_score_without_forced_next_action(endpoint,score):
    state,image,url = endpoint
    state['value'] = response(image,score)
    tool = make_image_analysis_tool(service_url=url);tool.on_images({'image-1':image})
    main = FakeModel(calls(call('analyze_images',json.dumps({'query':'Inspect.','image_ids':['image-1']}))),
                     'I will now give my answer.')
    agent = Agent(main,tools=[tool],max_calls=2)
    assert agent.chat('Inspect image-1.') == 'I will now give my answer.'
    tool_message = next(m for m in main.requests[1][0] if m['role']=='tool')
    # AMA appends its existing citeable-evidence footer after the tool JSON.
    assert json.JSONDecoder().raw_decode(tool_message['content'])[0]['confidence'] == score
    assert 'Private visual reasoning.' not in json.dumps(main.requests)
