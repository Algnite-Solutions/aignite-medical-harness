import hashlib
import inspect
import json
from pathlib import Path
import shutil
import urllib.error

import pytest

from scripts import medthink_direct_vlm as direct
from scripts.medthink_batch import score, token_f1, tokens
from ama.web_medthink import short_answer_comparison


@pytest.fixture
def inputs(tmp_path):
    parent=Path(__file__).resolve().parents[1]
    (tmp_path/'frozen_scoring.py').write_text(
        'from collections import Counter\nimport re\nimport unicodedata\n\n' +
        '\n\n'.join(inspect.getsource(fn) for fn in [short_answer_comparison,tokens,token_f1,score]))
    shutil.copy2(parent/'scripts/medthink_direct_vlm.py',tmp_path/'runner.py')
    direct.write(tmp_path/'model_config.json',{'model':'FakeVLM','api_key_env':'TEST_FAKE_VLM_KEY',
        'temperature':1,'max_tokens':32768,'chat_template_kwargs':{'enable_thinking':True}})
    folder=tmp_path/'inputs';folder.mkdir()
    pictures={}
    for index in (1,2):
        path=folder/f'image-{index}.png';path.write_bytes(f'frozen-image-{index}'.encode())
        pictures[str(index)]={'path':str(path.relative_to(tmp_path)),'sha256':direct.sha(path)}
    direct.write(folder/'cases.json',[{'id':'case-1','case':{'question':'SAFE_QUESTION','clinical_history':'SAFE_HISTORY',
        'is_longitudinal':False,'imaging_findings':'FINDINGS_LEAK'},
        'reference':{'correct_answer_text':'Beta','discussion':'DISCUSSION_LEAK'},'images':pictures}])
    manifest={'case_ids':['case-1'],'repeats':8,'expected_runs':8,'system_prompt':direct.SYSTEM,
        'transport_attempts':3,'request_timeout_seconds':600,'endpoints':['http://fake/v1/chat/completions'],
        'source_files_sha256':{name:direct.sha(tmp_path/name) for name in ['runner.py','frozen_scoring.py','model_config.json']},
        'input_sha256':{p.name:direct.sha(p) for p in folder.iterdir()}}
    direct.write(tmp_path/'experiment.json',manifest)
    return direct.Inputs(tmp_path)


def reply(content='## Final diagnosis: Beta',finish='stop'):
    return json.dumps({'choices':[{'message':{'role':'assistant','content':content,'reasoning_content':'Recorded reasoning.'},
        'finish_reason':finish}],'usage':{'completion_tokens':31}}).encode()


def test_direct_pixels_complete_allowlist_and_resume_never_resamples(inputs,monkeypatch):
    requests=[]
    def fake(endpoint,raw,timeout,token):
        body=json.loads(raw);requests.append(body)
        assert 'tools' not in body and 'tool_choice' not in body
        assert body['chat_template_kwargs']['enable_thinking']
        assert [m['role'] for m in body['messages']]==['system','user']
        assert sum(p['type']=='image_url' for p in body['messages'][1]['content'])==2
        assert all(word not in raw.decode() for word in ['FINDINGS_LEAK','DISCUSSION_LEAK','Beta'])
        return reply()
    monkeypatch.setattr(direct,'request',fake)
    pool=direct.Pool(inputs.manifest['endpoints'])
    result=direct.run_job(inputs,pool,'case-1',1)
    assert result['f1']==1 and result['image_count']==2 and not result['tools_supplied']
    saved=(inputs.root/'cases/case-1/repeat-01/result.json').read_bytes()
    again=direct.run_job(inputs,pool,'case-1',1)
    assert again==result and len(requests)==1
    assert saved==(inputs.root/'cases/case-1/repeat-01/result.json').read_bytes()
    folder=inputs.root/'cases/case-1/repeat-01/attempt-01'
    import gzip
    recorded=json.loads(gzip.decompress((folder/'request.json.gz').read_bytes()))
    assert recorded==requests[0]
    assert 'Recorded reasoning.' in (folder/'trace.jsonl').read_text()


def test_transport_retries_but_not_returned_bad_answers(inputs,monkeypatch):
    calls=[]
    def flaky(*args):
        calls.append(1)
        if len(calls)==1:raise urllib.error.URLError('temporary')
        return reply()
    monkeypatch.setattr(direct,'request',flaky)
    monkeypatch.setattr(direct.time,'sleep',lambda _:None)
    pool=direct.Pool(inputs.manifest['endpoints'])
    result=direct.run_job(inputs,pool,'case-1',1)
    assert result['f1']==1 and len(result['attempts'])==2 and len(calls)==2
    def empty(*args):calls.append(1);return reply(None)
    monkeypatch.setattr(direct,'request',empty)
    failed=direct.run_job(inputs,pool,'case-1',2)
    assert failed['failure']=='failed' and failed['f1']==0 and len(failed['attempts'])==1
    assert len(calls)==3
    monkeypatch.setattr(direct,'request',lambda *_:pytest.fail('Regenerated returned answer'))
    assert direct.run_job(inputs,pool,'case-1',2)==failed


def test_token_truncation_is_retained_as_zero_without_resampling(inputs,monkeypatch):
    calls=[]
    def truncated(*args):calls.append(1);return reply('Final diagnosis: Beta','length')
    monkeypatch.setattr(direct,'request',truncated)
    result=direct.run_job(inputs,direct.Pool(inputs.manifest['endpoints']),'case-1',1)
    assert len(calls)==1 and result['f1']==0 and result['failure']=='failed'
    assert result['attempts'][0]['finish_reason']=='length'
    assert (inputs.root/'cases/case-1/repeat-01/attempt-01/response.json').exists()
    stats=direct.aggregate(inputs.manifest,[result])
    assert stats['avg_at_8_f1'] is None and stats['cases'][0]['avg_at_8_f1'] is None
    finished=[{**result,'repeat':i,'f1':1 if i==1 else 0} for i in range(1,9)]
    assert direct.aggregate(inputs.manifest,finished)['avg_at_8_f1']==.125
