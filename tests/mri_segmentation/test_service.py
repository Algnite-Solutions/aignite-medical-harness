import time
import json
import numpy as np
import nibabel as nib
import pytest
from fastapi.testclient import TestClient
from examples.mri_segmentation.core import load, measure, resolve, cache_key
from examples.mri_segmentation.service import create_app

def save(path, data, affine=None):
    img = nib.Nifti1Image(data.astype('float32'), np.diag([2,3,4,1]) if affine is None else affine)
    img.header.set_xyzt_units('mm')
    nib.save(img,path)

@pytest.fixture
def volume(tmp_path):
    p=tmp_path/'source.nii.gz'; save(p,np.arange(125).reshape(5,5,5)); return p

def test_measure(volume,tmp_path):
    a=np.zeros((5,5,5)); a[0,0,0]=a[1,1,1]=a[4,4,4]=1
    p=tmp_path/'mask.nii.gz'; save(p,a)
    result=measure(volume,p,tmp_path)
    assert result['volume_ml']==pytest.approx(.072)
    assert result['component_count']==2
    assert (tmp_path/'crop.nii.gz').exists()

def test_empty(volume,tmp_path):
    p=tmp_path/'mask.nii.gz'; save(p,np.zeros((5,5,5)))
    r=measure(volume,p,tmp_path)
    assert r['status']=='empty_mask' and r['volume_ml']==0 and r['crop_bounds'] is None

def test_geometry(volume,tmp_path):
    p=tmp_path/'mask.nii.gz'; save(p,np.ones((5,5,5)),np.eye(4))
    with pytest.raises(ValueError,match='geometry'): measure(volume,p,tmp_path)

@pytest.mark.parametrize('shape',[(3,3),(3,3,3,2)])
def test_dimensions(tmp_path,shape):
    p=tmp_path/'bad.nii.gz'; save(p,np.zeros(shape))
    with pytest.raises(ValueError): load(p)

def test_escape(tmp_path,volume):
    root=tmp_path/'root'; root.mkdir(); (root/'link').symlink_to(volume)
    for name in ['../source.nii.gz','link']:
        with pytest.raises(ValueError): resolve(root,name)

def test_cache():
    base=cache_key('source','total_mr','weights','T2')
    assert len({base,cache_key('changed','total_mr','weights','T2'),cache_key('source','total_mr','new','T2'),cache_key('source','liver_lesions_mr','weights','T2')})==4

def test_jobs(volume,tmp_path):
    calls=[]
    def runner(source,directory,task):
        calls.append(task)
        if task=='liver_lesions_mr': raise RuntimeError('private patient detail')
        save(directory/'liver.nii.gz',np.ones((5,5,5)))
    app=create_app(tmp_path,tmp_path/'out',{'c':{'s':{'path':volume.name,'modality':'MR','sequence':'T2'}}},'x'*32,'a'*64,runner)
    client=TestClient(app); headers={'Authorization':'Bearer '+'x'*32}
    assert client.post('/jobs',json={}).status_code in [401,422]
    def run(task):
        r=client.post('/jobs',headers=headers,json=dict(case_id='c',sequence_id='s',task=task)); assert r.status_code==202
        job=r.json()['job_id']
        for _ in range(200):
            result=client.get('/jobs/'+job,headers=headers).json()
            if result['status'] not in ['queued','running']: return job,result
            time.sleep(.01)
        pytest.fail('worker timeout')
    job,result=run('total_mr'); assert result['execution_status']=='completed'
    assert client.get('/jobs/'+job+'/artifacts/full.png',headers=headers).status_code==200
    run('total_mr'); assert len(calls)==1
    for _ in range(2):
        _,result=run('liver_lesions_mr'); assert result['status']=='failed'
        assert 'private' not in json.dumps(result)
    assert len(calls)==3

def test_ama_adapter(monkeypatch,tmp_path):
    import sys
    sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'src'))
    from examples.mri_segmentation import ama_tools
    mapping=tmp_path/'map.json'; mapping.write_text(json.dumps({'episode':{'case_id':'c','sequence_ids':['s']}}))
    monkeypatch.setenv('MRI_EPISODE_MAP',str(mapping)); monkeypatch.setenv('MRI_TOKEN','x'*32)
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self,n): return json.dumps(self.payload).encode()
    def fake(req,timeout):
        r=Response(); r.payload={'job_id':'a'*32,'status':'queued'} if req.data else {'status':'empty_mask','execution_status':'completed','task':'total_mr','volume_ml':0,'artifacts':{}}; return r
    class Opener:
        open=staticmethod(fake)
    monkeypatch.setattr(ama_tools,'build_opener',lambda *args:Opener())
    submit,status=ama_tools.make_tools(None,'episode')
    assert 'a'*32 in submit.invoke(json.dumps({'sequence_id':'s','task':'total_mr'})).text
    assert status.invoke(json.dumps({'job_id':'a'*32})).evidence_ids==[]
    with pytest.raises(ValueError): status.invoke('{"job_id":"other"}')
    with pytest.raises(ValueError): submit.invoke('{"sequence_id":"other","task":"total_mr"}')

def test_request_bounds_and_auth(volume,tmp_path):
    app=create_app(tmp_path,tmp_path/'out',{},'x'*32,'a'*64,lambda *args:None)
    client=TestClient(app)
    assert client.get('/health').json()['gpu_concurrency']==1
    assert client.post('/jobs',content=b'x'*4097).status_code==413
    assert client.post('/jobs',json=dict(case_id='c',sequence_id='s',task='total_mr')).status_code==401
    assert client.get('/jobs/unknown').status_code==401
    assert client.get('/jobs/unknown/artifacts/full.png').status_code==401
