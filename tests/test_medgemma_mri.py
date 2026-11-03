import hashlib
import json
import pytest
np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from pydantic import ValidationError
from ama.medgemma_mri.schema import ReadRequest, Entry
from ama.medgemma_mri.engine import Engine
from ama.medgemma_mri.volume import prepare

class Fake:
    revision = 'fake-test-only'
    def answer(self, images, request, indices):
        assert len(images)==len(indices)
        return 'Synthetic observation; no clinical interpretation.'

@pytest.fixture
def fixture(tmp_path):
    path = tmp_path/'volume.nii'
    nib.save(nib.Nifti1Image(np.arange(120,dtype=np.float32).reshape(4,5,6), np.eye(4)), path)
    entry = Entry(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    engine = Engine(tmp_path, {'case':{'T2':entry.model_dump()}}, Fake())
    return tmp_path, entry, engine

@pytest.mark.parametrize('change',[{'slices':0},{'slices':33},{'slices':True},{'question':''},{'question':'x'*2001},{'case_id':'../x'},{'path':'/tmp/x'}])
def test_validation(change):
    with pytest.raises(ValidationError):
        ReadRequest.model_validate(dict(case_id='case',sequence='T2',question='Observe',**{}) | change)

def test_trace(fixture):
    root,entry,engine = fixture
    result = engine.read(ReadRequest(case_id='case', sequence='T2', question='Observe',slices=3))
    assert result.indices == [0,2,5]
    assert result.volume_sha256==entry.sha256
    assert result.clinical_correctness=='not_evaluated'
    assert result.positions_ras_mm[-1]==[0,0,5]
    assert result.evidence_id.startswith('medgemma-mri:')

@pytest.mark.parametrize('case,seq',[('other','T2'),('case','T1')])
def test_binding(fixture,case,seq):
    with pytest.raises(ValueError,match='not_authorized'):
        fixture[2].read(ReadRequest(case_id=case,sequence=seq,question='Observe'))

@pytest.mark.parametrize('path',['../volume.nii','/tmp/volume.nii'])
def test_path(fixture,path):
    root,entry,_ = fixture
    with pytest.raises(ValueError,match='unsafe'):
        prepare(root, entry.model_copy(update={'path':path}), 3)

def test_digest(fixture):
    root,entry,_=fixture
    with pytest.raises(ValueError,match='digest'):
        prepare(root,entry.model_copy(update={'sha256':'0'*64}),3)

def test_symlink(fixture,tmp_path_factory):
    root,entry,_=fixture
    outside=tmp_path_factory.mktemp('outside')/'outside.nii'
    outside.write_bytes((root/entry.path).read_bytes())
    (root/'link.nii').symlink_to(outside)
    with pytest.raises(ValueError,match='unsafe'):
        prepare(root,entry.model_copy(update={'path':'link.nii'}),3)

def test_api(fixture):
    from fastapi.testclient import TestClient
    from ama.medgemma_mri.service import create_app
    client=TestClient(create_app(fixture[2], 'x'*24))
    body={'case_id':'case','sequence':'T2','question':'Observe'}
    assert client.post('/read',json=body).status_code==401
    assert client.post('/read',json=body,headers={'x-api-key':'x'*24}).status_code==200
    assert client.post('/read',content=b'x'*8193,headers={'x-api-key':'x'*24}).status_code==413

def test_ama(fixture,monkeypatch):
    import ama.medgemma_mri_tools as adapter
    from ama.tools import load_tools
    root,entry,engine=fixture
    binding=root/'binding.json'
    binding.write_text(json.dumps({str(root):{'episode':{'case_id':'case','sequences':['T2']}}}))
    key=root/'key'; key.write_text('x'*24)
    monkeypatch.setenv('MRI_EPISODE_BINDINGS',str(binding))
    monkeypatch.setenv('MRI_KEY_FILE',str(key))
    class Reply:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self,n): return engine.read(ReadRequest(case_id='case',sequence='T2',question='Observe')).model_dump_json().encode()
    class Transport:
        def open(self,*args,**kwargs): return Reply()
    # load_tools uses its own module instance, patch that module after loading.
    tools=load_tools(adapter.__file__,dataset_dir=root,episode_id='episode')
    import sys
    monkeypatch.setattr(sys.modules['_ama_user_tools'],'build_opener',lambda *a:Transport())
    result=tools[0].invoke('{"sequence":"T2","question":"Observe"}')
    assert result.evidence_ids
    assert json.loads(result.text)['source']=='current_mri_model_observation'
    with pytest.raises(ValueError): tools[0].invoke('{"sequence":"T1","question":"Observe"}')

def test_limits_and_errors(fixture,monkeypatch):
    import ama.medgemma_mri.volume as volume
    root,entry,engine=fixture
    monkeypatch.setattr(volume,'MAX_VOXELS',10)
    with pytest.raises(ValueError,match='shape_limit'): prepare(root,entry,3)
    monkeypatch.setattr(volume,'MAX_VOXELS',32_000_000)
    monkeypatch.setattr(volume,'MAX_BYTES',1)
    with pytest.raises(ValueError,match='oversized'): prepare(root,entry,3)

def test_backend_failure(fixture):
    from fastapi.testclient import TestClient
    from ama.medgemma_mri.service import create_app
    class Broken(Fake):
        def answer(self,*args): raise RuntimeError('private details')
    fixture[2].backend=Broken()
    response=TestClient(create_app(fixture[2],'x'*24)).post('/read',json={'case_id':'case','sequence':'T2','question':'Observe'},headers={'x-api-key':'x'*24})
    assert response.status_code==503
    assert 'private' not in response.text
