"""Only case metadata persists on the Mac; source images remain on both hosts."""
from collections import OrderedDict
import copy
import hashlib
import json
from pathlib import Path
import threading
import urllib.request
from ama.web_medthink import MedThinkDataset,MedThinkLab,ANSWER_INSTRUCTION
from ama.image_catalog import safe_image_metadata
from ama.domain_expert_tools import is_domain_expert


class OptimizationDataset(MedThinkDataset):
    def __init__(self,metadata,endpoints,split):
        super().__init__(metadata)
        all_rows=json.loads(self.path.read_text());self.source={r['case_id']:r for r in all_rows if r['split']==split}
        if not self.source:raise ValueError('No cases for requested partition')
        self.partition=split;self.endpoints=[e.rstrip('/') for e in endpoints]
        self.case_locks={key:threading.Lock() for key in self.source}
        self.index=[{'id':key,'number':int(key.rsplit('-',1)[-1]),'title':r['row']['title'],
                     'clinical_history':r['row'].get('CLINICAL_HISTORY') or '',
                     'image_count':len(r['images']),'is_longitudinal':bool(r['row'].get('is_longitudinal'))}
                    for key,r in self.source.items()]

    def _load(self):pass

    def row(self,case_id):
        if case_id not in self.source:raise ValueError('Case is outside the locked optimization partition')
        with self.case_locks[case_id]:
            with self.lock:
                if case_id in self.cache:
                    self.cache.move_to_end(case_id);return self.cache[case_id]
            record=self.source[case_id];row=copy.deepcopy(record['row']);images={x['path']:x for x in record['images']}
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for index in range(1,50):
                path=row.get(f'image_{index:02d}_path')
                if not path:continue
                expected=images[path]['sha256'];errors=[]
                for origin in self.endpoints:
                    try:
                        with opener.open(f'{origin}/v1/cases/{case_id}/images/{index}',timeout=30) as response:
                            raw=response.read(24*1024*1024+1)
                            if response.headers.get('X-Image-SHA256')!=expected:raise ValueError('Remote digest differs')
                        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Image bytes differ from frozen manifest')
                        break
                    except (OSError,ValueError) as exc:errors.append(str(exc))
                else:raise OSError('All verified image sources failed: '+'; '.join(errors))
                row[f'image_{index:02d}']={'bytes':raw,'path':path}
            with self.lock:
                self.cache[case_id]=row
                while len(self.cache)>128:self.cache.popitem(last=False)
            return row


class OptimizationLab(MedThinkLab):
    def start(self,payload):
        report=super().start(payload)
        report['split']='train-derived-'+self.dataset.partition
        session=self.app.sessions[report['id']]
        session.recorder.manifest['source_partition']=report['split']
        session._save_manifest()
        from ama.recorder import write_json
        write_json(self.root/session.id/'report.json',report)
        return report


class OptimizationAppMixin:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.medthink=OptimizationLab(self)

    def create_session(self,payload):
        initial=super().create_session(payload);session=self.sessions[initial['id']]
        for name,tool in session.agent.tools.items():
            if not is_domain_expert(name):continue
            analyzer=tool.on_images.__self__
            analyzer.service=ContextualImageClient(analyzer.service,session)
            tool.description+=' The original clinical input and selected image metadata are supplied automatically.'
        session.recorder.manifest['visual_context_flow']='Original first clinical-input text plus controlled modality/submodality, automatically supplied equally to both Agent arms; no reference findings, captions or diagnoses.'
        session._save_manifest();session.recorder.history(session.agent,episode_id='session')
        return session.snapshot()


class ContextualImageClient:
    def __init__(self,delegate,session):
        self.delegate=delegate;self.session=session;self.base_url=delegate.base_url

    def analyze(self,query,image_id,path,*,expert_domain=None):
        initial=json.loads((self.session.recorder.run_dir/'initial_request.json').read_text())['payload']
        # The first text part is the original question/history, never a tool response.
        message=next(m for m in initial['messages'] if m['role']=='user')
        content=message['content']
        clinical=content if isinstance(content,str) else next(p['text'] for p in content if p.get('type')=='text')
        clinical=clinical.replace('\n\n'+ANSWER_INSTRUCTION,'')
        metadata=safe_image_metadata(self.session.images.get(image_id,{}))
        return self.delegate.analyze(query,image_id,path,expert_domain=expert_domain,
                                     clinical_context=clinical,image_metadata=metadata)
