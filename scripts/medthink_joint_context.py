"""Shared opt-in multi-view context; no source references or diagnoses are sent."""
import json
from pathlib import Path
from ama.domain_expert_tools import is_domain_expert
from ama.image_catalog import safe_image_metadata
from ama.web_medthink import ANSWER_INSTRUCTION
from medthink_optimization_data import ContextualImageClient

class JointCaseImageClient:
    def __init__(self,delegate,session):
        self.delegate=delegate.delegate if isinstance(delegate,ContextualImageClient) else delegate
        self.session=session;self.base_url=self.delegate.base_url

    def analyze(self,query,image_id,path,*,expert_domain=None):
        initial=json.loads((self.session.recorder.run_dir/'initial_request.json').read_text())['payload']
        message=next(m for m in initial['messages'] if m['role']=='user');content=message['content']
        clinical=content if isinstance(content,str) else next(p['text'] for p in content if p.get('type')=='text')
        clinical=clinical.replace('\n\n'+ANSWER_INSTRUCTION,'')
        context=[{'image_id':key,'file':image['file'],'image_metadata':safe_image_metadata(image)}
                 for key,image in self.session.images.items() if key!=image_id]
        return self.delegate.analyze(query,image_id,path,expert_domain=expert_domain,clinical_context=clinical,
            image_metadata=safe_image_metadata(self.session.images.get(image_id,{})),context_images=context)

class JointCaseContextAppMixin:
    def create_session(self,payload):
        initial=super().create_session(payload);session=self.sessions[initial['id']]
        for name,tool in session.agent.tools.items():
            if not is_domain_expert(name):continue
            analyzer=tool.on_images.__self__;analyzer.service=JointCaseImageClient(analyzer.service,session)
            tool.description+=(' All original case images are supplied automatically as context. '
                'image_ids still specifies one primary view for the focused query; returned context IDs '
                'identify the additional views actually supplied. Context from other images can be misinterpreted.')
        session.recorder.manifest['visual_context_flow']='Shared joint-context profile: original clinical input, primary image, all other original case images, and controlled modality/submodality only. No findings, captions, titles, body-part hints or reference diagnosis. Both Agent arms use this capability identically.'
        session._save_manifest();session.recorder.history(session.agent,episode_id='session')
        return session.snapshot()
