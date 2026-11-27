import hashlib
import json
from pathlib import Path
from ama.medgemma_mri.schema import Entry, Observation, ReadRequest
from .volume import prepare

class Engine:
    def __init__(self, root, manifest, backend):
        self.root = Path(root)
        self.manifest = {case: {seq: Entry.model_validate(entry) for seq,entry in sequences.items()}
                         for case,sequences in manifest.items()}
        self.backend = backend

    def read(self, request: ReadRequest):
        try:
            entry = self.manifest[request.case_id][request.sequence]
        except KeyError:
            raise ValueError('case_sequence_not_authorized') from None
        images, provenance = prepare(self.root, entry, request.slices)
        answer = self.backend.answer(images, request, provenance['indices'])
        identity = json.dumps([request.model_dump(), provenance, self.backend.revision, answer], sort_keys=True)
        return Observation(request=request, evidence_id='medgemma-mri:'+hashlib.sha256(identity.encode()).hexdigest(),
                           model_revision=self.backend.revision, raw_answer=answer, **provenance)

class TransformersBackend:
    def __init__(self, model_dir, revision):
        import re
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        if not re.fullmatch('[a-f0-9]{40}', revision):
            raise ValueError('Require pinned upstream commit revision')
        self.revision = 'google/medgemma-1.5-4b-it@'+revision
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(model_dir, local_files_only=True,
            torch_dtype=torch.bfloat16, device_map='cuda').eval()

    def answer(self, images, request, indices):
        import torch
        content = [{'type':'text','text': 'Describe only visible MRI observations. These are sampled axial slices, not the full volume. Sequence: '+request.sequence}]
        for image, index in zip(images,indices):
            content.extend([{'type':'image','image':image},{'type':'text','text':f'SLICE canonical index {index}'}])
        content.append({'type':'text','text':request.question})
        inputs = self.processor.apply_chat_template([{'role':'user','content':content}],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt')
        length = inputs['input_ids'].shape[-1]
        if length + 512 > min(32768, self.model.config.text_config.max_position_embeddings):
            raise ValueError('context_limit')
        with torch.inference_mode():
            outputs = self.model.generate(**inputs.to(self.model.device, dtype=torch.bfloat16),
                do_sample=False, max_new_tokens=512, max_time=120)
        return self.processor.decode(outputs[0,length:], skip_special_tokens=True)
