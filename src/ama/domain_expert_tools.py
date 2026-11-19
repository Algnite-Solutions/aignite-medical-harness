"""Nine explicit visual-description experts; all scoring runs on servers."""
from ama.image_analysis_tools import ImageAnalyzer, MAX_QUERY_CHARS
from ama.tools import Tool

EXPERTS = {
    'ct': ('CT', 'CT image descriptions'),
    'mri': ('MRI', 'MRI image descriptions'),
    'ultrasound': ('超声', 'ultrasound image descriptions'),
    'xray': ('X光', 'plain radiographs, including chest and skeletal X-rays'),
    'pathology': ('病理', 'histopathology and microscopy images'),
    'nuclear_medicine': ('核医学', 'nuclear medicine image descriptions, including PET'),
    'clinical_photo': ('临床照片', 'clinical photograph descriptions'),
    'endoscopy': ('内镜', 'endoscopic image descriptions'),
    'postprocessing': ('重建／后处理', 'reconstructed, rendered, workflow and postprocessed medical images'),
}
EXPERT_TOOL_NAMES = tuple(domain+'_expert_with_confidence' for domain in EXPERTS)


def is_domain_expert(name):
    return name in EXPERT_TOOL_NAMES


def make_domain_expert_tools(*, service_url=None):
    result = []
    for domain, (_, scope) in EXPERTS.items():
        analyzer = ImageAnalyzer(service_url=service_url, expert_domain=domain)
        result.append(Tool(
            name=domain+'_expert_with_confidence',
            description=(f'Consult the {domain} visual expert for {scope}. Pass one released image ID '
                'and a focused query describing why you need the image. The remote expert reads '
                'one original image using a fixed description prompt and returns answer/analysis '
                '(its image description), confidence (predicted description quality, 0–1 or null), '
                'domain and applicability. The score estimates a reference-guided description-quality '
                'grade; it is not the probability that a diagnosis is correct. The captioner receives '
                'only the image and safe modality metadata, not your query, case history or answer options. '
                'Use the description to answer your question yourself. This tool selects this specific frozen head; '
                'it does not auto-route to another expert. If the supplied image modality differs, '
                'this same expert still returns its confidence, with an advisory mismatch warning. '
                'Use the answer, score and applicability information to choose your own next action. '
                'Null confidence means reasoning or confidence inference was unavailable, not low confidence. '
                'The estimate can be wrong. Each call is independent. Identical requests reuse cached results.'),
            parameters={'type':'object','properties':{
                'query':{'type':'string','minLength':1,'maxLength':MAX_QUERY_CHARS,
                         'description':'Focused image question and any relevant clinical context.'},
                'image_ids':{'type':'array','items':{'type':'string'},'minItems':1,'maxItems':1,
                             'description':'Exactly one released image ID, e.g. ["image-1"].'}},
                'required':['query','image_ids'],'additionalProperties':False},
            handler=analyzer.analyze,on_images=analyzer.release_images,image_delivery='tool_only'))
    return result


def make_tools(dataset_dir=None, episode_id=None):
    return make_domain_expert_tools()
