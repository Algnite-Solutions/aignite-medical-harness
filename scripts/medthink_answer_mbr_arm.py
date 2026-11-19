"""Actual Agent treatment matched to the completed joint-visual control."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
from medthink_joint_context import JointCaseContextAppMixin
from medthink_optimization_data import OptimizationAppMixin
from ama.answer_mbr_tools import AnswerConfidenceMBRApp

SHARED=('src/ama/image_service.py','src/ama/image_analysis_tools.py','src/ama/domain_expert_tools.py',
        'src/ama/image_catalog.py','src/ama/model.py','src/ama/web.py','src/ama/agent.py',
        'src/ama/diagnosis_extraction.py','scripts/medthink_joint_context.py','scripts/medthink_optimization_data.py',
        'scripts/medthink_expert_pass1.py','scripts/medthink_expert_controls.py')
W=Path('/Users/rongcanpei/Documents/ChatGPT/agent-GPU')

def prepare(master,project):
    master,project=Path(master).resolve(),Path(project).resolve();control=master/'arms/agent_no_confidence'
    assert base.read(control/'progress.json')['status']=='completed'
    preflight=W/'modality-confidence-experts/integration/answer_mbr_v1/preflight'
    assert base.read(preflight/'progress.json')['status']=='completed'
    assert all(r['valid_reviews']==4 for r in base.read(preflight/'summary.json').values())
    root=master/'arms/answer_mbr_agent';root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(control/'snapshot',root/'snapshot');shutil.copy2(master/'cases.json',root/'cases.json')
    shutil.copy2(project/'src/ama/answer_mbr_tools.py',root/'snapshot/src/ama/answer_mbr_tools.py')
    for name in ('medthink_answer_mbr_arm.py','medthink_joint_agent_development.py'):
        shutil.copy2(project/'scripts'/name,root/'snapshot/scripts'/name)
    hashes={p:base.sha(control/'snapshot'/p) for p in SHARED}
    assert all(base.sha(root/'snapshot'/p)==v for p,v in hashes.items())
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}));identities={};configs={}
    expected=base.read(master/'shared_visual_backend_identities.json')
    for index,(vision,decision) in enumerate(((18206,18207),(18306,18307))):
        for port in (vision,decision):
            with op.open(f'http://127.0.0.1:{port}/health',timeout=15) as response:health=json.load(response)
            if port==vision:assert health['service_version']=='domain-confidence-joint-context-v1.1'
            else:assert health['version']=='diagnostic-answer-confidence-mbr-v1' and health['review_count']==4
            assert health['artifact_identity']==expected[str(vision)]['artifact_identity'];identities[str(port)]=health
        config=base.read(control/f'ama-{index}.json');config['evidence_aggregation_service']={'base_url':f'http://127.0.0.1:{decision}'}
        base.write_json(root/f'ama-{index}.json',config);configs[f'ama-{index}.json']=base.sha(root/f'ama-{index}.json')
        if index==0:base.write_json(root/'ama.json',config)
    manifest={**base.read(control/'experiment.json'),'created_at':base.now(),'arm':'answer_mbr_agent',
        'snapshot_sha256':base.tree(root/'snapshot'),'cases_sha256':base.sha(root/'cases.json'),'config_sha256':base.sha(root/'ama.json'),
        'gateway_config_sha256':configs,'decision_backend':'Answer-specific confidence MBR; four independent complete diagnostic checks cached per trajectory/context',
        'shared_visual_core_sha256':hashes,'mbr_preflight_summary_sha256':base.sha(preflight/'summary.json'),
        'scoring_plan':'Generate with the same frozen v4 extractor as the control; then uniformly rescore all3 arms with explicit_diagnosis_v5, including final headings. Do not redraw any diagnosis. Shared case/diagnosis judge cache; original outputs retained.'}
    base.write_json(root/'experiment.json',manifest);base.write_json(root/'backend_identities.json',identities)
    base.write_json(root/'progress.json',{'status':'prepared','completed':0,'expected':100,'active':{}})
    base.write_json(master/'shared_visual_fidelity.json',{'matched_files':hashes,'byte_identical':True,'same_images_clinical_context_and_safe_metadata':True,'new_tool_is_only_treatment_capability_addition':True,'original_direct_generations_reused':True,'validation_used':False})
    return root

def run(root):
    root=Path(root).resolve();manifest=base.read(root/'experiment.json')
    assert manifest['arm']=='answer_mbr_agent'
    assert all(base.sha(root/'snapshot'/p)==v for p,v in manifest['shared_visual_core_sha256'].items())
    class App(JointCaseContextAppMixin,OptimizationAppMixin,AnswerConfidenceMBRApp):pass
    from medthink_joint_agent_development import run_control
    run_control(root,app_class=App,model_class=base.RecordedModel)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--out',type=Path,required=True);p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args()
    if a.action=='prepare':print(prepare(a.out,a.project))
    else:run(a.out)
