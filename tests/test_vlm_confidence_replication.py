import importlib.util,json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('replication',Path(__file__).resolve().parents[1]/'scripts/medthink_vlm_confidence_replication.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

def test_judge_keeps_reference_prompt_and_retries_only_failed_scoring():
 class Provider:
  def __init__(self):self.calls=[]
  def complete(self,history,**options):
   self.calls.append((history,options))
   body='invalid' if len(self.calls)==1 else json.dumps({'label':'equivalent','explanation':'Same diagnosis.','reference_quote':''})
   return {'message':{'content':body},'finish_reason':'stop'}
 p=Provider();row={'case':{'clinical_history':'history','imaging_findings':'finding'},'reference':{'correct_answer_text':'disease','discussion':'discussion'}}
 result=M.judge('0','disease',row,p)
 assert result['score']==1 and len(p.calls)==2
 assert [options['extra']['max_tokens']for _,options in p.calls]==[32768,65536]
 assert all(options['role']=='reference_judge'for _,options in p.calls)
 assert p.calls[0][0][0]['content']==M.B.J.SYSTEM
 assert 'probability_correct'not in p.calls[0][0][1]['content']

def test_generated_missing_diagnosis_is_not_regenerated(tmp_path):
 class Provider:
  calls=0
  def complete(self,*args,**kwargs):
   self.calls+=1
   return {'message':{'content':None,'reasoning_content':'diagnosis in private reasoning'},'finish_reason':'stop'}
 p=Provider()
 with pytest.raises(ValueError,match='No final content'):M.sample(0,[],p,tmp_path)
 assert p.calls==1

def test_existing_answer_is_reused_only_within_new_run(tmp_path):
 class Provider:
  def complete(self,*args,**kwargs):raise AssertionError('No resampling')
 (tmp_path/'answer-00.json').write_text(json.dumps({'answer':'disease'}))
 assert M.sample(0,[],Provider(),tmp_path)=={'answer':'disease'}
