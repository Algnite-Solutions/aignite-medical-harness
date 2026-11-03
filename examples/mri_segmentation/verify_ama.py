import json,os,time
from pathlib import Path
from ama.agent import Agent
from ama.tools import load_tools
import argparse
parser=argparse.ArgumentParser(description='Exercise real AMA tools against the private service without an external LLM')
parser.add_argument('--episode-id',required=True)
parser.add_argument('--sequence-id',required=True)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
root=args.output_dir.resolve();root.mkdir(parents=True,exist_ok=True,mode=0o700)
tools=load_tools(Path(__file__).with_name('ama_tools.py'),dataset_dir=Path('.'),episode_id=args.episode_id)
class ScriptedModel:
 """Deterministic tool-call driver; no external model is contacted."""
 def complete(self,messages,tools=None):
  if messages[-1]['role']=='user' and isinstance(messages[-1]['content'],str) and messages[-1]['content'].startswith('CALL:'):
   action=json.loads(messages[-1]['content'][5:])
   return {'role':'assistant','content':None,'tool_calls':[{'id':'tool-'+str(time.time_ns()),'type':'function','function':{'name':action['name'],'arguments':json.dumps(action['args'])}}]}
  return {'role':'assistant','content':'Tool response recorded.'}
agent=Agent(ScriptedModel(),tools=tools,max_calls=3)
def invoke(name,args):
 agent.chat('CALL:'+json.dumps({'name':name,'args':args}))
 message=next(m for m in reversed(agent.history) if m['role']=='tool')
 return json.loads(message['content'].split('\nCiteable evidence IDs:')[0])
summary=[]
for task in ['total_mr','liver_lesions_mr']:
 submitted=invoke('mri_segment_submit',{'sequence_id':args.sequence_id,'task':task});job=submitted['job_id']
 print(json.dumps({'task':task,'job_id':job,'status':'submitted'}),flush=True)
 for _ in range(180):
  result=invoke('mri_segment_status',{'job_id':job})
  if result.get('status') not in {'queued','running'}:break
  time.sleep(2)
 else:raise RuntimeError('bounded_poll_timeout')
 assert result.get('execution_status')=='completed',result
 assert agent.evidence_ids
 summary.append({'task':task,'job_id':job,'status':result['status'],'volume_ml':result['volume_ml'],'component_count':result['component_count'],'evidence_ids':sorted(e for e in agent.evidence_ids if job in e),'artifacts':result['artifacts']})
 print(json.dumps(summary[-1]),flush=True)
(root/'summary.json').write_text(json.dumps(summary,indent=2))
(root/'ama-history.json').write_text(json.dumps({'history':agent.history,'evidence_releases':agent.evidence_releases},indent=2))
assert any(isinstance(m.get('content'),list) for m in agent.history), 'preview attachment missing'
print('AMA_REAL_HTTP_AND_PREVIEW_PASS',flush=True)
