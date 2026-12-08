"""Fail-closed checks for completed integration/study outputs; not an accuracy selector."""
import json,os,sys,socket,subprocess
from pathlib import Path
os.environ['PRA_ANSWER_POLICY']='last_explicit'
from pra.utils.scoring import extract_predicted_answer
from pra.utils.prompts import PI_THETA_INSTRUCTION
from transformers import AutoTokenizer
root=Path(sys.argv[1]); inputs=[json.loads(x) for x in (root/'input.jsonl').read_text().splitlines()]; expected={r['id']:r for r in inputs}; assert len(expected)==len(inputs) in (2,50)
for c in ('E0','E1','E2'):
 status=dict(x.split('=',1) for x in (root/c/'status.txt').read_text().splitlines()); assert status['launcher']==status['tee']=='0'
 assert (root/c/'gpu_samples.csv').stat().st_size and (root/c/'cpu_user_rss_samples.txt').stat().st_size
cfg={c:json.loads((root/(c+'.json')).read_text()) for c in ('E1','E2')}; assert {k for k in cfg['E1'] if cfg['E1'][k]!=cfg['E2'][k]}=={'one_coherent_step'} and not cfg['E1']['one_coherent_step'] and cfg['E2']['one_coherent_step']
tok=AutoTokenizer.from_pretrained(cfg['E1']['policy_model_path'],local_files_only=True,trust_remote_code=True)
def first_prompt(q,extra):
 opts='\n'.join(f'({k}): {v}' for k,v in q['options'].items());return tok.apply_chat_template([{'role':'system','content':PI_THETA_INSTRUCTION+extra},{'role':'user','content':f"Question: {q['question']}\n{opts}\n\nAnswer:"}],tokenize=False,add_generation_prompt=True)
e0=[json.loads(x) for x in (root/'E0/results/predictions.jsonl').read_text().splitlines()];assert len(e0)==len(expected) and {r['id'] for r in e0}==set(expected)
for r in e0:
 assert r['prediction']==extract_predicted_answer([r['text']]) and r['prompt']==first_prompt(expected[r['id']],'')
for c in ('E1','E2'):
 files=list((root/c/'beam').glob('*/all_medqa_input_outputs.json'));assert len(files)==1
 records=json.loads(files[0].read_text());assert len(records)==len(expected) and {r['q']['id'] for r in records}==set(expected)
 events=[json.loads(x) for x in (root/c/'profile.jsonl').read_text().splitlines()]
 extracts=[e for e in events if e['event']=='step_extraction']; prompts=[e for e in events if e['event']=='policy_prompt']; candidates=[e for e in events if e['event']=='policy_candidate'];assert len(extracts)==len(candidates)>0 and prompts
 for e in extracts:
  assert e['question_id'] in expected and all(k in e for k in ('candidate_index','parent','step','completion_text','extraction_input','stored_step','finish_reason','stop_reason'))
  assert e['extraction_input'].endswith(e['completion_text'])
 byid={r['q']['id']:r for r in records}
 for e in prompts:
  prefix=first_prompt(expected[e['question_id']],' Write exactly one coherent reasoning step per continuation.' if c=='E2' else '')
  if e['step']==0:
   assert e['prompt']==prefix
  else:
   prev=next(h for h in byid[e['question_id']]['history'] if h['action']=='beam_expansion' and h['step']==e['step']-1)
   retained=[x for x in prev['candidates'] if x['survived']]
   parent=retained[e['parent']]
   raw=next(x for x in extracts if x['question_id']==e['question_id'] and x['step']==e['step']-1 and x['candidate_index']==parent['candidate_index'])
   expected_prompt=prefix+'\n\n'+'\n\n'.join(parent['steps'])
   expected_prompt+='\n\n'+raw['pending_header'] if raw['pending_header'] else '\n\n'
   assert e['prompt']==expected_prompt
 assert all(r.get('history') and any(h.get('candidates') for h in r['history'] if h['action']=='beam_expansion') for r in records)
 print(c,'questions',len(records),'prompt calls',len(prompts),'raw candidates',len(extracts))
with socket.socket() as s:s.bind(('127.0.0.1',8400))
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
assert not active, 'GPU compute processes remain: '+active
print('Verified status, input coverage, reconstructed prompts, candidate tracing, raw completions, resource samples, reward port and GPU-process cleanup. Review GPU memory and logs for resource fit.')
