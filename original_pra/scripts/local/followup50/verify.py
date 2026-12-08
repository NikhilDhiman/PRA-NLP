import sys,json,os,socket,subprocess
from pathlib import Path
os.environ['PRA_ANSWER_POLICY']='last_explicit'
from pra.utils.scoring import extract_predicted_answer
from pra.utils.prompts import PI_THETA_INSTRUCTION
from transformers import AutoTokenizer
root=Path(sys.argv[1]); mode=sys.argv[2];inputs=[json.loads(x) for x in (root/'input.jsonl').read_text().splitlines()];expected={r['id']:r['answer_idx'] for r in inputs}; assert len(expected)==len(inputs)==(2 if mode=='integration' else 50)
canonical=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_STUDY_20261205T184744Z')
for c in ('E1','E2'):
 original=json.loads((canonical/(c+'.json')).read_text()); wide=json.loads((root/(c+'wide.json')).read_text())
 assert wide['beam_width']==wide['beam_candidates']==4
 assert {k for k in wide if wide[k]!=original.get(k)} <= {'beam_width','beam_candidates','input_jsonl_path','sample_size'}
for name in (['E0sample1'] if mode=='integration' else [])+['E0sample2','E0sample3','E1wide','E2wide']:
 status=dict(x.split('=',1) for x in (root/name/'status.txt').read_text().splitlines());assert status['launcher']==status['tee']=='0';assert (root/name/'gpu_samples.csv').stat().st_size and (root/name/'cpu_user_rss_samples.txt').stat().st_size
 if name.startswith('E0'):
  rows=[json.loads(x) for x in (root/name/'results/predictions.jsonl').read_text().splitlines()]; assert len(rows)==len(expected) and {r['id']:r['answer_idx'] for r in rows}==expected; assert all(r['prediction']==extract_predicted_answer([r['text']]) for r in rows)
  conf=json.loads((root/name/'results/config.json').read_text()); assert conf['seed']=={'E0sample1':123,'E0sample2':124,'E0sample3':125}[name] and conf['max_tokens']==2048
  if mode=='study':
   original={r['id']:r for r in map(json.loads,(canonical/'E0/results/predictions.jsonl').read_text().splitlines())}
   assert all(r['prompt']==original[r['id']]['prompt'] for r in rows)
 else:
  files=list((root/name/'beam').glob('*/all_medqa_input_outputs.json'));assert len(files)==1; rows=json.loads(files[0].read_text());assert len(rows)==len(expected) and {r['q']['id']:r['q']['answer_idx'] for r in rows}==expected
  summary=json.loads((files[0].parent/'summary.json').read_text()); answers=[extract_predicted_answer(r['steps']) for r in rows]
  assert summary['correct']==sum(a==r['q']['answer_idx'] for a,r in zip(answers,rows)) and summary['no_answer']==sum(a is None for a in answers)
  config=json.loads((root/(name+'.json')).read_text())
  assert all(summary['args'].get(k)==v for k,v in config.items() if k!='trace_dir')
  assert summary['args']['trace_dir']==str(root/name/'beam')
  profile=[json.loads(x) for x in (root/name/'profile.jsonl').read_text().splitlines()];assert sum(e['event']=='policy_candidate' for e in profile)==sum(e['event']=='step_extraction' for e in profile)>0;assert all('completion_text' in e and 'candidate_index' in e for e in profile if e['event']=='step_extraction')
  extracts=[e for e in profile if e['event']=='step_extraction']; byid={r['q']['id']:r for r in rows}; input_rows={r['id']:r for r in inputs}
  tok=AutoTokenizer.from_pretrained(wide['policy_model_path'],local_files_only=True,trust_remote_code=True)
  for e in (e for e in profile if e['event']=='policy_prompt'):
   q=input_rows[e['question_id']]; opts='\n'.join(f'({k}): {v}' for k,v in q['options'].items());extra=' Write exactly one coherent reasoning step per continuation.' if name=='E2wide' else ''
   prompt=tok.apply_chat_template([{'role':'system','content':PI_THETA_INSTRUCTION+extra},{'role':'user','content':f"Question: {q['question']}\n{opts}\n\nAnswer:"}],tokenize=False,add_generation_prompt=True)
   if e['step']:
    prev=next(h for h in byid[e['question_id']]['history'] if h['action']=='beam_expansion' and h['step']==e['step']-1);parent=[x for x in prev['candidates'] if x['survived']][e['parent']]
    raw=next(x for x in extracts if x['question_id']==e['question_id'] and x['step']==e['step']-1 and x['candidate_index']==parent['candidate_index'])
    prompt+='\n\n'+'\n\n'.join(parent['steps']);prompt+='\n\n'+raw['pending_header'] if raw['pending_header'] else '\n\n'
   assert e['prompt']==prompt
votes=list(map(json.loads,(root/'self_consistency.jsonl').read_text().splitlines())); assert len(votes)==len(expected) and len({r['id'] for r in votes})==len(expected)
for row in votes:
 assert row['reference']==expected[row['id']]
with socket.socket() as s:s.bind(('127.0.0.1',8400))
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(), 'GPU process remains'
print('Verified coverage, labels, statuses, raw candidate logs, output parsing, samplers, GPU-process and port cleanup. Inspect logs and memory for resource fit.')
