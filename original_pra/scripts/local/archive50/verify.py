import json,sys,os,socket,subprocess
from pathlib import Path
os.environ['PRA_ANSWER_POLICY']='last_explicit'
from pra.utils.scoring import extract_predicted_answer
root=Path(sys.argv[1]);n=int(sys.argv[2]);inp=[json.loads(x) for x in (root/'input.jsonl').read_text().splitlines()];ref={x['id']:x['answer_idx'] for x in inp};assert len(inp)==len(ref)==n
status=dict(x.split('=',1) for x in (root/'run/status.txt').read_text().splitlines());assert status['launcher']==status['tee']=='0'; f=list((root/'run/beam').glob('*/all_medqa_input_outputs.json'));assert len(f)==1;rows=json.loads(f[0].read_text());assert len(rows)==n and {x['q']['id']:x['q']['answer_idx'] for x in rows}==ref
cfg=json.loads((root/'archive.json').read_text());summary=json.loads((f[0].parent/'summary.json').read_text());assert cfg['beam_completed_policy']=='archive' and all(summary['args'].get(k)==v for k,v in cfg.items() if k!='trace_dir');assert summary['args']['trace_dir']==str(root/'run/beam')
assert all('num_archived_beams' in x and 'selected_from_archive' in x and any(h.get('candidates') for h in x['history'] if h['action']=='beam_expansion') for x in rows)
assert summary['correct']==sum(extract_predicted_answer(x['steps'])==x['q']['answer_idx'] for x in rows)
events=[json.loads(x) for x in (root/'run/profile.jsonl').read_text().splitlines()]; assert sum(x['event']=='policy_candidate' for x in events)==sum(x['event']=='step_extraction' for x in events)>0
if cfg.get('no_evidence'):
 assert not any(x['event'] in ('retrieval_batch','retrieval_workload','retriever_token_lengths') for x in events)
 prompts=[x for x in events if x['event']=='empty_evidence_reward_prompt']
 assert len(prompts)==sum(x['event']=='reward_request' for x in events)>0
 assert all(x['document_count']==0 and '=== DOCUMENTS ===' not in x['messages'][1]['content'] for x in prompts)
 assert all(not any(h['action']=='search' for h in r['history']) for r in rows)
assert (root/'run/gpu_samples.csv').stat().st_size and (root/'run/cpu_user_rss_samples.txt').stat().st_size
with socket.socket() as s:s.bind(('127.0.0.1',8400))
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
print('Verified',n,'IDs, labels, config, archive fields, traces, status, prompt records and cleanup; inspect archive behavior and sampled resource fit.')
