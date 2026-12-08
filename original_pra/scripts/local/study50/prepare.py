"""Create unique run configs and pilot input; no GPU access or generation."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['integration','study']);p.add_argument('directory');a=p.parse_args()
out=Path(a.directory);out.mkdir(parents=True,exist_ok=False)
repo=Path(__file__).resolve().parents[4]; study=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_EXPLORATORY_50_20261205'); frozen=study/'questions.jsonl';raw=frozen.read_bytes();assert hashlib.sha256(raw).hexdigest()=='06fc85a52e782719193803d0be34192d7de61d87c950cc7380dc23fa098b2320'
questions=[json.loads(x) for x in raw.splitlines()]; assert len(questions)==50 and len({r['id'] for r in questions})==50
if a.mode=='integration':
 pilot=[json.loads(x) for x in (repo/'.pra-local/pra_broader_pilot_20261127/questions.jsonl').read_text().splitlines()];ids={x['id'] for x in questions}; questions=[x for x in pilot if x['id'] not in ids][:2];assert len(questions)==2 and len({x['id'] for x in questions})==2
(out/'input.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in questions))
config=json.loads((study/'E1_DRAFT.yaml').read_text());cache=Path('/data/nikhildhiman/PRA/outputs/local_setup/hf_cache/hub')
config.update(input_jsonl_path=str(out/'input.jsonl'),sample_size=len(questions),policy_model_path=str(cache/'models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554'),reward_model_path=str(cache/'models--process-reward-agents--qwen3-4b-pra-reward-v1.0/snapshots/915fdca757c69372d3cf554a209ca4235e0c5c01'),trace_dir='${PRA_DIAG_OUTPUT}/beam')
for name,flag in [('E1',False),('E2',True)]:
 c=dict(config,one_coherent_step=flag);(out/(name+'.json')).write_text(json.dumps(c,indent=2)+'\n')
