import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['integration','study']);p.add_argument('out');a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=False)
r=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_FOLLOWUP_STUDY_20261205T214800Z');raw=(r/'input.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()=='06fc85a52e782719193803d0be34192d7de61d87c950cc7380dc23fa098b2320'; data=[json.loads(x) for x in raw.splitlines()];assert len(data)==len({x['id'] for x in data})==50
if a.mode=='integration':
 ids={r['id'] for r in data};data=[x for x in map(json.loads,(Path(__file__).resolve().parents[4]/'.pra-local/pra_broader_pilot_20261127/questions.jsonl').read_text().splitlines()) if x['id'] not in ids][:2];assert len(data)==2
(o/'input.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data)); old=json.loads((r/'E2wide.json').read_text()); c=dict(old,beam_completed_policy='archive',input_jsonl_path=str(o/'input.jsonl'),sample_size=len(data));assert {k for k in c if c[k]!=old[k]} <= {'beam_completed_policy','input_jsonl_path','sample_size'};(o/'archive.json').write_text(json.dumps(c,indent=2)+'\n')
