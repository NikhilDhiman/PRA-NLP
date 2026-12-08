import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['integration','study']);p.add_argument('out');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
root=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_STUDY_20261205T184744Z'); raw=(root/'input.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()=='06fc85a52e782719193803d0be34192d7de61d87c950cc7380dc23fa098b2320'
rows=[json.loads(x) for x in raw.splitlines()]; assert len(rows)==len({r['id'] for r in rows})==50
if a.mode=='integration':
 ids={r['id'] for r in rows};rows=[r for r in map(json.loads,(Path(__file__).resolve().parents[4]/'.pra-local/pra_broader_pilot_20261127/questions.jsonl').read_text().splitlines()) if r['id'] not in ids][:2];assert len(rows)==2
(out/'input.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
for cond in ('E1','E2'):
 original=json.loads((root/(cond+'.json')).read_text());cfg=dict(original,beam_width=4,beam_candidates=4,input_jsonl_path=str(out/'input.jsonl'),sample_size=len(rows)); changed={k for k in cfg if cfg[k]!=original.get(k)};assert changed<= {'beam_width','beam_candidates','input_jsonl_path','sample_size'}; (out/(cond+'wide.json')).write_text(json.dumps(cfg,indent=2)+'\n')
print('Prepared',a.mode,len(rows),'questions; seeds 124,125; E1/E2 width and candidates 4.')
