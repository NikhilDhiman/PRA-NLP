import json,sys,hashlib
from pathlib import Path
mode,out,variant=sys.argv[1:];assert mode in ('integration','study') and variant in ('clipped','no_evidence');root=Path(out);root.mkdir(parents=True,exist_ok=False)
base=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs');archive=base/('PRA_ARCHIVE_INTEGRATION_20261208T000000Z' if mode=='integration' else 'PRA_ARCHIVE_STUDY_20261208T000000Z');raw=(archive/'input.jsonl').read_bytes();data=[json.loads(x) for x in raw.splitlines()];assert len(data)==len({x['id'] for x in data})==(2 if mode=='integration' else 50)
if mode=='study':assert hashlib.sha256(raw).hexdigest()=='06fc85a52e782719193803d0be34192d7de61d87c950cc7380dc23fa098b2320'
(root/'input.jsonl').write_bytes(raw);old=json.loads((archive/'archive.json').read_text());cfg=dict(old,input_jsonl_path=str(root/'input.jsonl'))
if variant=='clipped':cfg['beam_final_selection']='clipped_cumulative'
else:cfg['no_evidence']=True
(root/'archive.json').write_text(json.dumps(cfg,indent=2)+'\n')
