"""Read-only study provenance audit; fails rather than substitute artifacts."""
import hashlib,json,os,sys
from pathlib import Path
root=Path('/data/nikhildhiman/PRA')
study=root/'outputs/local_setup/suhrid_outputs/PRA_EXPLORATORY_50_20261205'
cache=root/'outputs/local_setup/hf_cache/hub'
models={'policy':('Qwen--Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554'),'reward':('process-reward-agents--qwen3-4b-pra-reward-v1.0','915fdca757c69372d3cf554a209ca4235e0c5c01'),'query':('ncbi--MedCPT-Query-Encoder','d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc'),'cross':('ncbi--MedCPT-Cross-Encoder','71caf65d4927987813984f54c284405a13fcca49')}
def digest(p,algo='sha256'):
 h=hashlib.new(algo)
 with p.open('rb') as f:
  while data:=f.read(16*1024*1024):h.update(data)
 return h.hexdigest()
input_path=study/'questions.jsonl'; input_hash=digest(input_path); assert input_hash=='06fc85a52e782719193803d0be34192d7de61d87c950cc7380dc23fa098b2320'; rows=[json.loads(s) for s in input_path.read_text().splitlines()];assert len(rows)==50 and len({r['id'] for r in rows})==50
result={'input_sha256':input_hash,'n':len(rows),'models':{},'indexes':{}}
for name,(repo,rev) in models.items():
 p=cache/('models--'+repo)/'snapshots'/rev; assert p.is_dir(),str(p)
 verified=[]
 for f in sorted(p.iterdir()):
  if not f.is_file():continue
  assert f.is_symlink(), f'expected content-addressed cache symlink: {f}'
  blob=f.resolve(strict=True); expected=blob.name
  if len(expected)==64: actual=digest(f)
  elif len(expected)==40:
   h=hashlib.sha1(); h.update(f'blob {f.stat().st_size}\0'.encode())
   with f.open('rb') as s:
    while chunk:=s.read(16*1024*1024): h.update(chunk)
   actual=h.hexdigest()
  else:raise ValueError(f'unrecognized blob: {f}')
  assert actual==expected,(str(f),expected,actual)
  verified.append({'file':f.name,'blob':expected,'bytes':f.stat().st_size})
 assert any(x['file']=='config.json' for x in verified) and any(x['file']=='tokenizer_config.json' for x in verified)
 assert any(x['file'].endswith(('.safetensors','.bin')) for x in verified)
 result['models'][name]={'path':str(p),'revision':rev,'files':verified}
idx=root/'data/pra_four_source_20261126_suhrid'; audit=json.loads((idx/'index_audit.json').read_text())
for src in ('cpg','recop','textbooks','statpearls'):
 for filename,expected in zip((src+'.index',src+'_texts.json'),audit[src]['sha256']):
  path=idx/filename; actual=digest(path);assert actual==expected,(filename,actual,expected);result['indexes'][filename]=actual
result['index_audit_sha256']=digest(idx/'index_audit.json')
print(json.dumps(result,indent=2))
