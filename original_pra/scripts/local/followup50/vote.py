import json,sys,os
from vote_core import vote
from pathlib import Path
os.environ['PRA_ANSWER_POLICY']='last_explicit'
from pra.utils.scoring import extract_predicted_answer
root=Path(sys.argv[1]); mode=sys.argv[2]; src=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_STUDY_20261205T184744Z/E0/results/predictions.jsonl') if mode=='study' else root/'E0sample1/results/predictions.jsonl'
read=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
inputs=read(root/'input.jsonl'); ids=[r['id'] for r in inputs]; samples=[{r['id']:r for r in read(src)}]+[{r['id']:r for r in read(root/f'E0sample{i}/results/predictions.jsonl')} for i in (2,3)]
assert len(ids)==len(set(ids)) and all(set(ids)<=set(s) for s in samples)
with (root/'self_consistency.jsonl').open('x') as f:
 for q in inputs:
  records=[s[q['id']] for s in samples]; assert all(r['answer_idx']==q['answer_idx'] and r['prediction']==extract_predicted_answer([r['text']]) for r in records)
  answers=[r['prediction'] for r in records]; choice,counts,tie,max_count=vote(answers)
  f.write(json.dumps({'id':q['id'],'reference':q['answer_idx'],'samples':answers,'vote_counts':counts,'prediction':choice,'tie':tie,'support':max_count,'generated_tokens':[r['generated_tokens'] for r in records]})+'\n')
