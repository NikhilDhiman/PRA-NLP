"""Same-pool clipping audit; no model calls or changes to scores."""
import json,math,sys,statistics
from pathlib import Path
r=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
rows=json.loads(next((r/'run/beam').glob('*/all_medqa_input_outputs.json')).read_text()); events=[json.loads(x) for x in (r/'run/profile.jsonl').read_text().splitlines()]; parses=[e for e in events if e['event']=='reward_parse']; values=[]; pools=[]; errors=[]
for q in rows:
 for h in q['history']:
  if h['action']!='beam_expansion':continue
  cand=h.get('candidates');assert cand, 'candidate tracing missing'
  for x in cand:
   hist=x['quality_rewards'];assert hist and len(hist)==len(x['steps']);values.append(hist[-1]);raw=sum(hist)
   if not math.isfinite(raw) or not math.isclose(raw,x['cumulative_score'],rel_tol=1e-10,abs_tol=1e-10) or not math.isclose(raw,x['search_score'],rel_tol=1e-10,abs_tol=1e-10):errors.append({'id':q['q']['id'],'step':h['step'],'candidate':x['candidate_index'],'reason':'raw score mismatch or nonfinite'})
  if any(not math.isfinite(v) for x in cand for v in x['quality_rewards']):continue
  B=h['num_beams_kept']; raw=sorted(cand,key=lambda x:(-sum(x['quality_rewards']),x['candidate_index'])); clipped=sorted(cand,key=lambda x:(-sum(min(.95,max(.05,v)) for v in x['quality_rewards']),x['candidate_index']))
  expected={x['candidate_index'] for x in raw[:B]};observed={x['candidate_index'] for x in cand if x['survived']}
  if expected!=observed:errors.append({'id':q['q']['id'],'step':h['step'],'reason':'survivor mismatch'})
  score=lambda x:sum(min(.95,max(.05,v)) for v in x['quality_rewards'])
  tie=B<len(clipped) and score(clipped[B-1])==score(clipped[B]); pools.append({'id':q['q']['id'],'step':h['step'],'raw_survivors':[x['candidate_index'] for x in raw[:B]],'clipped_survivors':[x['candidate_index'] for x in clipped[:B]],'changed':expected!={x['candidate_index'] for x in clipped[:B]},'clipped_boundary_tie':tie,'candidate_scores':[{'candidate':x['candidate_index'],'raw_rewards':x['quality_rewards'],'raw':sum(x['quality_rewards']),'clipped':score(x)} for x in cand]})
finite=[v for v in values if math.isfinite(v)];data={'questions':len(rows),'candidate_rewards':len(values),'finite_count':len(finite),'nonfinite':len(values)-len(finite),'min':min(finite) if finite else None,'max':max(finite) if finite else None,'mean':statistics.mean(finite) if finite else None,'median':statistics.median(finite) if finite else None,'below_005':sum(v<.05 for v in finite),'above_095':sum(v>.95 for v in finite),'outside_0_1':sum(not 0<=v<=1 for v in finite),'pools':len(pools),'changed_pools':sum(x['changed'] for x in pools),'boundary_ties':sum(x['clipped_boundary_tie'] for x in pools),'changed_with_boundary_tie':sum(x['changed'] and x['clipped_boundary_tie'] for x in pools),'reconstruction_errors':errors,'reward_parse_events':len(parses),'quality_fallback':sum(e['quality_fallback'] for e in parses),'dependency_fallback':sum(e['dependency_fallback'] for e in parses),'raw_text_parse_failure':sum(e['raw_parse_failed'] for e in parses),'examples':[x for x in pools if x['changed'] or x['clipped_boundary_tie']][:10]}
(out/'summary.json').write_text(json.dumps(data,indent=2)+'\n');(out/'pools.json').write_text(json.dumps(pools,indent=2)+'\n')
if errors or data['nonfinite']:raise SystemExit('Reconstruction errors or nonfinite values; inspect audit before using replay.')
print(json.dumps({k:v for k,v in data.items() if k not in ('examples','reconstruction_errors')},indent=2))
