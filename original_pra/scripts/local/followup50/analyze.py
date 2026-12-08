"""Analyze verified follow-up without generation. Requires numpy and matplotlib."""
import json,csv,sys,os
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.environ['PRA_ANSWER_POLICY']='last_explicit'
from pra.utils.scoring import extract_predicted_answer
root=Path(sys.argv[1]);base=Path('/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_STUDY_20261205T184744Z');out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
questions=[json.loads(x) for x in (base/'input.jsonl').read_text().splitlines()];ids=[x['id'] for x in questions];gold={x['id']:x['answer_idx'] for x in questions};assert len(ids)==len(set(ids))==50 and (root/'input.jsonl').read_bytes()==(base/'input.jsonl').read_bytes()
perwork={}
old=json.loads((base/'analysis_20261205/summary.json').read_text()); rows={r['id']:r for r in csv.DictReader((base/'analysis_20261205/per_question.csv').open())};preds={c:{i:rows[i][c+'_prediction'] or None for i in ids} for c in ('E0','E1','E2')};metrics={c:old['conditions'][c] for c in preds}
status=lambda name:dict(x.split('=',1) for x in (root/name/'status.txt').read_text().splitlines())
def memory(name):
 gpu=defaultdict(int)
 for r in csv.DictReader((root/name/'gpu_samples.csv').open(),skipinitialspace=True):
  try:gpu[r['index']]=max(gpu[r['index']],int(r['memory.used [MiB]'].split()[0]))
  except (ValueError,KeyError):pass
 cpu=[]
 for line in (root/name/'cpu_user_rss_samples.txt').read_text().splitlines():
  x=line.split()
  if len(x)==2 and all(z.isdigit() for z in x):cpu.append(int(x[0]))
 return {'gpu_peak_mib':dict(gpu),'cpu_user_rss_peak_gib':max(cpu)/1024**2 if cpu else None}
for cond in ('E1wide','E2wide'):
 rec=json.loads(next((root/cond/'beam').glob('*/all_medqa_input_outputs.json')).read_text());assert len(rec)==50 and {r['q']['id'] for r in rec}==set(ids);preds[cond]={r['q']['id']:extract_predicted_answer(r['steps']) for r in rec}
 ev=[json.loads(x) for x in (root/cond/'profile.jsonl').read_text().splitlines()]; get=lambda typ:[e for e in ev if e['event']==typ];pc=get('policy_candidate');rs=get('reward_request');rp=get('reward_parse');rq=get('retrieval_batch');work=get('retrieval_workload');lens=get('retriever_token_lengths')
 perwork[cond]={i:{'tokens':0,'candidates':0,'length_stops':0} for i in ids}; q_by_index={r['j']:r['q']['id'] for r in rec}
 for e in pc:
  z=perwork[cond][q_by_index[e['question']]];z['tokens']+=e['generated_tokens'];z['candidates']+=1;z['length_stops']+=e['finish_reason']=='length'
 metrics[cond]={'n':50,'correct':sum(preds[cond][i]==gold[i] for i in ids),'unparsed':sum(preds[cond][i] is None for i in ids),'selected_steps_mean':sum(len(r['steps']) for r in rec)/50,'generated_tokens':sum(x['generated_tokens'] for x in pc),'policy_calls':len(get('policy_prompt')),'policy_batches':len(get('policy_batch')),'raw_candidates':len(pc),'reward_calls':len(rs),'reward_errors':sum(x['status']!='ok' for x in rs),'retrieval_queries':sum(x['queries'] for x in rq),'reranker_pairs':sum(x['reranker_pairs'] for x in work),'length_stops':sum(x['finish_reason']=='length' for x in pc),'quality_fallbacks':sum(x['quality_fallback'] for x in rp),'dependency_fallbacks':sum(x['dependency_fallback'] for x in rp),'raw_reward_text_parse_failures':sum(x['raw_parse_failed'] for x in rp),'query_truncated':sum(x['truncated'] for x in lens if x['encoder']=='query'),'query_inputs':sum(len(x['input_lengths']) for x in lens if x['encoder']=='query'),'cross_truncated':sum(x['truncated'] for x in lens if x['encoder']=='cross'),'cross_inputs':sum(len(x['input_lengths']) for x in lens if x['encoder']=='cross'),'wall_seconds':int(status(cond)['elapsed_seconds']),**memory(cond)}
votes=[json.loads(x) for x in (root/'self_consistency.jsonl').read_text().splitlines()];assert len(votes)==50 and {r['id'] for r in votes}==set(ids);preds['SC']={r['id']:r['prediction'] for r in votes};metrics['SC']={'n':50,'correct':sum(preds['SC'][i]==gold[i] for i in ids),'unparsed':sum(preds['SC'][i] is None for i in ids),'supported_by_at_least_two':sum(r['support']>=2 for r in votes),'ties':sum(r['tie'] for r in votes),'generated_tokens_all_three':sum(sum(r['generated_tokens']) for r in votes),'policy_calls_all_three':150,'reward_calls':0,'retrieval_queries':0,'original_E0_wall_seconds':old['conditions']['E0']['wall_seconds'],'additional_wall_seconds':{str(j):int(status('E0sample'+str(j))['elapsed_seconds']) for j in (2,3)},'original_E0_gpu_peak_mib':old['conditions']['E0']['gpu_peak_mib'],'additional_resources':{str(j):memory('E0sample'+str(j)) for j in (2,3)}}
for j in (2,3):
 r=[json.loads(x) for x in (root/f'E0sample{j}/results/predictions.jsonl').read_text().splitlines()]; metrics['SC'][f'sample{j}_length_stops']=sum(x['finish_reason']=='length' for x in r)
metrics['SC']['sample1_length_stops']=old['conditions']['E0']['length_stops']
comparisons=[('E1','E1wide'),('E2','E2wide'),('E1wide','E2wide'),('E0','SC'),('SC','E1'),('SC','E2'),('SC','E1wide'),('SC','E2wide')];rng=np.random.default_rng(20261205);sample=rng.integers(0,50,size=(20000,50));paired={}
for a,b in comparisons:
 x=np.array([preds[a][i]==gold[i] for i in ids],int);y=np.array([preds[b][i]==gold[i] for i in ids],int);diff=y-x;ci=np.percentile(diff[sample].mean(axis=1),[2.5,97.5]);paired[a+'_vs_'+b]={'both_correct':int(sum((x==1)&(y==1))),'first_only':int(sum((x==1)&(y==0))),'second_only':int(sum((x==0)&(y==1))),'both_incorrect':int(sum((x==0)&(y==0))),'difference_second_minus_first':float(diff.mean()),'paired_bootstrap_95ci':ci.tolist()}
vote_by_id={r['id']:r for r in votes}
with (out/'per_question.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['id','reference']+[c+'_prediction' for c in preds]+[c+'_correct' for c in preds]+['SC_samples','SC_vote_counts','SC_tie','SC_support','E1wide_tokens','E1wide_candidates','E1wide_length_stops','E2wide_tokens','E2wide_candidates','E2wide_length_stops']);w.writeheader();w.writerows({'id':i,'reference':gold[i],**{c+'_prediction':preds[c][i] for c in preds},**{c+'_correct':int(preds[c][i]==gold[i]) for c in preds},'SC_samples':json.dumps(vote_by_id[i]['samples']),'SC_vote_counts':json.dumps(vote_by_id[i]['vote_counts']),'SC_tie':vote_by_id[i]['tie'],'SC_support':vote_by_id[i]['support'],**{c+'_'+k:v for c in ('E1wide','E2wide') for k,v in perwork[c][i].items()}} for i in ids)
(out/'summary.json').write_text(json.dumps({'metrics':metrics,'comparisons':paired,'bootstrap_replicates':20000,'bootstrap_seed':20261205},indent=2)+'\n')
fig,ax=plt.subplots(figsize=(9,4));names=list(preds);vals=[sum(preds[c][i]==gold[i] for i in ids) for c in names];bars=ax.bar(names,vals,color=['#476b8e','#cf7939','#39866b','#b68b4d','#6b5594','#4c9292']);ax.bar_label(bars);ax.set_ylim(0,55);ax.set_ylabel('Correct out of 50');ax.set_title('Exploratory matched-question comparison');fig.tight_layout();fig.savefig(out/'accuracy.png',dpi=220);fig.savefig(out/'accuracy.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,6)); labels=list(paired); delta=np.array([v['difference_second_minus_first']*100 for v in paired.values()]); ci=np.array([v['paired_bootstrap_95ci'] for v in paired.values()])*100; y=np.arange(len(labels));ax.errorbar(delta,y,xerr=np.array([delta-ci[:,0],ci[:,1]-delta]),fmt='o',capsize=3,color='#325d79');ax.axvline(0,color='grey',lw=1);ax.set_yticks(y,[x.replace('_vs_',' → ') for x in labels]);ax.invert_yaxis();ax.set_xlabel('Accuracy difference: second − first (percentage points)');ax.set_title('Paired bootstrap 95% intervals (n=50)');fig.tight_layout();fig.savefig(out/'paired_differences.png',dpi=220);fig.savefig(out/'paired_differences.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4)); costs=[metrics[c]['generated_tokens_all_three'] if c=='SC' else metrics[c]['generated_tokens'] for c in names];bars=ax.bar(names,costs,color='#476b8e');ax.bar_label(bars,labels=[f"{x:,}" for x in costs],rotation=0,padding=3,fontsize=8);ax.set_ylabel('Generated policy tokens (all candidates)');ax.set_title('Policy token work; SC includes reused E0');ax.set_ylim(0,max(costs)*1.18);fig.tight_layout();fig.savefig(out/'policy_tokens.png',dpi=220);fig.savefig(out/'policy_tokens.pdf');plt.close(fig)
lines=['# Exploratory follow-up results','','The same 50 train-derived questions were reused after observing the baseline. B and b changed together. Seeds do not guarantee independent samples, and self-consistency and PRA are not compute-matched. No claim of established generalization is warranted.','','| Condition | Correct / 50 | Accuracy | Unparsed |','|---|---:|---:|---:|']
for c in names:
 correct=sum(preds[c][i]==gold[i] for i in ids);lines.append(f"| {c} | {correct} | {2*correct}% | {sum(preds[c][i] is None for i in ids)} |")
lines+=['','| Comparison | Both correct | First only | Second only | Both incorrect | Δ second − first (pp) | Paired bootstrap 95% CI (pp) |','|---|---:|---:|---:|---:|---:|---:|']
for k,v in paired.items():lines.append(f"| {k} | {v['both_correct']} | {v['first_only']} | {v['second_only']} | {v['both_incorrect']} | {100*v['difference_second_minus_first']:.1f} | [{100*v['paired_bootstrap_95ci'][0]:.1f}, {100*v['paired_bootstrap_95ci'][1]:.1f}] |")
lines+=['','| Condition | Policy tokens | Policy prompts | Candidates | Reward calls | Retrieval queries | Reranker pairs | Selected steps mean | Length stops | Wall time (s) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for c in names:
 m=metrics[c]
 if c=='SC':
  token=m['generated_tokens_all_three'];calls=150;cand=150;reward=0;queries=0;pairs=0;steps='N/A';stops=sum(m[f'sample{j}_length_stops'] for j in (1,2,3));wall=f"{m['original_E0_wall_seconds']} + {m['additional_wall_seconds']['2']} + {m['additional_wall_seconds']['3']} (separate)"
 else:
  token=m['generated_tokens'];calls=m['policy_calls'];cand=m['raw_candidates'];reward=m['reward_calls'];queries=m['retrieval_queries'];pairs=m['reranker_pairs']; steps=m.get('selected_steps_mean')
  if steps is None: steps=m.get('selected_steps',{});steps=steps.get('mean') if isinstance(steps,dict) else 'N/A'
  stops=m['length_stops'];wall=m['wall_seconds']
 lines.append(f"| {c} | {token} | {calls} | {cand} | {reward} | {queries} | {pairs} | {steps} | {stops} | {wall} |")
lines+=['','| Condition | Sampled GPU peak MiB (device mapping) | User-wide CPU RSS peak GiB | Quality / dependency reward fallbacks |','|---|---|---:|---:|']
for c in names:
 m=metrics[c]
 if c=='SC':
  gpu=str({'sample1':m['original_E0_gpu_peak_mib'],**{f"sample{j}":m['additional_resources'][str(j)]['gpu_peak_mib'] for j in (2,3)}});cpu='separate; see summary';fb='N/A'
 else:
  gpu=str(m['gpu_peak_mib']);cpu=round(m['cpu_user_rss_peak_gib'],2) if m['cpu_user_rss_peak_gib'] is not None else 'unavailable';fb='N/A' if c=='E0' else str(m.get('quality_fallbacks',m.get('reward_quality_fallback')))+' / '+str(m.get('dependency_fallbacks',m.get('reward_dependency_fallback')))
 lines.append(f"| {c} | {gpu} | {cpu} | {fb} |")
lines+=['','| Wide condition | Query truncated / inputs | Cross encoder truncated / pairs | Raw reward-text parse failures | Reward request errors |','|---|---:|---:|---:|---:|']
for c in ('E1wide','E2wide'):
 m=metrics[c];lines.append(f"| {c} | {m['query_truncated']} / {m['query_inputs']} | {m['cross_truncated']} / {m['cross_inputs']} | {m['raw_reward_text_parse_failures']} | {m['reward_errors']} |")
lines+=['','## Changed questions','', 'IDs below include every question where correctness differed; first-only and second-only outcomes are both shown. Reference labels and all predictions are in per_question.csv.']
for a,b in comparisons:
 first=[i for i in ids if preds[a][i]==gold[i] and preds[b][i]!=gold[i]]
 second=[i for i in ids if preds[a][i]!=gold[i] and preds[b][i]==gold[i]]
 lines.append(f"- {a} vs {b}: first only {', '.join(first) or 'none'}; second only {', '.join(second) or 'none'}.")
lines+=['',f"Self-consistency: at least two votes supported the winner on {metrics['SC']['supported_by_at_least_two']}/50; ties {metrics['SC']['ties']}. Three-sample tokens {metrics['SC']['generated_tokens_all_three']}, including the reused original E0. Original and additional wall times and sample-wise device/user memory are reported separately in summary.json.",'','Full metrics, truncation, parser fallbacks, raw reward-text parse failures and per-condition workloads are in summary.json. Raw reward-text parse failures need not be score fallbacks when binary token log probabilities provide the scores. Candidate token totals include pruned candidates; selected steps are final trajectories; GPU/CPU memory is sampled and non-exclusive. Bootstrap intervals use 20,000 paired question resamples with seed 20261205. Per-question predictions and correctness for all methods, including regressions and improvements, are in per_question.csv. The model/index/code provenance and launcher status are saved in the follow-up root and canonical root.']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('Analysis saved',out)
