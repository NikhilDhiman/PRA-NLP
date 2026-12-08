"""E0: one full-answer policy generation per question; writes exclusively to a fresh directory."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from pra.utils.prompts import PI_THETA_INSTRUCTION
from pra.utils.scoring import extract_predicted_answer

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--model',default='Qwen/Qwen3-4B-Instruct-2507');p.add_argument('--seed',type=int,default=123);p.add_argument('--max-tokens',type=int,default=2048);p.add_argument('--gpu-memory-utilization',type=float,default=.5);args=p.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    from vllm import LLM,SamplingParams
    model=LLM(model=args.model,dtype='bfloat16',tokenizer=args.model,trust_remote_code=True,tensor_parallel_size=1,gpu_memory_utilization=args.gpu_memory_utilization,enable_prefix_caching=False,max_model_len=8192,seed=args.seed)
    tokenizer=model.get_tokenizer(); sampling=SamplingParams(max_tokens=args.max_tokens,n=1,temperature=.7,top_p=.8,top_k=20,repetition_penalty=1.1)
    (output/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n'); started=time.monotonic()
    with open(args.input) as src, (output/'predictions.jsonl').open('x') as dst:
        for line in src:
            q=json.loads(line); opts='\n'.join(f'({k}): {v}' for k,v in q['options'].items()); prompt=tokenizer.apply_chat_template([{'role':'system','content':PI_THETA_INSTRUCTION},{'role':'user','content':f"Question: {q['question']}\n{opts}\n\nAnswer:"}],tokenize=False,add_generation_prompt=True)
            o=model.generate(prompts=[prompt],sampling_params=sampling)[0]; c=o.outputs[0]; pred=extract_predicted_answer([c.text]); row={'id':q['id'],'answer_idx':q['answer_idx'],'prediction':pred,'text':c.text,'prompt_tokens':len(o.prompt_token_ids),'generated_tokens':len(c.token_ids),'prompt':prompt,'finish_reason':c.finish_reason,'stop_reason':c.stop_reason};dst.write(json.dumps(row,ensure_ascii=False)+'\n');dst.flush()
    (output/'elapsed.json').write_text(json.dumps({'seconds':time.monotonic()-started})+'\n')
if __name__=='__main__': main()
