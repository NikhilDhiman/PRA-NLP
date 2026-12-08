import importlib, json, os, sys, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
class Trace:
 def __init__(self):
  self.j=0; self.i=0; self.q_dict={'id':'test-id'}; self.beams=[{'pending_step_header':'Step 1:'}]; self.action=None
 def get_active_beams(self):return [0]
 def build_pi_theta_prompt(self,index):return 'full prompt'
 def extract_step(self,text,index):return text.strip(),None
class Model:
 def generate(self,**kw):
  c=types.SimpleNamespace(text=' exact raw ',token_ids=[1,2],finish_reason='length',stop_reason=None)
  return [types.SimpleNamespace(prompt_token_ids=[1],outputs=[c])]
class RawLoggingTest(unittest.TestCase):
 def test_raw_and_extraction_logged_for_both_conditions(self):
  with patch.dict(sys.modules,{'vllm':types.SimpleNamespace(SamplingParams=lambda **kw:kw)}):
   sys.modules.pop('pra.utils.stages',None); stages=importlib.import_module('pra.utils.stages')
   for flag in (False,True):
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'PRA_PROFILE_JSONL':tmp+'/profile'}):
     t=Trace(); cfg=types.SimpleNamespace(K_max=10,one_coherent_step=flag,get_beam_candidates=lambda step:1)
     args=types.SimpleNamespace(kmax_no_stop=True,pi_theta_max_tokens=512,pi_theta_temperature=.7,pi_theta_top_p=.8,pi_theta_top_k=20,repetition_penalty=1.1,replay_first_step=None)
     stages.run_reason_beam([t],Model(),cfg,args)
     events=[json.loads(x) for x in Path(tmp+'/profile').read_text().splitlines()]; e=next(e for e in events if e['event']=='step_extraction')
     self.assertEqual((e['question_id'],e['step'],e['parent'],e['candidate_index']),('test-id',0,0,0))
     self.assertEqual(e['completion_text'],' exact raw ');self.assertEqual(e['extraction_input'],'Step 1: exact raw ')
