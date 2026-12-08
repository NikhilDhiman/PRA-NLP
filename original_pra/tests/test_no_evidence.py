import json,os,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from pra.utils.args import get_base_parser,add_beam_args,parse_with_config
from pra.utils.trace_beam import BeamTrace
from pra.utils.types import Config,Action
from pra.utils.stages_beam import run_reward_beam,run_search_beam
class Tokenizer:
 def apply_chat_template(self,*a,**k):return 'prompt'
class NoEvidenceTest(unittest.TestCase):
 def test_bypass_and_reward_prompt(self):
  cfg=Config(theta_qual=.5,theta_dep=0,K_max=1,max_docs=2,aggregate_steps_for_reward=True,beam_width=1,beam_completed_policy='archive',no_evidence=True)
  trace=BeamTrace(0,{'id':'q','question':'question','options':{'A':'a','B':'b'},'answer_idx':'A'},Tokenizer(),cfg);trace.action=Action.REWARD;trace.pending_candidates=[(0,'the answer is A',None,True)]
  captured=[]
  def call(messages,*args):captured.append(messages);return {}
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'PRA_PROFILE_JSONL':tmp+'/profile'}),patch('pra.utils.stages_beam.call_mu_phi',side_effect=call),patch('pra.utils.stages_beam.parse_mu_phi_output',return_value={'hat_r_qual':.8,'hat_r_dep':.7}),patch('pra.utils.stages_beam.batch_retrieve',side_effect=AssertionError('retrieval invoked')):
   _,done=run_reward_beam([trace],Tokenizer(),cfg,types.SimpleNamespace(reward_model_path='x',reward_model_url='x'))
   events=[json.loads(x) for x in Path(tmp+'/profile').read_text().splitlines()]
  self.assertEqual(done,[trace]);self.assertEqual(len(captured),1);self.assertNotIn('=== DOCUMENTS ===',captured[0][1]['content']);self.assertEqual(next(e for e in events if e['event']=='empty_evidence_reward_prompt')['document_count'],0)
  self.assertFalse(next(h for h in trace.history if h['action']=='beam_expansion')['reward_with_evidence'])
  with self.assertRaises(RuntimeError):run_search_beam([trace],[],types.SimpleNamespace(no_evidence=True))
 def test_defaults_and_opt_in(self):
  for args,want in [([],False),(['--no_evidence'],True)]:self.assertEqual(parse_with_config(add_beam_args(get_base_parser()),args,required=()).no_evidence,want)
