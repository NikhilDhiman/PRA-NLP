import math,unittest
from pra.utils.scoring import clipped_quality,path_score,select_final_beam
from pra.utils.args import get_base_parser,add_beam_args,parse_with_config
from pra.utils.trace_beam import BeamTrace
from pra.utils.types import Config
class Tokenizer:
 def apply_chat_template(self,*args,**kw):return 'prompt'
class ClippedTest(unittest.TestCase):
 def test_boundaries_and_nonfinite(self):
  for raw,want in [(-2,.05),(.05,.05),(.5,.5),(.95,.95),(2,.95)]:self.assertEqual(clipped_quality(raw),want)
  for bad in (math.nan,math.inf,-math.inf,True,'0.2'):
   with self.assertRaises(ValueError):clipped_quality(bad)
 def test_rank_ties_and_raw_history(self):
  cfg=Config(theta_qual=.5,theta_dep=0,K_max=1,max_docs=2,aggregate_steps_for_reward=True,beam_width=2,beam_final_selection='clipped_cumulative',beam_scoring_scope='search_and_final',beam_completed_policy='archive')
  t=BeamTrace(0,{'question':'q','options':{'A':'a','B':'b'},'answer_idx':'A'},Tokenizer(),cfg)
  t.finalize_expansion([(0,'the answer is A',.999,0,True,None),(0,'the answer is B',.96,0,True,None)])
  x=t.to_dict();self.assertEqual(x['steps'],['the answer is A']);self.assertEqual(x['selected_quality_rewards'],[.999]);self.assertEqual(x['selected_clipped_rewards'],[.95]);self.assertEqual(x['selected_effective_score'],.95);self.assertEqual([b['cumulative_score'] for b in x['all_beams']],[.999,.96])
  self.assertEqual(path_score({'steps':['x','y'],'quality_rewards':[0,1]},'clipped_cumulative'),1.0)
  high_raw={'steps':['x','y'],'quality_rewards':[1.0,.04],'cumulative_score':1.04}
  high_clipped={'steps':['x','y'],'quality_rewards':[.52,.5],'cumulative_score':1.02}
  self.assertGreater(high_raw['cumulative_score'],high_clipped['cumulative_score'])
  self.assertLess(path_score(high_raw,'clipped_cumulative'),path_score(high_clipped,'clipped_cumulative'))
 def test_config_default_and_opt_in(self):
  for argv,method in [([], 'cumulative'),(['--beam_final_selection','clipped_cumulative'],'clipped_cumulative')]:
   args=parse_with_config(add_beam_args(get_base_parser()),argv,required=());self.assertEqual(args.beam_final_selection,method)
