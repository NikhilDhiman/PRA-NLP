import contextlib
import io
import math
import unittest

from pra.utils.args import add_beam_args, get_base_parser, parse_with_config
from pra.utils.scoring import path_score, select_final_beam
from pra.utils.trace_beam import BeamTrace
from pra.utils.types import Config

class Tokenizer:
    def apply_chat_template(self, messages, **kwargs): return repr(messages)

def path(rewards, answer='A'):
    steps = [f'step {i}' for i in range(len(rewards))]
    if steps: steps[-1] = f'the answer is ({answer})'
    return {'steps': steps, 'quality_rewards': rewards, 'cumulative_score': sum(rewards), 'is_done': False, 'pending_step_header': None}

def trace(method, policy='legacy', scope='search_and_final'):
    c=Config(theta_qual=.5,theta_dep=.5,K_max=5,max_docs=2,aggregate_steps_for_reward=True,beam_width=1,beam_completed_policy=policy,beam_final_selection=method,beam_score_gamma=.5,beam_scoring_scope=scope)
    return BeamTrace(0,{'question':'q','options':{'A':'a','B':'b'}},Tokenizer(),c)

class WeightedScoringTest(unittest.TestCase):
    def test_equal_depth_rank_changes_and_invariants(self):
        a,b=path([.9,.1]),path([.2,.9])
        self.assertLess(path_score(a,'cumulative'),path_score(b,'cumulative'))
        self.assertGreater(path_score(a,'forward_discount',.5),path_score(b,'forward_discount',.5))
        c,d=path([.9,.2]),path([.1,.9])
        self.assertGreater(path_score(c,'cumulative'),path_score(d,'cumulative'))
        self.assertLess(path_score(c,'recency_weighted',.5),path_score(d,'recency_weighted',.5))
        for x,y in [(a,b),(c,d)]:
            self.assertEqual(path_score(x,'cumulative') > path_score(y,'cumulative'),path_score(x,'average') > path_score(y,'average'))
            self.assertEqual(path_score(x,'cumulative') > path_score(y,'cumulative'),path_score(x,'cumulative')-0.3*len(x['steps']) > path_score(y,'cumulative')-0.3*len(y['steps']))
    def test_mixed_lengths_both_policies_and_ties(self):
        for policy in ('legacy','archive'):
            for method in ('forward_discount','recency_weighted'):
                t=trace(method,policy); short=path([.8]); long=path([.9,.2],'B')
                if policy=='archive': t.finished_beams=[short,long]; t.beams=[]
                else: t.beams=[short,long]
                winner=short if method=='recency_weighted' else long
                self.assertIs(t.get_best_beam(),winner)
                self.assertIs(select_final_beam([short,short.copy()],method,gamma=.5),short)
                self.assertEqual(t.to_dict()['beam_scoring']['gamma'],.5)
    def test_pruning_dependency_query_and_final_use_same_rule(self):
        for policy in ('legacy','archive'):
            for method,first,second,score1,score2,expected_search in [('forward_discount',.9,.2,.1,.9,False),('recency_weighted',.9,.1,.2,.9,True)]:
                t=trace(method,policy); t.beams=[path([first]),path([second],'B')]
                cand=[(0,'parent A',score1,.1,True,None),(1,'parent B',score2,.9,True,None)]
                self.assertEqual(t.should_search(cand),expected_search)
                t._candidates_with_scores_for_query=cand
                self.assertIn('parent B' if expected_search else 'parent A',t.build_rho_query())
                t.finalize_expansion(cand)
                self.assertEqual(t.get_final_beams()[0]['steps'][-1],'parent B' if expected_search else 'parent A')
                self.assertEqual(len(t.get_final_beams()[0]['quality_rewards']),2)
        t=trace('forward_discount',scope='final_only');t.beams=[path([.9]),path([.2])]
        self.assertTrue(t.should_search([(0,'A',.1,.1,True,None),(1,'B',.9,.9,True,None)]))
    def test_empty_invalid_gamma_and_reward_histories(self):
        for method in ('forward_discount','recency_weighted'):
            self.assertEqual(path_score(path([]),method,.5),0)
            self.assertAlmostEqual(path_score(path([.4,.2]),method,1), .6 if method=='forward_discount' else .3)
            for gamma in (0,-1,1.1,float('nan'),float('inf'),True):
                with self.assertRaises(ValueError):path_score(path([.5]),method,gamma)
            for invalid in ({'steps':['x'],'quality_rewards':[]}, {'steps':['x'],'quality_rewards':[float('nan')]}):
                with self.assertRaises(ValueError):path_score(invalid,method,.5)
        self.assertIsNone(select_final_beam([],'forward_discount',gamma=.5))
        with self.assertRaises(ValueError): path_score(path([]), 'unknown')
        with self.assertRaises(ValueError): select_final_beam([], 'forward_discount', gamma=0)
        self.assertIsNone(select_final_beam([{'steps':['no answer'],'quality_rewards':[.3],'cumulative_score':.3}],'forward_discount',gamma=.5))
    def test_config_defaults_and_invalid_yaml_values(self):
        parse=lambda argv:parse_with_config(add_beam_args(get_base_parser()),argv,required=())
        a=parse([]);self.assertEqual((a.beam_final_selection,a.beam_scoring_scope,a.beam_score_gamma),('cumulative','final_only',.9))
        for v in ('0','1.01','nan'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse(['--beam_score_gamma',v])
        self.assertEqual(parse(['--beam_final_selection','forward_discount','--beam_score_gamma','.5']).beam_score_gamma,.5)

if __name__=='__main__':unittest.main()
