import unittest
from pra.utils.args import add_beam_args,get_base_parser,parse_with_config
from pra.utils.prompts import PI_THETA_INSTRUCTION
from pra.utils.trace_beam import BeamTrace, _extract_step_from_text
from pra.utils.types import Config

class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages=messages
        return 'formatted'

class CoherentStepTest(unittest.TestCase):
    def test_opt_in_prompt_and_baseline(self):
        for flag in (False,True):
            tok=Tokenizer(); cfg=Config(theta_qual=.5,theta_dep=0,K_max=10,max_docs=2,aggregate_steps_for_reward=True,one_coherent_step=flag)
            BeamTrace(0,{'question':'Q?','options':{'A':'a','B':'b','C':'c','D':'d'}},tok,cfg)
            expected=PI_THETA_INSTRUCTION+(' Write exactly one coherent reasoning step per continuation.' if flag else '')
            self.assertEqual(tok.messages[0]['content'],expected)
        p=add_beam_args(get_base_parser())
        self.assertFalse(parse_with_config(p,[],required=()).one_coherent_step)
        self.assertTrue(parse_with_config(p,['--one_coherent_step'],required=()).one_coherent_step)
    def test_existing_boundary_and_final_answer(self):
        text='Step 1: Dr. Smith reports 1.5 mg. The answer is (A).\nStep 2:'
        step,pending=_extract_step_from_text(text,0)
        self.assertEqual(step,'Step 1: Dr. Smith reports 1.5 mg. The answer is (A).')
        self.assertEqual(pending,'Step 2:')
        self.assertEqual(_extract_step_from_text('  Step 1: A full sentence. Another action.  ',0)[0], 'Step 1: A full sentence. Another action.')
