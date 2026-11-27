import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from pra.utils import profile
from pra.utils.reward_model import call_mu_phi, parse_mu_phi_output

class Tokenizer:
    def apply_chat_template(self, messages, **kwargs): return 'formatted prompt'
    def __call__(self, text, add_special_tokens=False): return {'input_ids': [1, 2, 3]}

class Response:
    def raise_for_status(self): pass
    def json(self): return {'choices': [{'text': '1,1'}], 'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}

class ProfileTest(unittest.TestCase):
    def test_reward_event_is_opt_in_and_contains_counts_not_text(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'profile.jsonl')
            with patch.dict(os.environ, {'PRA_PROFILE_JSONL': path}), patch('pra.utils.reward_model.requests.post', return_value=Response()):
                call_mu_phi([{'content': 'secret'}], Tokenizer(), 'model', 'url', {})
            event = json.loads(Path(path).read_text())
            self.assertEqual(event['prompt_tokens_local'], 3)
            self.assertEqual(event['usage']['completion_tokens'], 2)
            self.assertNotIn('secret', json.dumps(event))
            self.assertNotIn('formatted prompt', json.dumps(event))
    def test_parser_records_logprob_and_fallback_paths(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'profile.jsonl')
            with patch.dict(os.environ, {'PRA_PROFILE_JSONL': path}):
                a = parse_mu_phi_output({'text': 'bad', 'logprobs': {'tokens': ['1', '0'], 'top_logprobs': [{'1': -0.1, '0': -2.0}, {'0': -0.1, '1': -2.0}]}})
                b = parse_mu_phi_output({'text': '0.25,0.75', 'logprobs': {'tokens': [], 'top_logprobs': []}})
            events = [json.loads(line) for line in Path(path).read_text().splitlines()]
            self.assertTrue(events[0]['raw_parse_failed'])
            self.assertFalse(events[0]['quality_fallback'])
            self.assertTrue(events[1]['quality_fallback'])
            self.assertEqual(b, {'hat_r_qual': 0.25, 'hat_r_dep': 0.75})
            self.assertGreater(a['hat_r_qual'], a['hat_r_dep'])

    def test_profile_context_is_scoped_and_thread_local(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'profile.jsonl')
            def emit(i):
                with profile.context(question=i): profile.record('test')
                profile.record('after')
            with patch.dict(os.environ, {'PRA_PROFILE_JSONL': path}):
                with ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(emit, range(20)))
            events = [json.loads(line) for line in Path(path).read_text().splitlines()]
            self.assertEqual(sorted(e['question'] for e in events if e['event']=='test'), list(range(20)))
            self.assertTrue(all('question' not in e for e in events if e['event']=='after'))

    def test_failures_are_recorded_and_propagated(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'profile.jsonl')
            with patch.dict(os.environ, {'PRA_PROFILE_JSONL': path}), patch('pra.utils.reward_model.requests.post', side_effect=RuntimeError('failure')):
                with self.assertRaises(RuntimeError): call_mu_phi([], Tokenizer(), 'model', 'url', {})
            self.assertEqual(json.loads(Path(path).read_text())['status'], 'error')

if __name__ == '__main__': unittest.main()
