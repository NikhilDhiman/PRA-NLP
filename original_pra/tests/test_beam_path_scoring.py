"""Controlled offline path-ranking checks, independent of model generation."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pra.utils.args import add_beam_args, get_base_parser, parse_with_config
from pra.utils.scoring import path_score, select_final_beam
from pra.utils.trace_beam import BeamTrace
from pra.utils.types import Config


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return repr(messages)


def beam(steps, total, done=False):
    return {'steps': steps, 'cumulative_score': total, 'is_done': done, 'pending_step_header': None}


def trace(policy, method='average', scope='final_only', width=2):
    config = Config(theta_qual=0, theta_dep=.5, K_max=10, max_docs=2,
                    aggregate_steps_for_reward=True, beam_width=width,
                    beam_completed_policy=policy, beam_final_selection=method, beam_scoring_scope=scope)
    return BeamTrace(0, {'question': 'Q?', 'options': {'A': 'a', 'B': 'b'}, 'answer_idx': 'A'}, Tokenizer(), config)


def candidate(parent, text, quality, dep, done=False):
    return parent, text, quality, dep, done, None


class PathScoringTest(unittest.TestCase):
    def test_final_modes_completed_and_ties_in_both_policies(self):
        for policy in ('legacy', 'archive'):
            for scope in ('final_only', 'search_and_final'):
                with self.subTest(policy=policy, scope=scope):
                    t = trace(policy, scope=scope)
                    short = beam(['the answer is (A)'], .8, True)
                    long = beam(['first', 'the answer is (B)'], 1.2, True)
                    if policy == 'archive':
                        t.finished_beams, t.beams = [short, long], []
                    else:
                        t.beams = [short, long]
                    self.assertIs(t.get_best_beam(), short)
                    t.config.beam_final_selection = 'cumulative'
                    self.assertIs(t.get_best_beam(), long)
                    tie = beam(['the answer is (B)'], .8, True)
                    self.assertIs(select_final_beam([short, tie], 'average'), short)
                    self.assertIs(select_final_beam([short, tie], 'cumulative'), short)
                    self.assertEqual(path_score(beam([], 0), 'average'), 0)

    def test_scope_changes_pruning_dependency_and_query(self):
        for policy in ('legacy', 'archive'):
            for scope in ('final_only', 'search_and_final'):
                with self.subTest(policy=policy, scope=scope):
                    t = trace(policy, scope=scope, width=1)
                    t.beams = [beam([], 0), beam(['old', 'older'], 1.1)]
                    candidates = [candidate(0, 'short', .8, .9, True), candidate(1, 'long', .2, .1, True)]
                    self.assertEqual(t.should_search(candidates), scope == 'search_and_final')
                    t._candidates_with_scores_for_query = candidates
                    self.assertIn('short' if scope == 'search_and_final' else 'long', t.build_rho_query())
                    t.finalize_expansion(candidates)
                    selected = t.get_final_beams()[0]
                    self.assertEqual(selected['steps'][-1], 'short' if scope == 'search_and_final' else 'long')
                    self.assertTrue(selected['is_done'])
                    self.assertEqual(t.to_dict()['beam_scoring']['scope'], scope)

    def test_defaults_validation_and_prompt_excludes_reference_fields(self):
        args = parse_with_config(add_beam_args(get_base_parser()), [], required=())
        self.assertEqual((args.beam_final_selection, args.beam_scoring_scope, args.beam_completed_policy), ('cumulative', 'final_only', 'legacy'))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_with_config(add_beam_args(get_base_parser()), ['--beam_scoring_scope', 'invalid'], required=())
        t = trace('legacy')
        t.q_dict.update(answer_idx='SECRET_GOLD', explanation='SECRET_EXPLANATION')
        self.assertNotIn('SECRET_GOLD', t.build_pi_theta_prompt(0))
        self.assertNotIn('SECRET_EXPLANATION', t.build_pi_theta_prompt(0))
        reward = repr(t.build_mu_phi_prompt(0, 'reasoning'))
        self.assertNotIn('SECRET_GOLD', reward)
        self.assertNotIn('SECRET_EXPLANATION', reward)

    def test_equal_search_scores_keep_candidate_order(self):
        for policy in ('legacy', 'archive'):
            for scope in ('final_only', 'search_and_final'):
                t = trace(policy, scope=scope, width=1)
                t.finalize_expansion([candidate(0, 'the answer is (A)', .5, .1, True),
                                      candidate(0, 'the answer is (B)', .5, .1, True)])
                self.assertEqual(t.get_best_beam()['steps'], ['the answer is (A)'])

    def test_optional_candidate_trace_tracks_reward_history_and_pruning(self):
        with patch.dict('os.environ', {'PRA_TRACE_BEAM_CANDIDATES': '0'}):
            untraced = trace('archive', width=1)
            untraced.finalize_expansion([candidate(0, 'ordinary step', .6, .1)])
            self.assertNotIn('candidates', untraced.history[-1])
            self.assertFalse(untraced.to_dict()['beam_candidate_tracing'])
        with patch.dict('os.environ', {'PRA_TRACE_BEAM_CANDIDATES': '1'}):
            t = trace('archive', scope='search_and_final', width=1)
            t.finalize_expansion([candidate(0, 'continue', .6, .1),
                                  candidate(0, 'discard', .2, .2)])
            t.finalize_expansion([candidate(0, 'the answer is (A)', .8, .3, True)])
        first, second = (e['candidates'] for e in t.history if e['action'] == 'beam_expansion')
        self.assertEqual([(x['steps'][-1], x['survived']) for x in first], [('continue', True), ('discard', False)])
        self.assertEqual(second[0]['quality_rewards'], [.6, .8])
        self.assertAlmostEqual(second[0]['average_score'], .7)
        self.assertTrue(t.to_dict()['beam_candidate_tracing'])
        self.assertEqual(t.get_best_beam()['steps'], ['continue', 'the answer is (A)'])

    def test_scoring_yaml_cli_override_and_invalid_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'config.yaml'
            config.write_text(json.dumps({'beam_final_selection': 'average',
                                          'beam_scoring_scope': 'search_and_final'}))
            parse = lambda argv: parse_with_config(add_beam_args(get_base_parser()), argv, required=())
            args = parse(['--config', str(config), '--beam_scoring_scope', 'final_only'])
            self.assertEqual((args.beam_final_selection, args.beam_scoring_scope), ('average', 'final_only'))
            config.write_text(json.dumps({'beam_final_selection': 'invalid'}))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(['--config', str(config)])

    def test_zero_quality_counts_as_a_step_in_average(self):
        self.assertEqual(path_score(beam(['first', 'zero quality'], .8), 'average'), .4)


if __name__ == '__main__':
    unittest.main()
