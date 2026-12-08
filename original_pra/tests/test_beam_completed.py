"""Offline coverage of finished-path retention and beam stopping."""
import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from pra.utils.args import add_beam_args, get_base_parser, parse_with_config
from pra.utils.scoring import (compute_beam_accuracy_by_method, compute_beam_oracle,
                               extract_predicted_answer)
from pra.utils.trace_beam import BeamTrace
from pra.utils.types import Action, Config


class Tokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return "prompt"


def trace(policy="archive", width=2, kmax=10, require=True):
    config = Config(theta_qual=.5, theta_dep=0, K_max=kmax, max_docs=2,
                    aggregate_steps_for_reward=True, beam_width=width,
                    beam_completed_policy=policy, beam_require_parsable_answer=require)
    return BeamTrace(0, {"question": "Question?", "options": {"A": "a", "B": "b"},
                         "answer_idx": "A"}, Tokenizer(), config)


def candidate(parent, text, score, done):
    return parent, text, score, 0.0, done, None


class CompletedBeamTest(unittest.TestCase):
    def test_width_two_archives_higher_completed_answer(self):
        t = trace()
        t.finalize_expansion([candidate(0, "the answer is (A)", .9, True),
                              candidate(0, "continue", .8, False)])
        self.assertEqual(t.action, Action.REASON)
        self.assertEqual(t.get_active_beams(), [0])
        t.finalize_expansion([candidate(0, "the answer is (B)", .05, True)])
        self.assertEqual(t.action, Action.DONE)
        self.assertEqual(extract_predicted_answer(t.get_best_beam()["steps"]), "A")
        self.assertEqual([round(b["cumulative_score"], 2) for b in t.get_final_beams()], [.9, .85])
        self.assertEqual(compute_beam_accuracy_by_method([t], "cumulative")["correct"], 1)
        self.assertEqual(compute_beam_oracle([t])["correct"], 1)
        self.assertEqual(len(t.to_dict()["all_beams"]), 2)
        self.assertEqual(t.to_dict()["num_archived_beams"], 2)
        self.assertTrue(t.to_dict()["selected_from_archive"])

    def test_multiple_finished_and_active_paths_and_pruned_candidates(self):
        t = trace(width=3)
        t.finalize_expansion([candidate(0, "the answer is (A)", .9, True),
                              candidate(0, "active 1", .8, False),
                              candidate(0, "active 2", .7, False),
                              candidate(0, "the answer is (B)", .6, True)])
        self.assertEqual(len(t.finished_beams), 1)
        self.assertEqual(len(t.beams), 2)
        t.finalize_expansion([candidate(0, "the answer is (B)", .05, True),
                              candidate(1, "continue", .1, False)])
        self.assertEqual(len(t.finished_beams), 2)
        self.assertEqual(len(t.beams), 1)
        self.assertEqual(t.action, Action.REASON)
        self.assertEqual(extract_predicted_answer(t.get_best_beam()["steps"]), "A")
        t.finalize_expansion([candidate(0, "the answer is (B)", .05, True)])
        self.assertEqual(t.action, Action.DONE)
        self.assertEqual(len(t.finished_beams), 3)
        self.assertEqual(extract_predicted_answer(t.get_best_beam()["steps"]), "A")

    def test_parsability_is_applied_only_at_final_selection(self):
        t = trace()
        t.finalize_expansion([candidate(0, "unparsable", .95, True),
                              candidate(0, "the answer is (A)", .8, True)])
        self.assertEqual(len(t.finished_beams), 2)
        self.assertEqual(extract_predicted_answer(t.get_best_beam()["steps"]), "A")
        t.config.beam_require_parsable_answer = False
        self.assertEqual(t.get_best_beam()["steps"], ["unparsable"])
        t = trace()
        t.finalize_expansion([candidate(0, "no answer", .9, True)])
        self.assertIsNone(t.get_best_beam())
        t = trace(width=1)
        t.finalize_expansion([candidate(0, "unparsable", .95, True),
                              candidate(0, "the answer is (A)", .8, True)])
        self.assertIsNone(t.get_best_beam())  # Parsable candidate was pruned first.

    def test_width_one_and_legacy_default(self):
        t = trace(width=1)
        t.finalize_expansion([candidate(0, "the answer is (A)", .9, True),
                              candidate(0, "active", .8, False)])
        self.assertEqual(t.action, Action.DONE)
        self.assertEqual(len(t.finished_beams), 1)
        legacy = trace(policy="legacy")
        legacy.finalize_expansion([candidate(0, "the answer is (A)", .9, True),
                                   candidate(0, "active", .8, False)])
        self.assertEqual(legacy.get_active_beams(), [1])
        legacy.finalize_expansion([candidate(1, "the answer is (B)", .05, True)])
        self.assertEqual(extract_predicted_answer(legacy.get_best_beam()["steps"]), "B")
        parser = add_beam_args(get_base_parser())
        self.assertEqual(parse_with_config(parser, [], required=()).beam_completed_policy, "legacy")

    def test_max_steps_and_empty_expansion_preserve_eligible_paths(self):
        t = trace(kmax=1)
        t.finalize_expansion([candidate(0, "the answer is (A)", .9, False),
                              candidate(0, "no answer", .8, False)])
        self.assertEqual(t.action, Action.DONE)
        self.assertEqual(len(t.finished_beams), 2)
        self.assertTrue(all(b["is_done"] for b in t.finished_beams))
        self.assertEqual(extract_predicted_answer(t.get_best_beam()["steps"]), "A")
        t = trace(kmax=None)
        t.finalize_expansion([candidate(0, "the answer is (A)", .9, True),
                              candidate(0, "continue", .8, False)])
        t.finalize_expansion([])
        self.assertEqual(t.action, Action.DONE)
        self.assertEqual(extract_predicted_answer(t.get_best_beam()["steps"]), "A")

    def test_yaml_and_cli_selection_and_invalid_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.yaml"
            config.write_text(json.dumps({"beam_completed_policy": "archive"}))
            parser = add_beam_args(get_base_parser())
            self.assertEqual(parse_with_config(parser, ["--config", str(config)], required=()).beam_completed_policy, "archive")
            parser = add_beam_args(get_base_parser())
            self.assertEqual(parse_with_config(parser, ["--config", str(config), "--beam_completed_policy", "legacy"], required=()).beam_completed_policy, "legacy")
            config.write_text(json.dumps({"beam_completed_policy": "other"}))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_with_config(add_beam_args(get_base_parser()), ["--config", str(config)], required=())


if __name__ == "__main__":
    unittest.main()
