import os, unittest
from unittest.mock import patch
from pra.utils.scoring import extract_predicted_answer

class StudyAnswerTest(unittest.TestCase):
    def test_last_answer_across_steps_and_formats(self):
        with patch.dict(os.environ, {'PRA_ANSWER_POLICY':'last_explicit'}):
            self.assertEqual(extract_predicted_answer(['the answer is (A)', 'On reconsideration, the correct answer is (C)']), 'C')
            self.assertEqual(extract_predicted_answer(['correct answer is B.\nAnswer: D']), 'D')
            self.assertEqual(extract_predicted_answer(['the answer is A. the answer is (B)']), 'B')
            self.assertIsNone(extract_predicted_answer(['No explicit answer.']))
            self.assertIsNone(extract_predicted_answer(['the answer is E']))
            self.assertIsNone(extract_predicted_answer(['the answer is uncertain or the answer is an unknown']))
    def test_historical_default_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(extract_predicted_answer(['the answer is (A)', 'the answer is B, then the answer is C']), 'B')
