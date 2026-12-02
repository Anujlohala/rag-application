"""Planning must retain both subjects and their separate requests."""
import json
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.llm.llm_client import decompose_question


class QuestionPlanningTests(unittest.TestCase):
    def setUp(self):
        self.subjects = [
            {'source': 'aamir.txt', 'name': 'Aamir Khan', 'pattern': re.compile(r'\baamir(?:\s+khan)?\b', re.I)},
            {'source': 'shahrukh.txt', 'name': 'Shah Rukh Khan', 'pattern': re.compile(r'\bshah\s*rukh(?:\s+khan)?\b', re.I)},
        ]

    def plan(self, value):
        response = {'choices': [{'message': {'content': json.dumps(value)}, 'finish_reason': 'stop'}]}
        with patch('rag.llm.llm_client.request_completion', return_value=response):
            return decompose_question('Children of Aamir Khan and birth date of Shah Rukh Khan?', self.subjects)

    def test_separate_requested_facts_are_preserved(self):
        questions = {'aamir.txt': 'What are Aamir Khan children names?', 'shahrukh.txt': 'When was Shah Rukh Khan born?'}
        self.assertEqual(self.plan(questions), questions)

    def test_missing_subject_cannot_silently_drop_part_of_request(self):
        with self.assertRaisesRegex(RuntimeError, 'every part'):
            self.plan({'aamir.txt': 'Who is Aamir Khan?'})

    def test_mixed_subject_question_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.plan({'aamir.txt': 'Children of Aamir Khan and Shah Rukh Khan?', 'shahrukh.txt': 'Who is Shah Rukh Khan?'})

    def test_invented_subject_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.plan({'aamir.txt': 'Who is Salman Khan?', 'shahrukh.txt': 'Who is Shah Rukh Khan?'})


if __name__ == '__main__':
    unittest.main()
