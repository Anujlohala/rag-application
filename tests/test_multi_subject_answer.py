"""Multi-person answers must cover each requested subject with isolated context."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.llm.llm_client import generate_answer_with_metadata
from rag.pipeline import answer_question


class MultiSubjectAnswerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        kb = root / 'src' / 'knowledge_base'
        kb.mkdir(parents=True)
        for filename in ('aamir.txt', 'shahrukh.txt'):
            (kb / filename).touch()
        root_patch = patch('rag.retrieval.retriever.KNOWLEDGE_BASE', kb)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.question = 'What are the children names of Shah Rukh Khan and Aamir Khan?'
        self.aamir = SimpleNamespace(payload={'source': 'aamir.txt', 'content': 'Aamir has children.'})
        self.shahrukh = SimpleNamespace(payload={'source': 'shahrukh.txt', 'content': 'Shah Rukh has children.'})

    def test_answers_both_people_using_separate_context_and_labels(self):
        def generate(question, points, *, subject, citation_start):
            self.assertEqual(question, self.question)
            self.assertEqual(len(points), 1)
            source = points[0].payload['source']
            self.assertEqual(source, 'aamir.txt' if subject == 'Aamir Khan' else 'shahrukh.txt')
            return {'answer': f'Children of {subject}. [{citation_start}]', 'metadata': {
                'sources': [{'label': f'[{citation_start}]', 'source': source, 'paragraph_number': 1}]
            }}
        with patch('rag.pipeline.generate_answer_with_metadata', side_effect=generate) as generate_mock:
            response = answer_question(self.question, [self.aamir, self.shahrukh])
        self.assertEqual(generate_mock.call_count, 2)
        self.assertIn('Aamir Khan:', response['answer'])
        self.assertIn('Shah Rukh Khan:', response['answer'])
        self.assertEqual([s['label'] for s in response['metadata']['sources']], ['[1]', '[2]'])

    def test_missing_subject_is_explicit_in_combined_answer(self):
        # Use the real no-context path for Shah Rukh; no provider call is needed.
        def generate(question, points, **kwargs):
            if not points:
                return generate_answer_with_metadata(question, points, **kwargs)
            return {'answer': 'Aamir has children. [1]', 'metadata': {'sources': [{'label': '[1]'}]}}
        with patch('rag.pipeline.generate_answer_with_metadata', side_effect=generate):
            response = answer_question(self.question, [self.aamir])
        self.assertIn('Aamir Khan:', response['answer'])
        self.assertIn("Shah Rukh Khan:\nI couldn't find", response['answer'])


if __name__ == '__main__':
    unittest.main()
