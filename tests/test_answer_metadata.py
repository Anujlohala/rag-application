"""Response metadata must come from the provider and supplied context."""
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.llm.llm_client import generate_answer, generate_answer_with_metadata
from rag.retrieval.results import RetrievalHit


class AnswerMetadataTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict('os.environ', {'GROQ_API_KEY': 'test-key', 'GROQ_MODEL': 'requested-model'})
        env.start()
        self.addCleanup(env.stop)
        self.points = [SimpleNamespace(payload={
            'content': 'Salman is an actor.', 'filepath': 'src/knowledge_base/salman.txt',
            'paragraph_number': 1, 'embedding_model': 'test-embedding',
        }, score=0.75)]

    def call(self, data, points=None, function=generate_answer_with_metadata, **kwargs):
        response = io.BytesIO(json.dumps(data).encode())
        with patch('rag.llm.llm_client.urlopen', return_value=response), patch(
            'rag.llm.llm_client.perf_counter', side_effect=[10.0, 10.25]
        ):
            return function('Who is Salman?', self.points if points is None else points, **kwargs)

    def completion(self):
        return {
            'model': 'actual-provider-model',
            'choices': [{'message': {'content': 'Salman is an actor. [1]'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120},
        }

    def test_provider_values_and_source_metadata(self):
        response = self.call(self.completion())
        metadata = response['metadata']
        self.assertEqual(metadata['model'], 'actual-provider-model')
        self.assertEqual(metadata['response_seconds'], 0.25)
        self.assertEqual(metadata['usage']['total_tokens'], 120)
        self.assertEqual(metadata['sources'][0]['source'], 'src/knowledge_base/salman.txt')
        self.assertEqual(metadata['sources'][0]['similarity'], 0.75)
        self.assertEqual(metadata['sources'][0]['paragraph_number'], 1)
        self.assertNotIn('test-key', json.dumps(response))

    def test_missing_usage_is_unknown_instead_of_zero(self):
        data = self.completion()
        del data['usage']
        del data['model']
        metadata = self.call(data)['metadata']
        self.assertIsNone(metadata['usage']['total_tokens'])
        self.assertEqual(metadata['model'], 'requested-model')

    def test_skipped_empty_text_keeps_prompt_labels(self):
        points = [SimpleNamespace(payload={'content': '  '}), *self.points]
        metadata = self.call(self.completion(), points=points)['metadata']
        self.assertEqual(len(metadata['sources']), 1)
        self.assertEqual(metadata['sources'][0]['label'], '[2]')

    def test_no_context_does_not_call_api(self):
        with patch('rag.llm.llm_client.urlopen') as api:
            response = generate_answer_with_metadata('Who?', [])
        api.assert_not_called()
        self.assertIsNone(response['metadata']['model'])
        self.assertIsNone(response['metadata']['usage'])
        self.assertEqual(response['metadata']['sources'], [])

    def test_existing_text_only_interface_is_preserved(self):
        self.assertEqual(self.call(self.completion(), function=generate_answer), 'Salman is an actor. [1]')

    def test_hybrid_metadata_keeps_fusion_separate_from_cosine_similarity(self):
        hit = RetrievalHit(
            1, self.points[0].payload, retrieval_scores={'bm25': 2.1, 'rrf': 1 / 61},
            retrieval_ranks={'bm25': 1},
        )
        source = self.call(self.completion(), points=[hit])['metadata']['sources'][0]
        self.assertIsNone(source['similarity'])
        self.assertEqual(source['retrieval_scores']['bm25'], 2.1)
        self.assertAlmostEqual(source['retrieval_scores']['rrf'], 1 / 61)
        self.assertEqual(source['retrieval_ranks'], {'bm25': 1})

    def test_separate_answers_keep_global_source_labels(self):
        response = self.call(self.completion(), subject='Salman', citation_start=5)
        self.assertEqual(response['metadata']['sources'][0]['label'], '[5]')


if __name__ == '__main__':
    unittest.main()
