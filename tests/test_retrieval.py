"""Regression checks for retrieving more than one named biography."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.retrieval.retriever import named_subjects, search_chunks, subject_query
from rag.vectordb.vector_store import COLLECTION_NAME


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        kb = root / 'src' / 'knowledge_base'
        kb.mkdir(parents=True)
        for source in ['aamir.txt', 'salman.txt', 'shahrukh.txt']:
            (kb / source).touch()
        self.root_patch = patch('rag.retrieval.retriever.KNOWLEDGE_BASE', kb)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.embedding_patch = patch('rag.retrieval.retriever.generate_embedding', return_value=[1.0, 0.0])
        self.embedding_patch.start()
        self.addCleanup(self.embedding_patch.stop)
        self.client = QdrantClient(':memory:')
        self.addCleanup(self.client.close)
        self.client.create_collection(
            COLLECTION_NAME, vectors_config=VectorParams(size=2, distance=Distance.COSINE)
        )
        # Aamir's anecdotes outrank both introductions for the global vector.
        rows = [
            ('aamir.txt', 1, [0.1, 1.0]),
            ('aamir.txt', 2, [1.0, 0.0]),
            ('aamir.txt', 3, [1.0, 0.1]),
            ('aamir.txt', 4, [1.0, 0.2]),
            ('aamir.txt', 5, [-1.0, 0.0]),
            ('salman.txt', 1, [0.2, 1.0]),
            ('salman.txt', 2, [0.3, 1.0]),
            ('shahrukh.txt', 1, [0.1, 1.0]),
        ]
        self.client.upsert(COLLECTION_NAME, points=[
            PointStruct(id=i, vector=vector, payload={
                'source': source, 'paragraph_number': paragraph,
                'content': f'{source}, paragraph {paragraph}',
            }) for i, (source, paragraph, vector) in enumerate(rows)
        ])

    def test_both_named_people_have_introductions(self):
        results = search_chunks(self.client, 'do you know who salman and aamir are?')
        intros = {p.payload['source'] for p in results if p.payload['paragraph_number'] == 1}
        self.assertEqual(intros, {'salman.txt', 'aamir.txt'})
        self.assertEqual(len(results), len({p.id for p in results}))

    def test_single_person_keeps_relevant_detail(self):
        results = search_chunks(self.client, 'Tell me about AAMIR')
        self.assertTrue(all(p.payload['source'] == 'aamir.txt' for p in results))
        self.assertIn(2, [p.payload['paragraph_number'] for p in results])
        self.assertIn(1, [p.payload['paragraph_number'] for p in results])

    def test_multiple_people_do_not_reduce_each_persons_search_budget(self):
        results = search_chunks(self.client, 'What are the children names of Aamir and Salman?')
        aamir_paragraphs = {p.payload['paragraph_number'] for p in results if p.payload['source'] == 'aamir.txt'}
        self.assertTrue({1, 2, 3, 4}.issubset(aamir_paragraphs))

    def test_each_person_gets_a_separate_question_embedding(self):
        with patch('rag.retrieval.retriever.generate_embedding', return_value=[1.0, 0.0]) as embed:
            search_chunks(self.client, 'What are the children names of Aamir Khan and Shah Rukh Khan?')
        questions = [call.args[0].lower() for call in embed.call_args_list]
        self.assertEqual(len(questions), 2)
        self.assertIn('aamir khan', questions[0])
        self.assertNotIn('shah rukh', questions[0])
        self.assertIn('shah rukh khan', questions[1])
        self.assertNotIn('aamir', questions[1])
        self.assertTrue(all('children' in question for question in questions))

    def test_next_paragraph_can_supply_low_similarity_continuation(self):
        results = search_chunks(self.client, 'What are Aamir children names?')
        self.assertIn(5, [point.payload['paragraph_number'] for point in results])

    def test_spaced_name_matches_biography(self):
        results = search_chunks(self.client, 'Who is Shah Rukh Khan?')
        self.assertEqual({p.payload['source'] for p in results}, {'shahrukh.txt'})

    def test_amir_alias_retrieves_aamir_introduction(self):
        with patch('rag.retrieval.retriever.generate_embedding', return_value=[1.0, 0.0]) as embed:
            results = search_chunks(self.client, 'when was amir khan came to earth')
        self.assertEqual({p.payload['source'] for p in results}, {'aamir.txt'})
        self.assertIn(1, [p.payload['paragraph_number'] for p in results])
        self.assertIn('Aamir Khan', embed.call_args.args[0])

    def test_alias_and_other_actor_keep_separate_questions(self):
        question = 'When were AMIR KHAN and Salman Khan born?'
        subjects = named_subjects(question)
        self.assertEqual([s['source'] for s in subjects], ['aamir.txt', 'salman.txt'])
        aamir_question = subject_query(question, subjects[0], subjects)
        self.assertIn('Aamir Khan', aamir_question)
        self.assertNotIn('Salman', aamir_question)

    def test_alias_does_not_match_inside_an_unrelated_name(self):
        self.assertEqual(named_subjects('Who is Amira Khan?'), [])

    def test_unnamed_question_uses_global_top_three(self):
        results = search_chunks(self.client, 'Which films won awards?')
        self.assertEqual(len(results), 3)
        self.assertEqual({p.payload['paragraph_number'] for p in results}, {2, 3, 4})

    def test_partial_names_do_not_select_a_person(self):
        results = search_chunks(self.client, 'Who is salmanella?')
        self.assertEqual({p.payload['source'] for p in results}, {'aamir.txt'})


if __name__ == '__main__':
    unittest.main()
