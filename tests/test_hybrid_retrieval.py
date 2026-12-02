"""Hybrid recall, ranking math, and compatibility with the dense pipeline."""
import math
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.retrieval.bm25 import BM25Index, load_bm25_index, tokenize
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.retriever import COLLECTION_NAME, search_chunks
from rag.retrieval.results import RetrievalHit


def point(point_id, text='', score=0.5, source='aamir.txt', paragraph=1):
    return SimpleNamespace(id=point_id, score=score, payload={
        'content': text, 'source': source, 'paragraph_number': paragraph,
    })


class BM25Tests(unittest.TestCase):
    def test_formula_includes_idf_term_frequency_and_document_length(self):
        index = BM25Index([point(1, 'rare rare filler'), point(2, 'filler')])
        result = index.search('rare', limit=2)
        expected = math.log(2) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / 2))
        self.assertEqual([p.id for p in result], [1])
        self.assertAlmostEqual(result[0].retrieval_scores['bm25'], expected)
        self.assertIsNone(result[0].score)

    def test_case_punctuation_numbers_unicode_and_repeated_terms(self):
        self.assertEqual(tokenize('ZXQ-771, CAFÉ_name!'), ['zxq', '771', 'café', 'name'])
        index = BM25Index([point(1, 'ZXQ-771'), point(2, 'other')])
        single = index.search('zxq', limit=1)[0].retrieval_scores
        self.assertEqual(index.search('ZXQ zxq', limit=1)[0].retrieval_scores, single)

    def test_length_normalization_prefers_shorter_matching_document(self):
        index = BM25Index([point(1, 'rare ' + 'filler ' * 20), point(2, 'rare')])
        self.assertEqual([p.id for p in index.search('rare', limit=2)], [2, 1])

    def test_source_filter_applies_before_limit(self):
        index = BM25Index([point(1, 'rare', source='salman.txt'), point(2, 'rare filler')])
        self.assertEqual([p.id for p in index.search('rare', limit=1, source='aamir.txt')], [2])

    def test_empty_or_unknown_query_returns_no_arbitrary_matches(self):
        for points in ([], [point(1, ''), point(2, 'word')]):
            index = BM25Index(points)
            self.assertEqual(index.search('unseen', limit=2), [])
            self.assertEqual(index.search('!!!', limit=2), [])

    def test_invalid_parameters_are_rejected(self):
        for kwargs in ({'k1': 0}, {'k1': float('inf')}, {'b': -1}, {'b': 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BM25Index([], **kwargs)


class FusionTests(unittest.TestCase):
    def test_agreement_beats_single_list_winners_and_retains_distinct_scores(self):
        dense = [point(1, score=1000), point(2, score=0.2)]
        sparse = [RetrievalHit(3, {}, retrieval_scores={'bm25': 100000}),
                  RetrievalHit(2, {}, retrieval_scores={'bm25': 0.1})]
        fused = reciprocal_rank_fusion(dense, sparse, limit=3, k=60)
        self.assertEqual([p.id for p in fused], [2, 1, 3])
        self.assertAlmostEqual(fused[0].retrieval_scores['rrf'], 2 / 62)
        self.assertEqual(fused[0].retrieval_ranks, {'dense': 2, 'bm25': 2})
        self.assertEqual(fused[0].score, 0.2)
        self.assertIsNone(fused[2].score)
        self.assertFalse(hasattr(dense[0], 'retrieval_scores'))

    def test_duplicate_ids_vote_once_per_list_and_ties_are_deterministic(self):
        fused = reciprocal_rank_fusion(
            [point(2), point(2)], [RetrievalHit(1, {}, retrieval_scores={'bm25': 2})],
            limit=3,
        )
        self.assertEqual([p.id for p in fused], [1, 2])
        self.assertAlmostEqual(fused[1].retrieval_scores['rrf'], 1 / 61)

    def test_empty_lists_single_branch_and_invalid_settings(self):
        self.assertEqual(reciprocal_rank_fusion([], [], limit=1), [])
        self.assertEqual(reciprocal_rank_fusion([point(7)], [], limit=1)[0].id, 7)
        for kwargs in ({'k': 0}, {'k': float('nan')}, {'limit': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reciprocal_rank_fusion([], [], **({'limit': 1} | kwargs))


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(':memory:')
        self.addCleanup(self.client.close)
        self.client.create_collection(COLLECTION_NAME, vectors_config=VectorParams(
            size=2, distance=Distance.COSINE,
        ))
        rows = [
            (1, [1.0, 0.0], 'General film information.', 'aamir.txt', 1),
            (2, [0.9, 0.1], 'A popular movie.', 'aamir.txt', 2),
            (3, [0.8, 0.2], 'Awards and interviews.', 'aamir.txt', 3),
            (4, [-1.0, 0.0], 'The ZXQ-771 project.', 'aamir.txt', 4),
            (5, [0.0, 1.0], 'The ZXQ-771 project.', 'salman.txt', 1),
        ]
        self.client.upsert(COLLECTION_NAME, points=[PointStruct(
            id=point_id, vector=vector,
            payload={'content': text, 'source': source, 'paragraph_number': paragraph},
        ) for point_id, vector, text, source, paragraph in rows])
        embedding = patch('rag.retrieval.retriever.generate_embedding', return_value=[1.0, 0.0])
        embedding.start()
        self.addCleanup(embedding.stop)

    def test_keyword_match_outside_dense_candidate_pool_is_recovered(self):
        dense = search_chunks(self.client, 'ZXQ-771', subjects=[], strategy='dense', limit=2)
        hybrid = search_chunks(
            self.client, 'ZXQ-771', subjects=[], strategy='hybrid', limit=2, candidate_limit=2,
        )
        self.assertEqual([p.id for p in dense], [1, 2])
        self.assertIn(4, [p.id for p in hybrid])
        recovered = next(p for p in hybrid if p.id == 4)
        self.assertIsNone(recovered.score)
        self.assertIn('bm25', recovered.retrieval_scores)
        self.assertNotIn('dense', recovered.retrieval_scores)

    def test_dense_strategy_does_not_read_corpus_for_bm25(self):
        with patch.object(self.client, 'scroll', side_effect=AssertionError('Unexpected corpus read')):
            search_chunks(self.client, 'ZXQ-771', subjects=[], strategy='dense')

    def test_paginated_index_reads_entire_collection_without_vectors(self):
        with patch.object(self.client, 'scroll', wraps=self.client.scroll) as scroll:
            index = load_bm25_index(self.client, COLLECTION_NAME, page_size=2)
        self.assertEqual(index.size, 5)
        self.assertEqual(scroll.call_count, 3)
        self.assertTrue(all(call.kwargs['with_vectors'] is False for call in scroll.call_args_list))

    def test_subjects_keep_isolated_budgets_introductions_and_following_paragraphs(self):
        subjects = [
            {'source': 'aamir.txt', 'question': 'ZXQ-771'},
            {'source': 'salman.txt', 'question': 'ZXQ-771'},
        ]
        with patch('rag.retrieval.retriever.PER_SOURCE_LIMIT', 1), patch(
            'rag.retrieval.retriever.load_bm25_index', wraps=load_bm25_index,
        ) as load:
            results = search_chunks(self.client, 'ZXQ-771', subjects=subjects,
                                    strategy='hybrid', limit=1, candidate_limit=4)
        load.assert_called_once()
        self.assertEqual({p.payload['source'] for p in results}, {'aamir.txt', 'salman.txt'})
        self.assertIn(1, [p.id for p in results])  # Introduction preserved.
        self.assertIn(4, [p.id for p in results])  # Fused keyword result preserved.
        self.assertEqual(len(results), len({p.id for p in results}))
        fused = next(p for p in results if p.id == 4)
        self.assertIn('rrf', fused.retrieval_scores)

    def test_continuation_and_intro_preserve_fused_metadata_on_overlap(self):
        with patch('rag.retrieval.retriever.PER_SOURCE_LIMIT', 1):
            results = search_chunks(self.client, 'popular movie',
                                    subjects=[{'source': 'aamir.txt', 'question': 'popular movie'}],
                                    strategy='hybrid', limit=1)
        self.assertEqual({p.id for p in results}, {1, 2, 3})
        self.assertIn('rrf', next(p for p in results if p.id == 2).retrieval_scores)

    def test_no_keyword_match_preserves_dense_rank_order(self):
        dense = search_chunks(self.client, 'unmatched', subjects=[], strategy='dense')
        hybrid = search_chunks(self.client, 'unmatched', subjects=[], strategy='hybrid')
        self.assertEqual([p.id for p in dense], [p.id for p in hybrid])

    def test_next_request_sees_uploaded_changes(self):
        first = load_bm25_index(self.client, COLLECTION_NAME)
        self.client.delete(COLLECTION_NAME, points_selector=[4, 5])
        second = load_bm25_index(self.client, COLLECTION_NAME)
        self.assertEqual(len(first.search('ZXQ-771', limit=3)), 2)
        self.assertEqual(second.search('ZXQ-771', limit=3), [])

    def test_invalid_strategy_and_hybrid_settings_fail_before_io(self):
        for kwargs in ({'strategy': 'typo'}, {'candidate_limit': 0}, {'rrf_k': -1}):
            with self.subTest(kwargs=kwargs), patch.object(self.client, 'scroll') as scroll:
                with self.assertRaises(ValueError):
                    search_chunks(self.client, 'question', **kwargs)
                scroll.assert_not_called()


if __name__ == '__main__':
    unittest.main()
