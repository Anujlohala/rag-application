"""The reorganized stages keep snapshots and stored source identities intact."""
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.ingestion.loader import load_documents
from rag.pipeline import index_documents
from rag.vectordb.vector_store import COLLECTION_NAME, store_embeddings


class IndexingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.snapshot = self.root / 'embeddings_output.json'

    def test_loading_chunking_indexing_and_upload_keep_source_identity(self):
        kb = self.root / 'knowledge_base'
        kb.mkdir()
        (kb / 'aamir.txt').write_text('Introduction.\n\nA second paragraph.', encoding='utf-8')
        (kb / 'ignored.md').write_text('Not an input biography.', encoding='utf-8')
        documents = load_documents(kb)
        with patch('rag.pipeline.load_documents', return_value=documents), patch(
            'rag.pipeline.generate_embedding', return_value=[1.0, 0.0]
        ), patch('rag.pipeline.SNAPSHOT_PATH', self.snapshot):
            index_documents()
        self.assertEqual(len(json.loads(self.snapshot.read_text())['chunks']), 2)

        client = QdrantClient(':memory:')
        self.addCleanup(client.close)
        with patch('rag.vectordb.vector_store.SNAPSHOT_PATH', self.snapshot), patch(
            'rag.vectordb.vector_store.VECTOR_SIZE', 2
        ), warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Payload indexes have no effect.*')
            store_embeddings(client)
            # Synchronizing a smaller snapshot removes only the obsolete paragraph.
            data = json.loads(self.snapshot.read_text())
            data['chunks'] = data['chunks'][:1]
            self.snapshot.write_text(json.dumps(data))
            store_embeddings(client)
        points, _ = client.scroll(COLLECTION_NAME, with_payload=True)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].payload['filepath'], 'src/knowledge_base/aamir.txt')
        self.assertEqual(points[0].id, str(uuid5(NAMESPACE_URL, 'src/knowledge_base/aamir.txt:1')))

    def test_empty_input_preserves_existing_snapshot(self):
        self.snapshot.write_text('keep the existing snapshot')
        with patch('rag.pipeline.load_documents', return_value=[]), patch(
            'rag.pipeline.SNAPSHOT_PATH', self.snapshot
        ), patch('rag.pipeline.generate_embedding') as embed:
            with self.assertRaisesRegex(ValueError, 'Saved embeddings were kept'):
                index_documents()
        embed.assert_not_called()
        self.assertEqual(self.snapshot.read_text(), 'keep the existing snapshot')

    def test_missing_input_directory_is_explicit(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Knowledge base folder not found'):
            load_documents(self.root / 'missing')


if __name__ == '__main__':
    unittest.main()
