"""CLI strategy selection reaches the retrieval pipeline without cloud calls."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag.cli import main, query_question


class CLIStrategyTests(unittest.TestCase):
    def test_default_and_explicit_strategies_are_dispatched(self):
        for arguments, expected in (([], 'hybrid'), (['query', '--strategy', 'dense'], 'dense'),
                                    (['query', '--strategy', 'hybrid'], 'hybrid')):
            with self.subTest(arguments=arguments), patch('sys.argv', ['main.py', *arguments]), patch(
                'rag.cli.query_question'
            ) as query, patch('rag.cli.load_dotenv'):
                main()
            query.assert_called_once_with(strategy=expected)

    def test_query_forwards_strategy_and_closes_client(self):
        client = Mock()
        with patch('builtins.input', return_value='Which films?'), patch(
            'rag.cli.named_subjects', return_value=[]
        ), patch('rag.cli.create_client', return_value=client), patch(
            'rag.cli.search_chunks', return_value=[]
        ) as search, redirect_stdout(io.StringIO()):
            query_question(strategy='dense')
        search.assert_called_once_with(client, 'Which films?', subjects=[], strategy='dense')
        client.close.assert_called_once()

    def test_client_is_closed_when_retrieval_fails(self):
        client = Mock()
        with patch('builtins.input', return_value='Which films?'), patch(
            'rag.cli.named_subjects', return_value=[]
        ), patch('rag.cli.create_client', return_value=client), patch(
            'rag.cli.search_chunks', side_effect=RuntimeError('Retrieval failed')
        ), self.assertRaisesRegex(RuntimeError, 'Retrieval failed'):
            query_question(strategy='hybrid')
        client.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
