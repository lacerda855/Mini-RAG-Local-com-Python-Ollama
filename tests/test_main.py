import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from main import ask_ollama, load_chunks, retrieve_top_k


class LoadChunksTests(unittest.TestCase):
    def test_reads_text_files_and_splits_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            docs_dir = Path(temporary_directory)
            (docs_dir / "b.txt").write_text("ignored", encoding="utf-8")
            (docs_dir / "a.txt").write_text("one two three", encoding="utf-8")

            chunks = load_chunks(docs_dir, chunk_size=7)

        self.assertEqual(
            chunks,
            [
                {"source": "a.txt", "content": "one two"},
                {"source": "a.txt", "content": "three"},
                {"source": "b.txt", "content": "ignored"},
            ],
        )

    def test_rejects_non_positive_chunk_size(self) -> None:
        with self.assertRaises(ValueError):
            load_chunks(Path("docs"), chunk_size=0)


class RetrieveTopKTests(unittest.TestCase):
    def test_returns_matching_chunks_with_scores(self) -> None:
        chunks = [
            {"source": "books.txt", "content": "A biblioteca armazena livros."},
            {"source": "weather.txt", "content": "O clima está ensolarado."},
        ]

        results = retrieve_top_k("livros", chunks, k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "books.txt")
        self.assertGreater(results[0]["score"], 0)

    def test_returns_empty_for_empty_or_unsearchable_input(self) -> None:
        self.assertEqual(retrieve_top_k("consulta", [], k=3), [])
        self.assertEqual(
            retrieve_top_k("!!!", [{"source": "empty.txt", "content": "!!!"}]),
            [],
        )


class AskOllamaTests(unittest.TestCase):
    @patch("main.requests.post")
    def test_returns_structured_answer(self, post: Mock) -> None:
        post.return_value.json.return_value = {
            "response": (
                '{"resumo":"Encontrado","fontes":["books.txt"],'
                '"confianca":"alta"}'
            )
        }
        context = [
            {
                "source": "books.txt",
                "content": "A biblioteca armazena livros.",
                "score": 0.8,
            }
        ]

        result = ask_ollama("O que a biblioteca armazena?", context)

        self.assertEqual(result["resumo"], "Encontrado")
        self.assertEqual(result["fontes"], ["books.txt"])
        post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
