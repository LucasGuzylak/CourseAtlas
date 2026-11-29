import unittest
from unittest.mock import MagicMock, patch

from courseatlas import llm, pipeline
from courseatlas.schemas import AnswerResult

HISTORY = [
    {"role": "user", "content": "How does a carry look-ahead adder work?"},
    {"role": "assistant", "content": "It computes carries in parallel using generate and propagate signals [1]."},
]


class RewriteQueryTests(unittest.TestCase):
    def test_no_history_skips_llm(self) -> None:
        with patch("courseatlas.llm.ChatOllama") as mock_cls:
            self.assertEqual(llm.rewrite_query("What is a mux?", []), "What is a mux?")
            mock_cls.assert_not_called()

    def test_follow_up_is_rewritten(self) -> None:
        with patch("courseatlas.llm.ChatOllama") as mock_cls:
            mock_cls.return_value.invoke.return_value = MagicMock(
                content='<think>hmm</think>"Explain carry look-ahead adders more simply"'
            )
            result = llm.rewrite_query("Can you explain that more simply?", HISTORY)
        self.assertEqual(result, "Explain carry look-ahead adders more simply")
        prompt = mock_cls.return_value.invoke.call_args[0][0][1].content
        self.assertIn("carry look-ahead adder", prompt)

    def test_llm_error_falls_back_to_original(self) -> None:
        with patch("courseatlas.llm.ChatOllama") as mock_cls:
            mock_cls.return_value.invoke.side_effect = ConnectionError("down")
            self.assertEqual(llm.rewrite_query("Why?", HISTORY), "Why?")

    def test_empty_reply_falls_back_to_original(self) -> None:
        with patch("courseatlas.llm.ChatOllama") as mock_cls:
            mock_cls.return_value.invoke.return_value = MagicMock(content="  ")
            self.assertEqual(llm.rewrite_query("Why?", HISTORY), "Why?")


class AnswerUsesRewriteTests(unittest.TestCase):
    def test_search_uses_rewrite_but_answer_uses_original(self) -> None:
        with (
            patch("courseatlas.llm.rewrite_query", return_value="standalone question") as mock_rewrite,
            patch("courseatlas.pipeline.retrieve", return_value=[]) as mock_retrieve,
            patch("courseatlas.llm.generate_answer", return_value=AnswerResult(text="ok")) as mock_generate,
        ):
            pipeline.answer("class1", "Why?", HISTORY)

        mock_rewrite.assert_called_once_with("Why?", HISTORY)
        self.assertEqual(mock_retrieve.call_args.kwargs["query"], "standalone question")
        self.assertEqual(mock_generate.call_args.kwargs["query"], "Why?")


if __name__ == "__main__":
    unittest.main()
