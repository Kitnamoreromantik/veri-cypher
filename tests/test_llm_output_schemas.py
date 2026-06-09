import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from llm.output_schemas import Feedback, QueryWithExplanation  # noqa: E402


class QueryWithExplanationTests(unittest.TestCase):
    def test_query_code_must_not_be_blank(self):
        with self.assertRaises(ValidationError):
            QueryWithExplanation(code="   ", code_explanation="")

    def test_query_code_is_stripped(self):
        response = QueryWithExplanation(
            code="  MATCH (n) RETURN count(n)  ",
            code_explanation="Count nodes.",
        )

        self.assertEqual(response.code, "MATCH (n) RETURN count(n)")


class FeedbackTests(unittest.TestCase):
    def test_feedback_is_stripped_and_bounded(self):
        response = Feedback(
            evaluation="Incorrect",
            routing_decision="Revise query",
            feedback=f"  {'x' * 900}  ",
        )

        self.assertLessEqual(len(response.feedback), 800)
        self.assertTrue(response.feedback.endswith("..."))


if __name__ == "__main__":
    unittest.main()
