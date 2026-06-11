import asyncio
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from main import run_single_question  # noqa: E402


class FakeGraph:
    def __init__(self, states):
        self.states = states

    async def astream(self, _initial_state, config=None):
        del config
        for state in self.states:
            yield state

    def get_state(self, config=None):
        del config
        return {}


def executor_state(query, result):
    return {
        "🔄 Executor": {
            "query": query,
            "query_result": result,
        }
    }


def evaluator_state(query, result, route, evaluation):
    return {
        "⚖️ Query evaluator": {
            "query": query,
            "query_result": result,
            "query_routing_decision": route,
            "query_evaluation": evaluation,
            "query_feedback": "feedback",
        }
    }


class QuestionAttemptSelectionTests(unittest.TestCase):
    def test_nonconverged_final_error_uses_latest_executable_attempt(self):
        first_result = [{"name": "Alice"}]
        final_error = [{"error": "Memgraph returned the exception: syntax error"}]
        graph = FakeGraph(
            [
                executor_state("MATCH ok RETURN n", first_result),
                evaluator_state(
                    "MATCH ok RETURN n",
                    first_result,
                    "Revise query",
                    "Incorrect",
                ),
                executor_state("MATCH broken", final_error),
                evaluator_state(
                    "MATCH broken",
                    final_error,
                    "Revise query",
                    "Error or empty",
                ),
            ]
        )

        result = asyncio.run(
            run_single_question(
                graph,
                question="Who is present?",
                question_number=1,
                max_attempts=2,
            )
        )

        self.assertEqual(result.predicted_answer, first_result)
        self.assertEqual(result.predicted_code, "MATCH ok RETURN n")
        self.assertFalse(result.metadata["converged"])
        self.assertTrue(result.metadata["max_attempts_reached"])
        self.assertEqual(result.metadata["selected_attempt"], 1)
        self.assertEqual(
            result.metadata["selected_attempt_policy"],
            "best_executable_fallback",
        )

    def test_nonconverged_final_executable_keeps_final_attempt(self):
        first_result = [{"name": "Alice"}]
        final_result = [{"name": "Bob"}]
        graph = FakeGraph(
            [
                executor_state("MATCH first RETURN n", first_result),
                evaluator_state(
                    "MATCH first RETURN n",
                    first_result,
                    "Revise query",
                    "Incorrect",
                ),
                executor_state("MATCH final RETURN n", final_result),
                evaluator_state(
                    "MATCH final RETURN n",
                    final_result,
                    "Revise query",
                    "Incorrect",
                ),
            ]
        )

        result = asyncio.run(
            run_single_question(
                graph,
                question="Who is present?",
                question_number=1,
                max_attempts=2,
            )
        )

        self.assertEqual(result.predicted_answer, final_result)
        self.assertEqual(result.predicted_code, "MATCH final RETURN n")
        self.assertFalse(result.metadata["converged"])
        self.assertEqual(result.metadata["selected_attempt"], 2)
        self.assertEqual(
            result.metadata["selected_attempt_policy"],
            "final_executable_nonconverged",
        )


if __name__ == "__main__":
    unittest.main()
