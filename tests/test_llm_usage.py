import asyncio
from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

from langchain_core.messages import AIMessage, SystemMessage

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from utils.code import LLMInvocationError, try_invoke_with_retries  # noqa: E402
from utils.llm_usage import (  # noqa: E402
    USAGE_SESSION_KEY,
    extract_usage,
    new_usage_tracker,
    usage_snapshot,
)
from utils.session import QASessionContext  # noqa: E402


def usage_message() -> AIMessage:
    return AIMessage(
        content="ok",
        response_metadata={
            "id": "gen-123",
            "model_name": "openrouter:test/model",
            "token_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "total_tokens": 125,
                "completion_tokens_details": {"reasoning_tokens": 7},
                "prompt_tokens_details": {
                    "cached_tokens": 13,
                    "cache_write_tokens": 17,
                },
                "cost": 0.0042,
            },
        },
    )


@dataclass
class ParsedResponse:
    value: str


class StructuredFakeModel:
    async def ainvoke(self, payload):
        return {
            "raw": usage_message(),
            "parsed": ParsedResponse(value="parsed"),
            "parsing_error": None,
        }


class AlwaysFailingModel:
    async def ainvoke(self, payload):
        raise ConnectionError("vpn disconnected")


class ContextLengthFailingModel:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, payload):
        self.calls += 1
        raise ValueError(
            "This endpoint's maximum context length is 262144 tokens. "
            "Please reduce the length of either one."
        )


class CompletionLengthThenSuccessModel:
    def __init__(self):
        self.payloads = []

    async def ainvoke(self, payload):
        self.payloads.append(payload)
        if len(self.payloads) == 1:
            raise ValueError(
                "LengthFinishReasonError: Could not parse response content as "
                "the length limit was reached"
            )
        return "ok"


class RebindableCompletionLengthThenSuccessModel:
    def __init__(self, *, max_tokens=1024, calls=None):
        self.max_tokens = max_tokens
        self.calls = [] if calls is None else calls

    def bind(self, **kwargs):
        return RebindableCompletionLengthThenSuccessModel(
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            calls=self.calls,
        )

    async def ainvoke(self, payload):
        self.calls.append({"max_tokens": self.max_tokens, "payload": payload})
        if len(self.calls) == 1:
            raise ValueError(
                "LengthFinishReasonError: Could not parse response content as "
                "the length limit was reached"
            )
        return "ok"


class CompletionLengthFailingModel:
    async def ainvoke(self, payload):
        raise ValueError(
            "LengthFinishReasonError: Could not parse response content as "
            "the length limit was reached"
        )


class LLMUsageTests(unittest.TestCase):
    def test_extracts_openrouter_usage_from_response_metadata(self):
        usage = extract_usage(usage_message())

        self.assertEqual(usage["prompt_tokens"], 100)
        self.assertEqual(usage["completion_tokens"], 25)
        self.assertEqual(usage["total_tokens"], 125)
        self.assertEqual(usage["reasoning_tokens"], 7)
        self.assertEqual(usage["cached_tokens"], 13)
        self.assertEqual(usage["cache_write_tokens"], 17)
        self.assertEqual(usage["cost"], 0.0042)

    def test_retry_helper_records_structured_output_usage_in_session(self):
        session = QASessionContext()
        session.activate()
        session.set(USAGE_SESSION_KEY, new_usage_tracker())

        result = asyncio.run(
            try_invoke_with_retries(
                StructuredFakeModel(),
                [],
                max_retries=1,
                node_name="Structured node",
            )
        )

        tracker = session.get(USAGE_SESSION_KEY)
        self.assertEqual(result, ParsedResponse(value="parsed"))
        self.assertEqual(tracker["llm_calls"], 1)
        self.assertEqual(tracker["prompt_tokens"], 100)
        self.assertEqual(tracker["completion_tokens"], 25)
        self.assertEqual(tracker["total_tokens"], 125)
        self.assertEqual(tracker["reasoning_tokens"], 7)
        self.assertEqual(tracker["by_node"]["Structured node"]["llm_calls"], 1)
        self.assertEqual(tracker["calls"][0]["model"], "openrouter:test/model")

    def test_usage_snapshot_can_omit_detailed_usage(self):
        tracker = new_usage_tracker()
        tracker["by_node"]["Query generator"] = {"llm_calls": 1}
        tracker["calls"].append({"node_name": "Query generator"})

        snapshot = usage_snapshot(
            tracker,
            include_by_node=False,
            include_calls=False,
        )

        self.assertNotIn("by_node", snapshot)
        self.assertNotIn("calls", snapshot)
        self.assertIn("by_node", tracker)
        self.assertIn("calls", tracker)

    def test_retry_helper_raises_after_exhausted_llm_api_retries(self):
        with self.assertRaises(LLMInvocationError) as caught:
            asyncio.run(
                try_invoke_with_retries(
                    AlwaysFailingModel(),
                    [],
                    max_retries=2,
                    delay=0,
                    node_name="Query generator",
                )
            )

        self.assertEqual(caught.exception.node_name, "Query generator")
        self.assertEqual(caught.exception.attempts, 2)
        self.assertIn("ConnectionError", caught.exception.last_error)

    def test_retry_helper_tightens_payload_after_completion_length_error(self):
        model = CompletionLengthThenSuccessModel()

        result = asyncio.run(
            try_invoke_with_retries(
                model,
                [],
                max_retries=2,
                delay=0,
                node_name="Query evaluator",
            )
        )

        self.assertEqual(result, "ok")
        self.assertEqual(len(model.payloads), 2)
        self.assertEqual(model.payloads[0], [])
        self.assertIsInstance(model.payloads[1][0], SystemMessage)
        self.assertIn("under 350 characters", model.payloads[1][0].content)

    def test_retry_helper_expands_max_tokens_after_completion_length_error(self):
        model = RebindableCompletionLengthThenSuccessModel()

        result = asyncio.run(
            try_invoke_with_retries(
                model,
                [],
                max_retries=2,
                delay=0,
                node_name="Query generator",
            )
        )

        self.assertEqual(result, "ok")
        self.assertEqual([call["max_tokens"] for call in model.calls], [1024, 2048])
        self.assertIsInstance(model.calls[1]["payload"][0], SystemMessage)
        self.assertIn("under 350 characters", model.calls[1]["payload"][0].content)

    def test_retry_helper_merges_compact_instruction_into_existing_system_message(self):
        model = CompletionLengthThenSuccessModel()

        result = asyncio.run(
            try_invoke_with_retries(
                model,
                [SystemMessage(content="Base instruction.")],
                max_retries=2,
                delay=0,
                node_name="Query evaluator",
            )
        )

        self.assertEqual(result, "ok")
        self.assertEqual(len(model.payloads[1]), 1)
        self.assertIn("Base instruction.", model.payloads[1][0].content)
        self.assertIn("under 350 characters", model.payloads[1][0].content)

    def test_retry_helper_reports_completion_length_exhaustion(self):
        with self.assertRaises(LLMInvocationError) as caught:
            asyncio.run(
                try_invoke_with_retries(
                    CompletionLengthFailingModel(),
                    [],
                    max_retries=2,
                    delay=0,
                    node_name="Query evaluator",
                )
            )

        self.assertEqual(
            caught.exception.failure_kind,
            "llm_completion_length_exceeded",
        )

    def test_retry_helper_does_not_retry_context_length_errors(self):
        model = ContextLengthFailingModel()

        with self.assertRaises(LLMInvocationError) as caught:
            asyncio.run(
                try_invoke_with_retries(
                    model,
                    [],
                    max_retries=5,
                    delay=0,
                    node_name="Query evaluator",
                )
            )

        self.assertEqual(model.calls, 1)
        self.assertEqual(caught.exception.node_name, "Query evaluator")
        self.assertEqual(caught.exception.attempts, 1)
        self.assertEqual(
            caught.exception.failure_kind,
            "llm_context_length_exceeded",
        )


if __name__ == "__main__":
    unittest.main()
