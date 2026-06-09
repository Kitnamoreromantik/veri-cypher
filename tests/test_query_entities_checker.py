import asyncio
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from graph.nodes.query_entities_checker import (  # noqa: E402
    PROPERTY_SUGGESTION_PROMPT_TOKEN_LIMIT,
    PROPERTY_SUGGESTION_SEMANTIC_CANDIDATE_LIMIT,
    _estimate_prompt_tokens,
    analyze_property_hallucination,
    format_validation_result,
    normalize_property_candidates,
)


class RecordingModel:
    def __init__(self, content: str = "[]"):
        self.content = content
        self.payloads = []

    async def ainvoke(self, payload):
        self.payloads.append(payload)
        return SimpleNamespace(content=self.content)


class QueryEntitiesCheckerPropertyCandidateTests(unittest.TestCase):
    def test_empty_validation_result_is_displayed_as_ok(self):
        self.assertEqual(
            format_validation_result([], "all extracted relationships exist."),
            "OK - all extracted relationships exist.",
        )

    def test_list_property_values_are_flattened_and_deduplicated(self):
        raw_values = [
            ["Belgium", "United States of America"],
            "Austria",
            ["Austria", ["France"]],
            None,
            1940,
        ]

        self.assertEqual(
            normalize_property_candidates(raw_values),
            [
                "Belgium",
                "United States of America",
                "Austria",
                "France",
                "1940",
            ],
        )

    def test_list_member_is_valid_property_candidate(self):
        result = asyncio.run(
            analyze_property_hallucination(
                {"country_of_citizenship": "Austria"},
                {
                    "country_of_citizenship": normalize_property_candidates(
                        [["Belgium", "Austria"]]
                    )
                },
                model=None,
            )
        )

        self.assertIsNone(result)

    def test_empty_candidate_lookup_returns_validation_warning(self):
        result = asyncio.run(
            analyze_property_hallucination(
                {"country_of_citizenship": "Austria"},
                {"country_of_citizenship": []},
                model=None,
            )
        )

        self.assertEqual(result["Suggested node property corrections"], [])
        self.assertIn(
            "No existing non-null values",
            result["Other found semantically relevant property suggestions"],
        )

    def test_large_candidate_pool_uses_bounded_semantic_prompt(self):
        model = RecordingModel('["Natara"]')
        candidates = [
            f"zzzz_unrelated_river_candidate_{index:03d}" for index in range(200)
        ]
        candidates.append("Natara")

        result = asyncio.run(
            analyze_property_hallucination(
                {"name": "Natara River"},
                {"name": candidates},
                model=model,
            )
        )

        self.assertEqual(len(model.payloads), 1)
        prompt = model.payloads[0][0]["content"]
        self.assertIn("Natara", prompt)
        self.assertNotIn("zzzz_unrelated_river_candidate_199", prompt)
        self.assertLessEqual(
            result["Semantic suggestion candidate count"],
            PROPERTY_SUGGESTION_SEMANTIC_CANDIDATE_LIMIT,
        )
        self.assertEqual(result["Total existing candidate count"], len(candidates))
        self.assertLessEqual(
            _estimate_prompt_tokens(prompt),
            PROPERTY_SUGGESTION_PROMPT_TOKEN_LIMIT,
        )

    def test_oversized_bounded_prompt_skips_semantic_llm(self):
        model = RecordingModel('["should not be called"]')
        candidates = ["x" * 12_000 + str(index) for index in range(50)]

        result = asyncio.run(
            analyze_property_hallucination(
                {"name": "missing"},
                {"name": candidates},
                model=model,
            )
        )

        self.assertEqual(model.payloads, [])
        self.assertIn(
            "Semantic suggestion skipped",
            result["Other found semantically relevant property suggestions"],
        )
        self.assertEqual(result["Semantic suggestion candidate count"], 0)
        self.assertGreater(
            result["Semantic suggestion prompt estimated tokens"],
            PROPERTY_SUGGESTION_PROMPT_TOKEN_LIMIT,
        )
