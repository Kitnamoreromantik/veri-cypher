import unittest

from app.metrics.answer_denotation.metric import (
    answer_cell_f1_norm,
    answer_denotation_result,
    answer_row_f1_norm,
    extract_execution_error,
)


class AnswerDenotationErrorPayloadTests(unittest.TestCase):
    def test_executor_error_answer_scores_zero_with_predicted_error(self):
        error = "Memgraph returned the exception: syntax error"

        result = answer_denotation_result(
            expected_answer="[[39.4]]",
            predicted_answer=[{"error": error}],
        )

        self.assertEqual(result.answer_exact_match_norm, 0.0)
        self.assertEqual(result.answer_cell_f1_norm, 0.0)
        self.assertEqual(result.answer_row_f1_norm, 0.0)
        self.assertEqual(result.predicted_error, error)
        self.assertEqual(result.expected_row_count, 1)
        self.assertEqual(result.expected_column_count, 1)

    def test_stringified_executor_error_answer_is_detected(self):
        error = "Memgraph returned the exception: syntax error"

        result = answer_denotation_result(
            expected_answer="[[39.4]]",
            predicted_answer=f'[{{"error": "{error}"}}]',
        )

        self.assertEqual(result.predicted_error, error)

    def test_error_column_is_not_enough_to_mark_prediction_failed(self):
        self.assertIsNone(extract_execution_error([{"error": "normal value"}]))


class AnswerDenotationExtraColumnTests(unittest.TestCase):
    def test_extra_evidence_column_is_penalized_by_cell_precision(self):
        result = answer_denotation_result(
            expected_answer='[["Boeing 737-500"]]',
            predicted_answer=[
                {
                    "aircraft": "Boeing 737-500",
                    "wingspan": 28.88,
                }
            ],
        )

        self.assertEqual(result.answer_exact_match_norm, 0.0)
        self.assertEqual(result.answer_cell_f1_norm, 2 / 3)
        self.assertEqual(result.answer_row_f1_norm, 0.0)
        self.assertEqual(result.matched_row_count, 0)
        self.assertEqual(result.matched_cell_count, 1)
        self.assertEqual(result.expected_column_count, 1)
        self.assertEqual(result.predicted_column_count, 2)

    def test_missing_expected_column_gets_cell_level_partial_credit(self):
        result = answer_denotation_result(
            expected_answer=[
                {
                    "aircraft": "Boeing 737-500",
                    "wingspan": 28.88,
                }
            ],
            predicted_answer='[["Boeing 737-500"]]',
        )

        self.assertEqual(result.answer_exact_match_norm, 0.0)
        self.assertEqual(result.answer_cell_f1_norm, 2 / 3)
        self.assertEqual(result.answer_row_f1_norm, 0.0)
        self.assertEqual(result.matched_cell_count, 1)
        self.assertEqual(result.expected_column_count, 2)
        self.assertEqual(result.predicted_column_count, 1)

    def test_extra_column_does_not_hide_extra_rows(self):
        result = answer_denotation_result(
            expected_answer='[["Boeing 737-500"]]',
            predicted_answer=[
                {
                    "aircraft": "Boeing 737-500",
                    "wingspan": 28.88,
                },
                {
                    "aircraft": "North American P-51 Mustang",
                    "wingspan": 11.28,
                },
            ],
        )

        self.assertEqual(result.answer_exact_match_norm, 0.0)
        self.assertEqual(result.answer_cell_f1_norm, 0.4)
        self.assertEqual(result.matched_cell_count, 1)

    def test_cell_f1_does_not_preserve_row_associations(self):
        result = answer_denotation_result(
            expected_answer=[
                ["Alice", 10],
                ["Bob", 20],
            ],
            predicted_answer=[
                ["Alice", 20],
                ["Bob", 10],
            ],
        )

        self.assertEqual(result.answer_exact_match_norm, 0.0)
        self.assertEqual(result.answer_cell_f1_norm, 1.0)
        self.assertEqual(result.answer_row_f1_norm, 0.0)
        self.assertEqual(result.matched_row_count, 0)
        self.assertEqual(result.matched_cell_count, 4)

    def test_dict_rows_use_stable_key_order(self):
        result = answer_denotation_result(
            expected_answer=[
                {"name": "Alice", "score": 10},
                {"name": "Bob", "score": 20},
            ],
            predicted_answer=[
                {"score": 10, "name": "Alice"},
                {"name": "Bob", "score": 20},
            ],
        )

        self.assertEqual(result.answer_exact_match_norm, 1.0)
        self.assertEqual(result.answer_cell_f1_norm, 1.0)
        self.assertEqual(result.answer_row_f1_norm, 1.0)

    def test_large_unordered_exact_table_uses_multiset_matching(self):
        expected_answer = [[f"Company {index}", index % 3] for index in range(1000)]
        predicted_answer = list(reversed(expected_answer))

        result = answer_denotation_result(
            expected_answer=expected_answer,
            predicted_answer=predicted_answer,
        )

        self.assertEqual(result.answer_exact_match_norm, 1.0)
        self.assertEqual(result.answer_cell_f1_norm, 1.0)
        self.assertEqual(result.answer_row_f1_norm, 1.0)
        self.assertEqual(result.matched_row_count, 1000)

    def test_close_numeric_values_still_match_with_tolerance(self):
        result = answer_denotation_result(
            expected_answer=[["Alice", 1.0]],
            predicted_answer=[["Alice", 1.0 + 5e-7]],
        )

        self.assertEqual(result.answer_exact_match_norm, 1.0)
        self.assertEqual(result.answer_cell_f1_norm, 1.0)
        self.assertEqual(result.answer_row_f1_norm, 1.0)

    def test_flat_expected_list_is_single_column_table(self):
        result = answer_denotation_result(
            expected_answer='["Boeing 737-500", 28.88]',
            predicted_answer='[["Boeing 737-500", 28.88]]',
        )

        self.assertEqual(result.answer_exact_match_norm, 0.0)
        self.assertEqual(result.expected_row_count, 2)
        self.assertEqual(result.expected_column_count, 1)

    def test_public_f1_functions_are_named(self):
        expected_answer = [["Boeing 737-500", 28.88]]
        predicted_answer = '[["Boeing 737-500"]]'

        self.assertEqual(
            answer_cell_f1_norm(
                expected_answer=expected_answer,
                predicted_answer=predicted_answer,
            ),
            2 / 3,
        )
        self.assertEqual(
            answer_row_f1_norm(
                expected_answer=expected_answer,
                predicted_answer=predicted_answer,
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
