"""Deterministic and heuristic error analysis over saved experiment outputs."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

try:
    from metrics.answer_denotation.metric import normalize_answer_table
except Exception:  # pragma: no cover - script still works without this helper.
    normalize_answer_table = None  # type: ignore[assignment]

from error_analysis.io import (
    load_result_examples,
    load_sidecars,
    result_metadata,
    rows_by_example_index,
)
from error_analysis.models import (
    ExampleAnalysis,
    GraphSchema,
    ManualAnnotation,
    as_optional_float,
    as_optional_str,
)
from error_analysis.query_features import extract_query_shape
from error_analysis.schema import load_graph_schema, schema_based_labels
from error_analysis.taxonomy import ERROR_CATEGORIES, sort_labels


def analyze_result_paths(
    result_paths: list[Path],
    *,
    schema_dir: Path,
    manual_annotations: dict[tuple[str, int], ManualAnnotation],
    use_candidates_as_labels: bool,
) -> list[ExampleAnalysis]:
    schemas: dict[str, GraphSchema] = {}
    analyses: list[ExampleAnalysis] = []
    for result_path in result_paths:
        sidecars = load_sidecars(result_path)
        metadata = result_metadata(result_path, sidecars)
        graph = metadata.get("graph")
        schema = None
        if graph:
            schema = schemas.setdefault(
                graph,
                load_graph_schema(schema_dir, graph),
            )
        analyses.extend(
            analyze_result_file(
                result_path=result_path,
                sidecars=sidecars,
                metadata=metadata,
                schema=schema,
                manual_annotations=manual_annotations,
                use_candidates_as_labels=use_candidates_as_labels,
            )
        )
    return analyses


def analyze_result_file(
    *,
    result_path: Path,
    sidecars: dict[str, dict[str, Any]],
    metadata: dict[str, str | None],
    schema: GraphSchema | None,
    manual_annotations: dict[tuple[str, int], ManualAnnotation],
    use_candidates_as_labels: bool,
) -> list[ExampleAnalysis]:
    examples = load_result_examples(result_path)
    sidecar_results = {
        name: rows_by_example_index(payload.get("results"))
        for name, payload in sidecars.items()
    }
    experiment_result_id = str(metadata["experiment_result_id"])

    analyses: list[ExampleAnalysis] = []
    for index, example in enumerate(examples, start=1):
        metrics = {
            name: rows.get(index, {}) for name, rows in sidecar_results.items()
        }
        analysis = analyze_example(
            example=example,
            metrics=metrics,
            metadata=metadata,
            experiment_result_id=experiment_result_id,
            example_index=index,
            schema=schema,
            manual_annotation=manual_annotations.get((experiment_result_id, index)),
            use_candidates_as_labels=use_candidates_as_labels,
        )
        analyses.append(analysis)
    return analyses


def analyze_example(
    *,
    example: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    metadata: dict[str, str | None],
    experiment_result_id: str,
    example_index: int,
    schema: GraphSchema | None,
    manual_annotation: ManualAnnotation | None,
    use_candidates_as_labels: bool,
) -> ExampleAnalysis:
    question = as_optional_str(example.get("question"))
    expected_code = as_optional_str(
        example.get("expected_code")
        or metrics.get("execution_accuracy", {}).get("expected_code")
        or metrics.get("answer_denotation", {}).get("expected_code")
    )
    predicted_code = as_optional_str(
        example.get("predicted_code")
        or metrics.get("execution_accuracy", {}).get("predicted_code")
        or metrics.get("answer_denotation", {}).get("predicted_code")
    )
    expected_answer = example.get(
        "expected_answer",
        metrics.get("answer_denotation", {}).get("expected_answer"),
    )
    predicted_answer = example.get(
        "predicted_answer",
        metrics.get("answer_denotation", {}).get("predicted_answer"),
    )

    executable_row = metrics.get("executable", {})
    execution_row = metrics.get("execution_accuracy", {})
    answer_row = metrics.get("answer_denotation", {})
    provenance_row = metrics.get("provenance_subgraph_jaccard_similarity", {})
    pred_error = as_optional_str(
        executable_row.get("pred_error") or execution_row.get("pred_error")
    )
    answer_exact_match_norm = as_optional_float(
        answer_row.get("answer_exact_match_norm")
    )
    execution_accuracy = as_optional_float(execution_row.get("execution_accuracy"))
    correct = is_correct(
        execution_accuracy=execution_accuracy,
        answer_exact_match_norm=answer_exact_match_norm,
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
    )

    auto_labels: set[str] = set()
    notes: set[str] = set()
    if not correct:
        if pred_error:
            auto_labels.add("Syntax Error")
            notes.add(f"Non-executable predicted query: {pred_error}")
        if schema is not None and predicted_code:
            schema_labels, schema_notes = schema_based_labels(predicted_code, schema)
            auto_labels.update(schema_labels)
            notes.update(schema_notes)
        if has_deduplication_error(expected_answer, predicted_answer, expected_code):
            auto_labels.add("Incorrect Deduplication")
            notes.add(
                "Expected and predicted answers have the same unique rows but "
                "different multiplicities."
            )

    candidate_labels: set[str] = set()
    if not correct and expected_code and predicted_code:
        candidate_labels.update(
            semantic_candidate_labels(
                expected_code=expected_code,
                predicted_code=predicted_code,
                expected_answer=expected_answer,
                predicted_answer=predicted_answer,
                answer_row=answer_row,
                auto_labels=auto_labels,
            )
        )

    manual_labels = manual_annotation.labels if manual_annotation else set()
    if manual_annotation and manual_annotation.notes:
        notes.add(f"Manual notes: {manual_annotation.notes}")
    final_labels = resolve_final_labels(
        auto_labels=auto_labels,
        candidate_labels=candidate_labels,
        manual_labels=manual_labels,
        inspector_labels=set(),
        use_candidates_as_labels=use_candidates_as_labels,
    )

    return ExampleAnalysis(
        experiment_result_id=experiment_result_id,
        source_result_path=str(metadata["source_result_path"]),
        dataset=metadata.get("dataset"),
        graph=metadata.get("graph"),
        workflow=metadata.get("workflow"),
        llm_model=metadata.get("llm_model"),
        example_index=example_index,
        question=question,
        correct=correct,
        labels=final_labels,
        auto_labels=sort_labels(auto_labels),
        candidate_labels=sort_labels(candidate_labels),
        manual_labels=sort_labels(manual_labels),
        needs_review=needs_review(
            correct=correct,
            labels=final_labels,
            candidate_labels=candidate_labels,
            manual_labels=manual_labels,
            inspector_error=None,
        ),
        notes=" ".join(sorted(notes)),
        expected_code=expected_code,
        predicted_code=predicted_code,
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
        pred_error=pred_error,
        answer_exact_match_norm=answer_exact_match_norm,
        provenance_subgraph_jaccard_similarity=as_optional_float(
            provenance_row.get("provenance_subgraph_jaccard_similarity")
        ),
    )


def is_correct(
    *,
    execution_accuracy: float | None,
    answer_exact_match_norm: float | None,
    expected_answer: Any,
    predicted_answer: Any,
) -> bool:
    if execution_accuracy is not None:
        return execution_accuracy == 1.0
    if answer_exact_match_norm is not None:
        return answer_exact_match_norm == 1.0
    return expected_answer == predicted_answer


def semantic_candidate_labels(
    *,
    expected_code: str,
    predicted_code: str,
    expected_answer: Any,
    predicted_answer: Any,
    answer_row: dict[str, Any],
    auto_labels: set[str],
) -> set[str]:
    expected_shape = extract_query_shape(expected_code)
    predicted_shape = extract_query_shape(predicted_code)
    candidates: set[str] = set()

    if (
        expected_shape.labels != predicted_shape.labels
        or expected_shape.rel_types != predicted_shape.rel_types
        or expected_shape.properties != predicted_shape.properties
    ):
        candidates.add("Wrong Ent/Rel/Property type")

    if expected_shape.pattern_signature != predicted_shape.pattern_signature:
        candidates.add("Pattern Not Aligned with Question")

    if expected_shape.string_literals != predicted_shape.string_literals:
        candidates.add("Entity Linking")
        candidates.add("Incorrect Filtering")

    if expected_shape.has_where != predicted_shape.has_where:
        candidates.add("Incorrect Filtering")

    if expected_shape.has_aggregation != predicted_shape.has_aggregation:
        candidates.add("Incorrect Grouping")

    if expected_shape.has_distinct != predicted_shape.has_distinct:
        candidates.add("Incorrect Deduplication")

    expected_column_count = answer_row.get("expected_column_count")
    predicted_column_count = answer_row.get("predicted_column_count")
    expected_row_count = answer_row.get("expected_row_count")
    predicted_row_count = answer_row.get("predicted_row_count")
    if expected_column_count != predicted_column_count:
        candidates.add("Results Not Aligned with Question")
    elif expected_row_count != predicted_row_count:
        candidates.add("Incorrect Filtering")

    if expected_shape.return_text != predicted_shape.return_text:
        candidates.add("Results Not Aligned with Question")

    if not auto_labels and not candidates and expected_answer != predicted_answer:
        candidates.add("Results Not Aligned with Question")

    return candidates


def has_deduplication_error(
    expected_answer: Any,
    predicted_answer: Any,
    expected_code: str | None,
) -> bool:
    if normalize_answer_table is None:
        return False
    try:
        expected_rows = normalize_answer_table(expected_answer)
        expected_width = len(expected_rows[0]) if expected_rows else 0
        predicted_rows = normalize_answer_table(
            predicted_answer,
            expected_width=expected_width,
        )
    except Exception:
        return False

    expected_counter = Counter(expected_rows)
    predicted_counter = Counter(predicted_rows)
    if expected_counter == predicted_counter:
        return False
    if set(expected_counter) == set(predicted_counter):
        return True
    if expected_code and "distinct" in expected_code.lower():
        return len(predicted_rows) != len(set(predicted_rows))
    return False


def resolve_final_labels(
    *,
    auto_labels: set[str],
    candidate_labels: set[str],
    manual_labels: set[str],
    inspector_labels: set[str],
    use_candidates_as_labels: bool,
) -> tuple[str, ...]:
    labels = set(auto_labels)
    if manual_labels:
        labels.update(manual_labels)
    elif inspector_labels:
        labels.update(inspector_labels)
    elif use_candidates_as_labels:
        labels.update(candidate_labels)
    return sort_labels(labels)


def needs_review(
    *,
    correct: bool,
    labels: tuple[str, ...],
    candidate_labels: set[str] | tuple[str, ...],
    manual_labels: set[str] | tuple[str, ...],
    inspector_error: str | None,
) -> bool:
    if correct or manual_labels:
        return False
    if inspector_error:
        return True
    return bool(candidate_labels) or not labels


def summary_rows(
    analyses: list[ExampleAnalysis],
    *,
    report_id: str | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[ExampleAnalysis]] = defaultdict(list)
    if report_id:
        grouped[report_id] = analyses
    else:
        for analysis in analyses:
            grouped[analysis.experiment_result_id].append(analysis)

    rows: list[dict[str, Any]] = []
    for experiment_result_id, experiment_rows in sorted(grouped.items()):
        num_examples = len(experiment_rows)
        incorrect_rows = [row for row in experiment_rows if not row.correct]
        num_incorrect = len(incorrect_rows)
        num_needs_review = sum(row.needs_review for row in experiment_rows)
        graphs = sorted({row.graph for row in experiment_rows if row.graph})
        workflows = sorted({row.workflow for row in experiment_rows if row.workflow})
        llm_models = sorted({row.llm_model for row in experiment_rows if row.llm_model})
        label_counts: Counter[str] = Counter()
        for row in incorrect_rows:
            label_counts.update(row.labels)
        sample = experiment_rows[0]
        for label in ERROR_CATEGORIES:
            count = label_counts[label]
            rows.append(
                {
                    "experiment_result_id": experiment_result_id,
                    "graph": ", ".join(graphs) if graphs else sample.graph,
                    "graphs": graphs,
                    "workflow": (
                        workflows[0] if len(workflows) == 1 else ", ".join(workflows)
                    ),
                    "llm_model": (
                        llm_models[0]
                        if len(llm_models) == 1
                        else ", ".join(llm_models)
                    ),
                    "num_examples": num_examples,
                    "num_incorrect": num_incorrect,
                    "num_needs_review": num_needs_review,
                    "label": label,
                    "count": count,
                    "percent_of_incorrect": (
                        (count / num_incorrect) * 100 if num_incorrect else 0.0
                    ),
                }
            )
    return rows


def example_to_json_dict(analysis: ExampleAnalysis) -> dict[str, Any]:
    return {
        "experiment_result_id": analysis.experiment_result_id,
        "source_result_path": analysis.source_result_path,
        "dataset": analysis.dataset,
        "graph": analysis.graph,
        "workflow": analysis.workflow,
        "llm_model": analysis.llm_model,
        "example_index": analysis.example_index,
        "question": analysis.question,
        "correct": analysis.correct,
        "labels": list(analysis.labels),
        "auto_labels": list(analysis.auto_labels),
        "candidate_labels": list(analysis.candidate_labels),
        "manual_labels": list(analysis.manual_labels),
        "inspector_labels": list(analysis.inspector_labels),
        "needs_review": analysis.needs_review,
        "notes": analysis.notes,
        "expected_code": analysis.expected_code,
        "predicted_code": analysis.predicted_code,
        "expected_answer": analysis.expected_answer,
        "predicted_answer": analysis.predicted_answer,
        "pred_error": analysis.pred_error,
        "answer_exact_match_norm": analysis.answer_exact_match_norm,
        "provenance_subgraph_jaccard_similarity": (
            analysis.provenance_subgraph_jaccard_similarity
        ),
        "inspector_confidence": analysis.inspector_confidence,
        "inspector_rationale": analysis.inspector_rationale,
        "inspector_error": analysis.inspector_error,
    }


def compact_json(value: Any, max_chars: int = 3500) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 30] + "... [truncated]"
