"""Report writers for error-analysis output."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from error_analysis.analyzer import example_to_json_dict, summary_rows
from error_analysis.models import AnalysisReport, ExampleAnalysis


def build_report(
    analyses: list[ExampleAnalysis],
    *,
    inspector_enabled: bool,
    inspector_model: str | None,
    report_id: str | None = None,
    source_paths: list[str] | None = None,
) -> AnalysisReport:
    return AnalysisReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        inspector_enabled=inspector_enabled,
        inspector_model=inspector_model,
        summary=summary_rows(analyses, report_id=report_id),
        examples=[example_to_json_dict(analysis) for analysis in analyses],
        report_id=report_id,
        source_paths=source_paths or [],
    )


def write_report_json(report: AnalysisReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "report_id": report.report_id,
        "generated_at": report.generated_at,
        "inspector_enabled": report.inspector_enabled,
        "inspector_model": report.inspector_model,
        "source_paths": report.source_paths,
        "summary": report.summary,
        "examples": report.examples,
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_annotation_template(
    analyses: list[ExampleAnalysis],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment_result_id",
        "example_index",
        "graph",
        "workflow",
        "llm_model",
        "question",
        "auto_labels",
        "candidate_labels",
        "inspector_labels",
        "manual_labels",
        "notes",
        "expected_code",
        "predicted_code",
        "expected_answer",
        "predicted_answer",
        "pred_error",
        "inspector_rationale",
    ]
    review_rows = [analysis for analysis in analyses if analysis.needs_review]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for analysis in review_rows:
            writer.writerow(
                {
                    "experiment_result_id": analysis.experiment_result_id,
                    "example_index": analysis.example_index,
                    "graph": analysis.graph,
                    "workflow": analysis.workflow,
                    "llm_model": analysis.llm_model,
                    "question": analysis.question,
                    "auto_labels": "; ".join(analysis.auto_labels),
                    "candidate_labels": "; ".join(analysis.candidate_labels),
                    "inspector_labels": "; ".join(analysis.inspector_labels),
                    "manual_labels": "",
                    "notes": analysis.notes,
                    "expected_code": analysis.expected_code,
                    "predicted_code": analysis.predicted_code,
                    "expected_answer": json.dumps(
                        analysis.expected_answer,
                        ensure_ascii=False,
                    ),
                    "predicted_answer": json.dumps(
                        analysis.predicted_answer,
                        ensure_ascii=False,
                    ),
                    "pred_error": analysis.pred_error,
                    "inspector_rationale": json.dumps(
                        analysis.inspector_rationale,
                        ensure_ascii=False,
                    ),
                }
            )


def print_summary(summary: list[dict[str, Any]]) -> None:
    print("Error distribution summary")
    rows_by_experiment: dict[str, list[dict[str, Any]]] = {}
    for row in summary:
        rows_by_experiment.setdefault(row["experiment_result_id"], []).append(row)

    for experiment_id, rows in rows_by_experiment.items():
        first = rows[0]
        print(
            f"\n{experiment_id} "
            f"({first['graph']}, {first['workflow']}, {first['llm_model']})"
        )
        print(
            f"  examples={first['num_examples']} "
            f"incorrect={first['num_incorrect']} "
            f"needs_review={first['num_needs_review']}"
        )
        for row in rows:
            if row["count"]:
                print(
                    f"  {row['label']}: {row['count']} "
                    f"({row['percent_of_incorrect']:.1f}%)"
                )
