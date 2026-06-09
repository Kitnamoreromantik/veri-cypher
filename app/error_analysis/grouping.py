"""Group graph-level result files into experiment-level error reports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re

from experiment_config import slugify_model
from error_analysis.io import load_sidecars, result_metadata


@dataclass(frozen=True)
class ResultFileInfo:
    path: Path
    graph: str
    workflow: str
    llm_model: str
    llm_slug: str
    timestamp: datetime
    timestamp_text: str


@dataclass(frozen=True)
class ExperimentResultGroup:
    report_id: str
    output_name: str
    workflow: str
    llm_model: str
    llm_slug: str
    timestamp_text: str
    paths: tuple[Path, ...]


def group_result_paths_by_experiment(
    paths: list[Path],
    *,
    gap: timedelta,
) -> list[ExperimentResultGroup]:
    infos = [info for path in paths if (info := result_file_info(path)) is not None]
    grouped_infos: dict[tuple[str, str, str], list[ResultFileInfo]] = {}
    for info in infos:
        grouped_infos.setdefault(
            (
                info.workflow,
                info.llm_slug,
                info.timestamp.strftime("%Y%m%d"),
            ),
            [],
        ).append(info)

    groups: list[ExperimentResultGroup] = []
    for (_, _, _), bucket in sorted(grouped_infos.items()):
        current_cluster: list[ResultFileInfo] = []
        previous: ResultFileInfo | None = None
        for info in sorted(bucket, key=lambda item: item.timestamp):
            if previous is not None and info.timestamp - previous.timestamp > gap:
                groups.append(build_group(current_cluster))
                current_cluster = []
            current_cluster.append(info)
            previous = info
        if current_cluster:
            groups.append(build_group(current_cluster))
    return sorted(groups, key=lambda group: group.output_name)


def result_file_info(path: Path) -> ResultFileInfo | None:
    timestamp_match = re.search(r"_(?P<date>\d{8})_(?P<time>\d{6})$", path.stem)
    if timestamp_match is None:
        return None

    metadata = result_metadata(path, load_sidecars(path))
    graph = metadata.get("graph") or path.parent.name
    workflow = metadata.get("workflow") or infer_workflow_from_stem(path.stem)
    llm_model = metadata.get("llm_model") or ""
    llm_slug = infer_llm_slug(
        stem=path.stem,
        workflow=workflow,
        llm_model=llm_model,
    )
    timestamp_text = f"{timestamp_match.group('date')}_{timestamp_match.group('time')}"
    return ResultFileInfo(
        path=path,
        graph=graph,
        workflow=workflow,
        llm_model=llm_model,
        llm_slug=llm_slug,
        timestamp=datetime.strptime(timestamp_text, "%Y%m%d_%H%M%S"),
        timestamp_text=timestamp_text,
    )


def build_group(infos: list[ResultFileInfo]) -> ExperimentResultGroup:
    if not infos:
        raise ValueError("Cannot build an experiment group from no files.")
    sorted_infos = sorted(infos, key=lambda item: item.timestamp)
    first = sorted_infos[0]
    report_id = (
        f"error_analysis_{first.workflow}_{first.llm_slug}_{first.timestamp_text}"
    )
    return ExperimentResultGroup(
        report_id=report_id,
        output_name=f"{report_id}.json",
        workflow=first.workflow,
        llm_model=first.llm_model,
        llm_slug=first.llm_slug,
        timestamp_text=first.timestamp_text,
        paths=tuple(info.path for info in sorted_infos),
    )


def infer_workflow_from_stem(stem: str) -> str:
    for workflow in (
        "single_llm",
        "veri_cypher",
        "veri_cypher_no_entity_check",
    ):
        if f"_answers_{workflow}_" in stem:
            return workflow
    after_answers = stem.split("_answers_", maxsplit=1)[-1]
    return after_answers.rsplit("_", maxsplit=3)[0]


def infer_llm_slug(*, stem: str, workflow: str, llm_model: str | None) -> str:
    marker = f"_answers_{workflow}_"
    if marker in stem:
        tail = stem.split(marker, maxsplit=1)[1]
        return re.sub(r"_\d{8}_\d{6}$", "", tail)
    if llm_model:
        return slugify_model(llm_model)
    tail = stem.rsplit("_", maxsplit=2)[0]
    return tail.split("_answers_", maxsplit=1)[-1]


def default_error_analysis_dir(config_output_root: str | None) -> Path:
    if config_output_root:
        return Path(config_output_root) / "error_analysis"
    return Path("error_analysis")
