"""Load YAML experiment configs and expand them into executable benchmark cases."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs/experiments/cypherbench_sweep.yaml"


@dataclass(frozen=True)
class MemgraphConfig:
    """Connection settings for the Memgraph instance used by benchmark cases."""

    host: str
    port: int
    container_name: str
    image: str
    docker_ports: tuple[str, ...]
    query_modules_dir: str
    import_procedure: str
    docker_start_timeout_seconds: int
    docker_start_poll_seconds: int
    startup_timeout_seconds: int
    startup_poll_seconds: int
    start_lab_ui: bool = True


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime limits and toggles shared by all cases in one experiment config."""

    debug_mode: bool
    max_query_generation_attempts: int
    max_llm_api_error_retries: int
    llm_request_timeout_seconds: int
    memgraph: MemgraphConfig


@dataclass(frozen=True)
class PromptPaths:
    """Filesystem paths to prompt templates loaded into each QA session."""

    query_generator_system: str
    query_evaluator_system: str
    query_evaluator_user: str
    query_interpreter_system: str
    query_extractor_system: str
    query_extractor_user: str
    fix_instructor_system: str
    fix_instructor_user: str
    instructions_aggregator_system: str
    instructions_aggregator_user: str


@dataclass(frozen=True)
class GraphConfig:
    """Schema selection used by graph-aware prompt initialization."""

    name: str
    graph_data_path: str
    nodes_schema_path: str
    relationships_schema_path: str


@dataclass(frozen=True)
class DatasetConfig:
    """Benchmark input and same-name graph schema paths for one dataset."""

    name: str
    input_path: str
    graph_data_path: str
    nodes_schema_path: str
    relationships_schema_path: str
    output_stem: str | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Parsed YAML experiment definition before axis expansion."""

    name: str
    output_root: str
    workflows: tuple[str, ...]
    llms: tuple[str, ...]
    dataset_axis: tuple[str, ...]
    graph_axis: tuple[str, ...] | None
    datasets: dict[str, DatasetConfig]
    runtime: RuntimeConfig
    prompts: PromptPaths


@dataclass(frozen=True)
class ExperimentCase:
    """One concrete benchmark run after expanding all configured axes."""

    experiment_name: str
    workflow: str
    llm_model: str
    dataset: DatasetConfig
    graph: GraphConfig
    output_root: str
    runtime: RuntimeConfig
    prompts: PromptPaths

    @property
    def llm_slug(self) -> str:
        """Return a filesystem-friendly model identifier."""
        return slugify_model(self.llm_model)

    @property
    def output_path(self) -> str:
        """Build the timestamp-free output path stem for this case."""
        base = (
            self.dataset.output_stem or f"{Path(self.dataset.input_path).stem}_answers"
        )
        parts = [base]
        if self.graph.name != self.dataset.name:
            parts.append(self.graph.name)
        parts.extend([self.workflow, self.llm_slug])
        return str(
            Path(self.output_root) / self.dataset.name / ("_".join(parts) + ".json")
        )

    def label(self) -> str:
        """Return a concise human-readable case label."""
        parts = [self.dataset.name]
        if self.graph.name != self.dataset.name:
            parts.append(f"graph={self.graph.name}")
        parts.extend([f"workflow={self.workflow}", f"llm={self.llm_model}"])
        return " | ".join(parts)


def slugify_model(model_id: str) -> str:
    """Convert a provider-qualified model id into a safe filename fragment."""
    slug = model_id.split(":", maxsplit=1)[-1]
    slug = slug.replace("/", "-")
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", slug).strip("-")


def load_experiment_config(path: str | Path = DEFAULT_CONFIG_PATH) -> ExperimentConfig:
    """Load, parse, and validate an experiment YAML file."""
    config_path = _resolve_config_path(path)
    raw = _load_raw_config(config_path)

    experiment = _required_section(raw, "experiment")
    axes = _required_section(raw, "axes")
    raw_runtime = _required_section(raw, "runtime")
    raw_memgraph = _required_section(raw, "memgraph")

    runtime = RuntimeConfig(
        debug_mode=bool(_required_value(raw_runtime, "debug_mode", "runtime")),
        max_query_generation_attempts=int(
            _required_value(
                raw_runtime,
                "max_query_generation_attempts",
                "runtime",
            )
        ),
        max_llm_api_error_retries=int(
            _required_value(raw_runtime, "max_llm_api_error_retries", "runtime")
        ),
        llm_request_timeout_seconds=int(
            raw_runtime.get("llm_request_timeout_seconds", 120)
        ),
        memgraph=MemgraphConfig(
            host=str(_required_value(raw_memgraph, "host", "memgraph")),
            port=int(_required_value(raw_memgraph, "port", "memgraph")),
            container_name=str(
                _required_value(raw_memgraph, "container_name", "memgraph")
            ),
            image=str(_required_value(raw_memgraph, "image", "memgraph")),
            docker_ports=tuple(_required_list(raw_memgraph, "docker_ports")),
            query_modules_dir=str(
                _required_value(raw_memgraph, "query_modules_dir", "memgraph")
            ),
            import_procedure=str(
                _required_value(raw_memgraph, "import_procedure", "memgraph")
            ),
            docker_start_timeout_seconds=int(
                _required_value(
                    raw_memgraph, "docker_start_timeout_seconds", "memgraph"
                )
            ),
            docker_start_poll_seconds=int(
                _required_value(raw_memgraph, "docker_start_poll_seconds", "memgraph")
            ),
            startup_timeout_seconds=int(
                _required_value(raw_memgraph, "startup_timeout_seconds", "memgraph")
            ),
            startup_poll_seconds=int(
                _required_value(raw_memgraph, "startup_poll_seconds", "memgraph")
            ),
            start_lab_ui=bool(raw_memgraph.get("start_lab_ui", True)),
        ),
    )

    raw_prompts = _required_section(raw, "prompts")
    prompts = PromptPaths(
        **{
            field: str(_required_value(raw_prompts, field, "prompts"))
            for field in PromptPaths.__dataclass_fields__
        }
    )

    datasets = {
        name: DatasetConfig(
            name=name,
            input_path=str(values["input_path"]),
            graph_data_path=str(values["graph_data_path"]),
            nodes_schema_path=str(values["nodes_schema_path"]),
            relationships_schema_path=str(values["relationships_schema_path"]),
            output_stem=values.get("output_stem"),
        )
        for name, values in _required_section(raw, "datasets").items()
    }

    config = ExperimentConfig(
        name=str(_required_value(experiment, "name", "experiment")),
        output_root=str(_required_value(experiment, "output_root", "experiment")),
        workflows=tuple(_required_list(axes, "workflows")),
        llms=tuple(_required_list(axes, "llms")),
        dataset_axis=tuple(_required_list(axes, "datasets")),
        graph_axis=tuple(axes["graphs"]) if "graphs" in axes else None,
        datasets=datasets,
        runtime=runtime,
        prompts=prompts,
    )
    validate_experiment_config(config)
    return config


def expand_experiment_cases(
    config: ExperimentConfig,
    *,
    only_datasets: Iterable[str] | None = None,
    only_graphs: Iterable[str] | None = None,
    only_llms: Iterable[str] | None = None,
    only_workflows: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[ExperimentCase]:
    """Expand configured axes and optional CLI filters into runnable cases."""
    dataset_names = _filter_axis(config.dataset_axis, only_datasets)
    llms = _filter_axis(config.llms, only_llms)
    workflows = _filter_axis(config.workflows, only_workflows)
    only_graphs_set = set(only_graphs) if only_graphs is not None else None
    explicit_graph_axis = (
        _filter_axis(config.graph_axis, only_graphs) if config.graph_axis else None
    )
    cases: list[ExperimentCase] = []

    for dataset_name in dataset_names:
        dataset = config.datasets[dataset_name]
        if explicit_graph_axis is not None:
            graph_names = explicit_graph_axis
        elif only_graphs_set is not None and dataset.name not in only_graphs_set:
            graph_names = ()
        else:
            graph_names = (dataset.name,)

        for graph_name in graph_names:
            graph_dataset = config.datasets[graph_name]
            graph = GraphConfig(
                name=graph_name,
                graph_data_path=graph_dataset.graph_data_path,
                nodes_schema_path=graph_dataset.nodes_schema_path,
                relationships_schema_path=graph_dataset.relationships_schema_path,
            )
            for workflow in workflows:
                for llm_model in llms:
                    cases.append(
                        ExperimentCase(
                            experiment_name=config.name,
                            workflow=workflow,
                            llm_model=llm_model,
                            dataset=dataset,
                            graph=graph,
                            output_root=config.output_root,
                            runtime=config.runtime,
                            prompts=config.prompts,
                        )
                    )
                    if limit is not None and len(cases) >= limit:
                        return cases
    return cases


def validate_experiment_config(config: ExperimentConfig) -> None:
    """Validate cross-references between axes and dataset/schema entries."""
    if not config.workflows:
        raise ValueError("Experiment config must define at least one workflow.")
    if not config.llms:
        raise ValueError("Experiment config must define at least one LLM.")

    for dataset_name in config.dataset_axis:
        if dataset_name not in config.datasets:
            raise ValueError(f"Dataset axis references unknown dataset: {dataset_name}")

    for graph_name in config.graph_axis or ():
        if graph_name not in config.datasets:
            raise ValueError(
                f"Graph axis references unknown dataset/schema entry: {graph_name}"
            )


def _required_list(values: dict, key: str) -> list[str]:
    """Read a required non-empty YAML list."""
    if key not in values or not values[key]:
        raise ValueError(f"Experiment config must define axes.{key}.")
    return [str(value) for value in values[key]]


def _required_section(values: dict, key: str) -> dict:
    """Read a required non-empty YAML mapping."""
    section = values.get(key)
    if not isinstance(section, dict) or not section:
        raise ValueError(f"Experiment config must define non-empty section: {key}.")
    return section


def _required_value(values: dict, key: str, section: str) -> object:
    """Read a required scalar or object from a named YAML section."""
    if key not in values:
        raise ValueError(f"Experiment config must define {section}.{key}.")
    return values[key]


def _resolve_config_path(path: str | Path, *, base_dir: Path | None = None) -> Path:
    """Resolve config paths from CWD, a parent config directory, or repo root."""
    config_path = Path(path)
    if config_path.is_absolute() or config_path.exists():
        return config_path

    if base_dir is not None:
        relative_path = base_dir / config_path
        if relative_path.exists():
            return relative_path

    return REPO_ROOT / config_path


def _load_raw_config(path: Path, seen: frozenset[Path] = frozenset()) -> dict:
    """Load YAML, applying optional top-level `extends` with deep mapping merge."""
    config_path = path.resolve()
    if config_path in seen:
        chain = " -> ".join(str(item) for item in (*seen, config_path))
        raise ValueError(f"Experiment config extends cycle detected: {chain}")

    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Experiment config must be a YAML mapping: {config_path}")

    extends = raw.pop("extends", None)
    if extends is None:
        return raw

    base_path = _resolve_config_path(extends, base_dir=config_path.parent)
    base_raw = _load_raw_config(base_path, seen | frozenset({config_path}))
    return _deep_merge(base_raw, raw)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge YAML mappings; lists and scalars are replaced."""
    merged = dict(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(base_value, value)
        else:
            merged[key] = value
    return merged


def _filter_axis(
    values: Iterable[str], allowed: Iterable[str] | None
) -> tuple[str, ...]:
    """Apply an optional allow-list to axis values while preserving order."""
    values_tuple = tuple(values)
    if allowed is None:
        return values_tuple
    allowed_set = set(allowed)
    return tuple(value for value in values_tuple if value in allowed_set)
