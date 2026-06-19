# VeriCypher: Named-Entity Verification for LLM Text-to-Cypher Generation

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Package manager: uv](https://img.shields.io/badge/package%20manager-uv-654ff0.svg)](https://docs.astral.sh/uv/)
[![LangGraph](https://img.shields.io/badge/LangGraph-workflow-1f6feb.svg)](https://www.langchain.com/langgraph)
[![Memgraph](https://img.shields.io/badge/Graph%20DB-Memgraph-fb6f00.svg)](https://memgraph.com/)
[![CypherBench](https://img.shields.io/badge/Benchmark-CypherBench-2ea44f.svg)](https://huggingface.co/datasets/megagonlabs/cypherbench)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VeriCypher is a research codebase for the paper **"VeriCypher: Named-Entity Verification for LLM Text-to-Cypher Generation"**.

Experiments use the [CypherBench benchmark](https://huggingface.co/datasets/megagonlabs/cypherbench), with graph assets loaded into Memgraph for execution-based evaluation.

The system translates natural-language questions into Cypher, executes the generated query against a property graph in Memgraph, and verifies both the query and the returned result before accepting an answer. 

Verification combines execution signals, such as syntax/runtime errors and empty result sets, with an LLM query evaluator that decides whether to accept the query, revise it directly, or run the full validation module. In the full workflow, the validation module extracts named entities from the generated Cypher, including node labels, node property values, and pairwise relationship patterns, then checks them against the loaded Memgraph instance and schema files. Missing or suspicious labels, hallucinated property values, and invalid relationship patterns are converted into correction candidates and fix instructions. 

This repository is organized for benchmark experiments rather than as a packaged library. It includes LangGraph workflows, CypherBench/IFC graph assets, experiment runners, metric runners, plotting utilities, and error-analysis tools.

<img src="experimental_results/CypherBench_parallel/error_analysis/composite_plots/error_analysis_comparison_qwen-qwen3-coder-next.png" alt="Error analysis comparison for Qwen Qwen3 Coder Next" width="720">

## Table of Contents

- [VeriCypher: Named-Entity Verification for LLM Text-to-Cypher Generation](#vericypher-named-entity-verification-for-llm-text-to-cypher-generation)
  - [Table of Contents](#table-of-contents)
  - [What the paper code implements](#what-the-paper-code-implements)
  - [LLM workflows](#llm-workflows)
  - [VeriCypher architecture](#vericypher-architecture)
  - [Repo layout](#repo-layout)
  - [Setup](#setup)
    - [Prerequisites](#prerequisites)
    - [Environment Variables](#environment-variables)
  - [Data](#data)
  - [Configure experiments](#configure-experiments)
  - [Run experiments](#run-experiments)
    - [Experiments on parallel CypherBench Memgraph shards](#experiments-on-parallel-cypherbench-memgraph-shards)
  - [Experiment results](#experiment-results)
  - [Metrics calculation](#metrics-calculation)
  - [Plots, tables, and error analysis](#plots-tables-and-error-analysis)
  - [Development checks](#development-checks)
  - [Reproducibility notes](#reproducibility-notes)
  - [Current caveats](#current-caveats)
  - [License](#license)

## What the paper code implements

The implemented contribution is a named-entity verification and correction loop for graph question answering:

- **Query generation**: an LLM receives the user question and graph schema context and returns structured output with executable Cypher plus a short explanation.
- **Execution verification**: generated Cypher is run against Memgraph. Syntax errors, runtime errors, empty results, and oversized verifier inputs become explicit feedback signals.
- **LLM query evaluation**: a critic model classifies the query as `Accept`, `Incorrect`, or `Error or empty`, and routes the workflow to acceptance, revision, or deeper validation.
- **Instance/schema validation**: the full VeriCypher workflow extracts labels, property values, and optional relationship patterns from the generated Cypher, checks them against the loaded graph and schema files, and proposes corrections.
- **Feedback aggregation**: evaluator feedback and validation findings are merged into concise regeneration instructions.
- **Ablations and baselines**: the repo contains the full workflow, a no-entity-check ablation, and a single-generation baseline.
- **Metrics and analysis**: saved predictions can be evaluated with executability, execution accuracy, normalized answer-denotation scores, answer-set F1, provenance-subgraph Jaccard similarity, LLM answer judging, plots, LaTeX tables, and error taxonomies.

## LLM workflows

Workflow names are selected through `axes.workflows` in experiment YAML files.

| Workflow                      | Purpose                                                                                          | Implemented graph                                                                                                      |
| ----------------------------- | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| `single_llm`                  | Baseline without evaluator or validation feedback                                                | Query generator -> Executor -> save result                                                                             |
| `veri_cypher_no_entity_check` | Ablation with execution and critic feedback, but without the entity-checking validation subgraph | Query generator -> Executor -> Query evaluator -> accept or regenerate; validation requests loop back to the generator |
| `veri_cypher`                 | Full workflow with named-entity validation and correction                                        | Query generator -> Executor -> Query evaluator -> optional validation module -> feedback aggregator -> regenerate      |

The current compiled workflows save the executed Memgraph result as `predicted_answer` and the final generated query as `predicted_code`. Although an interpreter prompt and registry entry exist, the active workflow graphs terminate on `Accept` and do not currently run a final natural-language interpreter node.

## VeriCypher architecture

The diagram below shows the full `veri_cypher` workflow. `single_llm` stops after execution, and `veri_cypher_no_entity_check` skips the validation module and feedback aggregator.

```mermaid
flowchart TB
    Q([User question]) --> G[Query generator]

    subgraph V[Validation module]
        direction TB
        V1[Named-entity extractor] --> V2[Named-entity checker]
        V2 --> V3[Fix-instructions generator]
    end

    Q ~~~ V
    G --> X[Memgraph executor]
    X --> E{Route}
    E -->|Accept| O([END: save predicted_code and predicted_answer])
    E -->|Revise query| G
    E -->|Validate entities| V

    V --> A[Feedback aggregator]
    A -->|Regeneration instructions| G
```

Routing is implemented in [app/graph/routing.py](app/graph/routing.py). Workflow graphs are defined in:

- [app/graph/single_llm_graph.py](app/graph/single_llm_graph.py)
- [app/graph/veri_cypher_no_entity_check_graph.py](app/graph/veri_cypher_no_entity_check_graph.py)
- [app/graph/veri_cypher_graph.py](app/graph/veri_cypher_graph.py)

## Repo layout

```text
app/
  main.py                         # Runs one expanded experiment case
  run_experiments.py              # Runs YAML-defined experiment matrices
  run_parallel_experiments.py     # Launches shard YAMLs in parallel
  monitor_parallel_progress.py    # Watches progress.json sidecars
  experiment_config.py            # YAML loading, validation, and axis expansion
  memgraph_lifecycle.py           # Docker/Memgraph startup and graph loading
  benchmarks/                     # Benchmark adapters, including IFCBench CSV conversion
  graph/                          # LangGraph workflows, nodes, state, routing
  llm/                            # Provider factory, node registry, output schemas, prompts
  metrics/                        # Metric runners, saved-answer metrics, plots, LaTeX tables
  error_analysis/                 # Error taxonomy, reports, plots, optional LLM inspection
  utils/                          # Logging, retry, session, progress, resume helpers

configs/
  experiments/                    # Experiment YAMLs and parallel shard configs

data/benchmarks/
  CypherBench/                    # Original, processed, and schema data for CypherBench
  IFCBench/                       # IFCBench graph/question assets
  IfcSampleHouse/                 # Historical sample IFC graph assets

experimental_results/             # Saved experiment outputs, metric sidecars, plots, reports
logs/                             # Experiment and parallel-run logs
paper_ieee/                       # IEEE LaTeX paper sources and figures
scripts/                          # Interactive helper scripts for experiments and metrics
tests/                            # Unit tests for config, routing, metrics, resume, logging
```

## Setup

### Prerequisites

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for dependency management
- Docker, because the runners start or create Memgraph containers
- Network access for LLM APIs and first-time Docker image or dataset downloads
- Credentials for at least one configured LLM provider

Install dependencies from the pinned `uv.lock`:

```bash
uv sync
```

### Environment Variables

Create `.env` in the repository root. The current LLM factory builds clients for `openrouter:` model IDs:

```bash
OPENROUTER_KEY=...
```

`OPENAI_API_KEY` is also loaded by [app/llm/factory.py](app/llm/factory.py), but there is no plain `openai:` provider registered in `get_llm()` at the moment. OpenRouter is accessed through LangChain's OpenAI-compatible client.

## Data

The main experiments use CypherBench files under [data/benchmarks/CypherBench](data/benchmarks/CypherBench):

- `cypherbench_original/test.json` and `train.json`: original benchmark splits.
- `ground_truth_test/<dataset>/*.json`: normalized test records with `question`, `answer`, and `code` fields.
- `ground_truth/<dataset>/*.json`: normalized train/full records.
- `cypherbench_original/graphs/simplekg/memgraph_adjusted/<dataset>/<dataset>_simplekg.json`: generated Memgraph import JSON used by experiment configs.
- `memgraph_parsed_schemas/<dataset>/*_schema_llm.txt`: compact schema text injected into prompts.

If the original CypherBench data is missing, download it from Hugging Face:

```bash
uvx hf download megagonlabs/cypherbench \
  --repo-type dataset \
  --local-dir data/benchmarks/CypherBench/cypherbench_original
```

The default configs require the Memgraph-adjusted graph JSON above, but the original CypherBench dump and generated graph JSON are intentionally ignored to avoid overloading the repo. After downloading CypherBench, generate the Memgraph import files with:

```bash
uv run python data/benchmarks/CypherBench/cypherbench_processing_scripts/adjust_graphs_to_memgraph.py
```

The compact prompt schemas under `memgraph_parsed_schemas/` are kept in Git. If you need to regenerate them, start from the utility scripts in [data/benchmarks/CypherBench/cypherbench_processing_scripts](data/benchmarks/CypherBench/cypherbench_processing_scripts) and verify output paths before running experiments.

The default experiment YAMLs are CypherBench-focused. Historical or local IFC assets may exist in a working tree, but they are outside the minimal CypherBench reproducibility set described here.

## Configure experiments

The main configuration surface is [configs/experiments/cypherbench_sweep.yaml](configs/experiments/cypherbench_sweep.yaml). Use filters such as `--only-dataset`, `--only-workflow`, and `--limit` for smoke tests instead of maintaining a separate minimal config.

Important YAML sections:

- `axes.workflows`: choose `single_llm`, `veri_cypher_no_entity_check`, and/or `veri_cypher`.
- `axes.llms`: provider-qualified model IDs such as `openrouter:qwen/qwen3-coder-next`.
- `axes.datasets`: benchmark question sets to run.
- `axes.graphs`: optional graph/schema axis for cross-graph experiments.
- `runtime.max_query_generation_attempts`: maximum executor attempts before stopping a question.
- `runtime.max_llm_api_error_retries` and `runtime.llm_request_timeout_seconds`: infrastructure retry policy.
- `datasets.*.input_path`: benchmark questions and gold answers/queries.
- `datasets.*.graph_data_path`: graph JSON imported into Memgraph before a case.
- `datasets.*.nodes_schema_path` and `datasets.*.relationships_schema_path`: prompt schema context.
- `experiment.output_root`: where result JSON files are written.
- `memgraph.*`: Docker image, container name, host/port, import procedure, and optional Lab UI.

More experiment-running detail is documented in [configs/experiments/README.md](configs/experiments/README.md).

## Run experiments

Always dry-run first. This validates config expansion without starting Memgraph or calling LLMs:

```bash
uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --dry-run
```

Run one filtered case:

```bash
uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --only-dataset company \
  --only-workflow veri_cypher \
  --limit 1
```

Run the configured matrix:

```bash
uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

On macOS, keep the machine awake during long runs:

```bash
caffeinate -dimsu uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

The runner starts or creates the configured Memgraph Docker container, waits for readiness, clears existing graph data, imports the selected `graph_data_path`, and writes per-case logs under `logs/experiments_<timestamp>/`.

### Experiments on parallel CypherBench Memgraph shards

Shard configs live under [configs/experiments/parallel/cypherbench_sweep](configs/experiments/parallel/cypherbench_sweep). They inherit the main CypherBench sweep, split datasets, and use separate Memgraph ports (but be aware of graphs sizes fit into memory).

Preview all shards:

```bash
uv run python app/run_parallel_experiments.py --dry-run
```

Run all shards:

```bash
uv run python app/run_parallel_experiments.py
```

Run all shards on macOS while preventing sleep:

```bash
caffeinate -dimsu uv run python app/run_parallel_experiments.py \
  --config-dir configs/experiments/parallel/cypherbench_sweep
```

Monitor progress from another terminal:

```bash
uv run python app/monitor_parallel_progress.py --latest
```

Resume compatible partial runs (in case of stop due to API errors, etc.):

```bash
uv run python app/run_parallel_experiments.py -- --resume
```

## Experiment results

Raw experiment outputs are timestamped JSON lists under `experiment.output_root`, grouped by dataset, for example:

```text
experimental_results/CypherBench_parallel/company/
  company_answers_veri_cypher_qwen-qwen3-coder-next_20260609_224249.json
```

Each row contains the benchmark input, generated output, and compact usage metadata:

```json
{
  "question": "...",
  "expected_answer": "...",
  "expected_code": "MATCH ... RETURN ...",
  "from_template": {
    "match_category": "...",
    "return_pattern_id": "..."
  },
  "predicted_answer": [{"column": "value"}],
  "predicted_code": "MATCH ... RETURN ...",
  "converged": true,
  "max_attempts_reached": false,
  "selected_attempt": 1,
  "selected_attempt_policy": "accepted",
  "query_execution_attempts": 1,
  "query_attempts": [
    {
      "attempt": 1,
      "query": "MATCH ... RETURN ...",
      "db_executable": true,
      "execution_error": null,
      "result_row_count": 1,
      "query_evaluation": "Accept",
      "query_routing_decision": "Accept",
      "query_feedback": "..."
    }
  ],
  "llm_usage": {
    "llm_calls": 3,
    "uncounted_llm_calls": 0,
    "prompt_tokens": 1234,
    "completion_tokens": 256,
    "total_tokens": 1490,
    "reasoning_tokens": 0,
    "cached_tokens": 0,
    "cache_write_tokens": 0,
    "cost": 0.0012
  }
}
```

If an LLM API request exhausts all configured retries, the runner aborts the current shard instead of recording unanswered questions, preserves the partial result file, and writes an abort marker under `<dataset-output-dir>/_abort_markers/`.

## Metrics calculation

Metric runners read saved experiment result files from the configured `experiment.output_root`.

Answer-only metrics do not require Memgraph:

```bash
uv run python app/metrics/answer_denotation/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml

uv run python app/metrics/answer_set_f1/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

Execution-based metrics start/load Memgraph as needed. On macOS, these examples
use `caffeinate -dimsu` by default to keep the machine awake while long metric
runs are active:

```bash
caffeinate -dimsu uv run python app/metrics/executable/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml

caffeinate -dimsu uv run python app/metrics/execution_accuracy/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml

caffeinate -dimsu uv run python app/metrics/provenance_subgraph_jaccard_similarity/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

LLM-as-a-judge answer correctness calls the configured judge model and does not
start Memgraph. It is useful when answer equivalence is semantic or free-text:

```bash
uv run python app/metrics/llm_answer_judge/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --judge-model openrouter:anthropic/claude-opus-4.8
```

Execution accuracy can also be computed from saved answers without starting
Memgraph. This is useful when result files already contain `expected_answer` and
`predicted_answer` and you want a fast denotation-exact-match sidecar in the
execution-accuracy format:

```bash
uv run python app/metrics/execution_accuracy/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --from-saved-answers
```

Executability can also be inferred from saved executor results without starting
Memgraph. In this mode, `predicted_answer` must be present and must not contain
a saved executor error payload:

```bash
uv run python app/metrics/executable/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --from-saved-answers
```

Useful options for metric runners:

```bash
--dataset company
--graph company
--llm openrouter:qwen/qwen3-coder-next
--workflow veri_cypher
--limit 10
--timeout 30  # executable/execution_accuracy/PSJS only
--from-saved-answers  # executable/execution_accuracy only; skips Memgraph
--judge-model openrouter:anthropic/claude-opus-4.8  # LLM judge only
--judge-retries 3  # LLM judge only
--judge-timeout 120  # LLM judge only
--dry-run
--force
```

The helper script [scripts/run_all_metrics.sh](scripts/run_all_metrics.sh) wraps
the original answer-denotation, executable, execution-accuracy, and PSJS runners
with a dry-run confirmation gate. Run `answer_set_f1` and `llm_answer_judge`
directly with the commands above.

The metric suite provides:

- **Executable**: whether `predicted_code` runs successfully.
- **Executable from saved answers**: with `--from-saved-answers`, whether a saved `predicted_answer` exists and is not an executor error payload.
- **Execution accuracy**: whether `predicted_code` and gold `expected_code` return equivalent results.
- **Execution accuracy from saved answers**: with `--from-saved-answers`, normalized exact match between saved `predicted_answer` and `expected_answer`, written using the execution-accuracy sidecar schema.
- **NA-EM**: normalized answer exact match.
- **NAC-F1**: normalized answer cell F1.
- **NAR-F1**: normalized answer row F1.
- **Answer-set F1**: SQuAD-style token F1 over normalized answer sets.
- **PSJS**: provenance-subgraph Jaccard similarity over matched node IDs.
- **LLM answer judge**: LLM-scored answer correctness.

Detailed metric behavior is documented in:

- [app/metrics/executable/README.md](app/metrics/executable/README.md)
- [app/metrics/execution_accuracy/README.md](app/metrics/execution_accuracy/README.md)
- [app/metrics/answer_denotation/README.md](app/metrics/answer_denotation/README.md)
- [app/metrics/answer_set_f1/README.md](app/metrics/answer_set_f1/README.md)
- [app/metrics/provenance_subgraph_jaccard_similarity/README.md](app/metrics/provenance_subgraph_jaccard_similarity/README.md)
- [app/metrics/llm_answer_judge/README.md](app/metrics/llm_answer_judge/README.md)

## Plots, tables, and error analysis

Create PNG radar plots from metric sidecars:

```bash
uv run python app/metrics/plot_results.py \
  experimental_results/CypherBench_parallel
```

Plot scores by CypherBench template and MATCH/RETURN patterns:

```bash
uv run python app/metrics/metrics_by_template_and_patterns/run.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --series-key workflow
```

Generate a LaTeX/PDF metric table:

```bash
uv run python app/metrics/latex_table/run.py \
  --results-root experimental_results/CypherBench_parallel
```

Generate a LaTeX/PDF LLM usage table:

```bash
uv run python app/metrics/latex_table/run.py \
  --results-root experimental_results/CypherBench_parallel \
  --table-type usage
```

Run deterministic error analysis:

```bash
uv run python app/error_analysis/run_analysis.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --per-experiment \
  --force
```

Add the LLM-in-the-loop inspector for semantic error labels:

```bash
uv run python app/error_analysis/run_analysis.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --per-experiment \
  --inspect-with-llm \
  --inspector-model openrouter:deepseek/deepseek-v4-flash \
  --max-inspections 25 \
  --llm-timeout 120 \
  --llm-retries 3 \
  --force
```

Useful `app/error_analysis/run_analysis.py` flags:

- Inputs: pass result JSON files/directories/globs as positional arguments, or use `--config <yaml>` to analyze the config's `experiment.output_root`.
- Filters: `--dataset`, `--graph`, `--llm`, and `--workflow` can be repeated. `--llm` filters experiment result models; it does not choose the inspector model.
- Grouping: `--per-experiment` writes one report per workflow/model/run cluster; `--experiment-gap-minutes` controls the timestamp gap for run clustering.
- Output: `--out-dir`, `--output` in single-report mode, `--force`, `--dry-run`, and `--limit`.
- Schema and annotation inputs: `--schema-dir`, `--manual-labels`, `--annotation-template`, and `--write-annotation-template`.
- Label policy: `--use-candidates-as-labels` includes heuristic semantic candidate labels in final counts for rough exploration.
- LLM inspector: `--inspect-with-llm` enables LLM review; `--inspector-model` selects the review model; `--max-inspections` caps reviewed examples for smoke tests/cost control; `--llm-timeout` and `--llm-retries` control each inspector request.

The interactive helper script wraps the same runner with a dry-run confirmation gate and passes analysis flags through:

```bash
scripts/run_errors_analysis.sh --inspect-with-llm --max-inspections 3 --force
```

Plot the generated error-analysis reports:

```bash
uv run python app/error_analysis/plot_reports.py \
  experimental_results/CypherBench_parallel/error_analysis
```

The interactive helper scripts in [scripts](scripts) add dry-run confirmation gates around common experiment, metric, and error-analysis commands.

## Development checks

Run the unit test suite:

```bash
uv run pytest
```

The tests cover workflow registration, routing, config parsing, resumability, metrics, plotting/report generation, LLM output schemas, and utility behavior. They do not replace a full Memgraph/LLM integration run.

## Reproducibility notes

- Use `uv sync` with the checked-in `uv.lock` for dependency reproducibility.
- Record the git revision, exact YAML config, model IDs, result timestamps, and metric sidecars used for a paper table.
- Run metric commands with `--dry-run` before recalculation and `--force` only when intentionally replacing sidecars.
- Model availability, pricing, and behavior can change at the provider level; pin model IDs in experiment YAMLs for each reported run.
- Generated logs and results can be large. Keep raw result JSON, metric sidecars, plots, tables, and error-analysis reports for each reported experiment.

## Current caveats

- This is active research code, not a stable package API.
- For smoke tests, filter the main `cypherbench_sweep.yaml` config with `--only-dataset`, `--only-graph`, `--only-llm`, `--only-workflow`, `--limit`, and `--dry-run`.
- Helper shell scripts are repo-root-relative wrappers for local experiment workflows and may need path updates if copied elsewhere.
- Final paper metadata and a BibTeX citation are not published in this README yet.

## License

This repository is released under the [MIT License](LICENSE).
