# Experiment Setup And Run Guide

Experiment YAML files in this directory define the experimental settings: workflows, LLMs, datasets, graph/schema files, Memgraph settings, and output locations.

## Setup

From the repository root:

```bash
uv sync
```

Create or update `.env` with credentials for the provider used by
`axes.llms`:

```bash
OPENAI_API_KEY=...
OPENROUTER_KEY=...
GIGA_CLIENT_ID=...
GIGA_CLIENT_SECRET=...
```

Only the selected provider credentials are required. Docker must also be available because the experiment runner starts or creates the Memgraph container configured in the YAML file.
---
## Configure a run

Edit `cypherbench_sweep.yaml` for the main CypherBench matrix. For a small
smoke test, keep the same config and pass filters such as `--only-dataset`,
`--only-workflow`, and `--limit` to the runner.

Most changes are in these sections:

- `axes.workflows`: `single_llm`, `veri_cypher`, `veri_cypher_no_entity_check`, etc.
- `axes.llms`: LLM APIs ids, for example `openrouter:anthropic/claude-opus-4.6`
- `axes.datasets`: dataset graph names to run
- `experiment.output_root`: where result JSON files are written
- `runtime.*`: retry and timeout limits
- `memgraph.*`: Docker container, host, port, import procedure, and optional
  `start_lab_ui`

Configs may define top-level `extends: path/to/base.yaml`. The loader resolves
the path relative to the child config, deep-merges mappings, and replaces lists
or scalar values. This is useful for shard configs that only override
`axes.datasets` and `memgraph.*`.

Every dataset listed under `axes.datasets` must also exist in the top-level `datasets` mapping with `input_path`, `graph_data_path`, `nodes_schema_path`, and `relationships_schema_path`.

## Preview cases

Dry-run first to validate paths and matrix expansion without calling LLMs or Memgraph:

```bash
uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --dry-run
```

## Run experiments

Run the selected matrix:

```bash
uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

On macOS, keep the machine awake during long runs:

```bash
caffeinate -dimsu uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

Direct, non-parallel runs write case logs under a dated folder such as
`logs/experiments_20260607_123000/case_001_<result-stem>/`.

Run only part of a matrix:

```bash
uv run python app/run_experiments.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --only-dataset art \
  --only-workflow single_llm \
  --limit 1
```

Available filters are `--only-dataset`, `--only-graph`, `--only-llm`,
`--only-workflow`, and `--limit`.

Results are written under `experiment.output_root`, grouped by dataset. The runner reloads Memgraph only when the graph changes between expanded cases.

If an LLM API request exhausts all configured retries, the experiment shard
aborts instead of recording unanswered questions. The runner prints
`EXPERIMENT_ABORTED: LLM_API_RETRY_EXHAUSTED`, exits non-zero, preserves the
partial result file, and writes a structured abort marker under
`<dataset-output-dir>/_abort_markers/`.

## Run parallel shards

Three main CypherBench shards live in
`configs/experiments/parallel/cypherbench_sweep/`. They inherit
`cypherbench_sweep.yaml`, split `axes.datasets`, run separate Memgraph
containers, and disable the Memgraph Lab UI:

- `shard_1.yaml`: port `7688`, datasets `company`, `geography`, `politics`
- `shard_2.yaml`: port `7689`, datasets `fictional_character`, `movie`
- `shard_3.yaml`: port `7690`, datasets `flight_accident`, `nba`

Preview all shards:

```bash
uv run python app/run_parallel_experiments.py --dry-run
```

Run all shards in parallel:

```bash
uv run python app/run_parallel_experiments.py
```

By default the launcher prints only startup, finish, and failure messages. Open a
second terminal for the progress view:

```bash
uv run python app/monitor_parallel_progress.py logs/parallel_experiments_20260607_123000
```

If you do not want to copy the dated folder, the monitor can follow the newest
parallel run:

```bash
uv run python app/monitor_parallel_progress.py --latest
```

Recommended macOS long-run command:

```bash
caffeinate -dimsu uv run python app/run_parallel_experiments.py
```

Each real run creates a dated folder such as
`logs/parallel_experiments_20260607_123000/`. Logs are grouped by shard and
case:

```text
logs/parallel_experiments_20260607_123000/
  shard_1/
    progress.json
    case_001_company_limit2_answers_veri_cypher_z-ai-glm-5.1/
      company_limit2_answers_veri_cypher_z-ai-glm-5.1.log
      company_limit2_answers_veri_cypher_z-ai-glm-5.1.txt
```

Each case folder contains the `.log` and `.txt` files named after the
timestamp-free result stem for that case.
While shards run, `app/monitor_parallel_progress.py` rewrites the same terminal
lines with a compact `tqdm`-style case-progress bar per shard, plus the current
case, current question, elapsed time, and current phase from the `progress.json`
files. Use `--no-clear` only when you explicitly want append-only snapshots.
For append-only inline output from the launcher, use
`--progress-mode snapshot --progress-interval 30`.

Extra `app/run_experiments.py` filters can be forwarded after `--`:

```bash
uv run python app/run_parallel_experiments.py -- --only-workflow single_llm
```

Resume after an abort or interrupted run:

```bash
uv run python app/run_parallel_experiments.py -- --resume
```

Resume on macOS while preventing sleep:

```bash
caffeinate -dimsu uv run python app/run_parallel_experiments.py -- --resume
```

Resume mode appends to the newest compatible partial result file for each case.
It validates that saved rows match the benchmark question prefix before skipping
them, so mismatched files are ignored and a new timestamped result is started.
