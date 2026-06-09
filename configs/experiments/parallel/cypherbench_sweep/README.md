# Parallel CypherBench Sweep Shards

These configs split `../../cypherbench_sweep.yaml` into three dataset shards.
Each shard starts its own Memgraph container on a distinct host port and sets
`memgraph.start_lab_ui: false`.

| Shard | Memgraph container | Bolt port | Datasets |
| --- | --- | --- | --- |
| `shard_1.yaml` | `memgraph-mage-cypherbench-shard-1` | `7688` | `company`, `geography`, `politics` |
| `shard_2.yaml` | `memgraph-mage-cypherbench-shard-2` | `7689` | `fictional_character`, `movie` |
| `shard_3.yaml` | `memgraph-mage-cypherbench-shard-3` | `7690` | `flight_accident`, `nba` |

Dry-run all shards:

```bash
uv run python app/run_parallel_experiments.py --dry-run
```

Run all shards in parallel:

```bash
uv run python app/run_parallel_experiments.py
```

The launcher prints the dated log folder and a monitor command. Open that
command in a second terminal for a stable progress view, or use the newest run:

```bash
uv run python app/monitor_parallel_progress.py --latest
```

Recommended macOS long-run command:

```bash
caffeinate -dimsu uv run python app/run_parallel_experiments.py
```

Each run writes logs to dated shard/case folders, for example:

```text
logs/parallel_experiments_20260607_123000/
  shard_1/
    progress.json
    case_001_company_limit2_answers_veri_cypher_z-ai-glm-5.1/
      company_limit2_answers_veri_cypher_z-ai-glm-5.1.log
      company_limit2_answers_veri_cypher_z-ai-glm-5.1.txt
```

Follow the active case text outputs with:

```bash
tail -n 80 -F logs/parallel_experiments_*/shard_*/case_*/*.txt
```

The separate monitor reads `shard_*/progress.json` and rewrites the same lines
in its own terminal with compact `tqdm`-style bars. Use `--no-clear` only when
you explicitly want append-only snapshots. Append-only inline snapshots are
available with `--progress-mode snapshot --progress-interval 30`.

Forward filters to every shard after `--`:

```bash
uv run python app/run_parallel_experiments.py -- --only-llm openrouter:z-ai/glm-5.1
```

Resume from the newest compatible partial result files:

```bash
uv run python app/run_parallel_experiments.py -- --resume
```

Resume while preventing macOS sleep:

```bash
caffeinate -dimsu uv run python app/run_parallel_experiments.py -- --resume
```
