# Metrics By Template And Patterns

Build Matplotlib radar/spider charts for saved metric outputs, grouped by CypherBench template metadata.

The script writes one `.svg` chart and one editable `.json` data file for each:

- `[metric] across basic MATCH patterns`
- `[metric] across special MATCH patterns`
- `[metric] across RETURN templates`

Axes come from `data/benchmarks/CypherBench/cypherbench_original/test.json`:

- `from_template.match_category` values starting with `basic_`
- `from_template.match_category` values starting with `special_`
- `from_template.return_pattern_id`

Input and output roots are read from the YAML config. The default output folder is:

```text
<experiment.output_root>/metric_plots/metrics_by_template_and_patterns/
```

Generate plots from metric results:

```bash
uv run python app/metrics/metrics_by_template_and_patterns/run.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

Generate only selected metrics:

```bash
uv run python app/metrics/metrics_by_template_and_patterns/run.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --metric execution_accuracy \
  --metric executable
```

Choose what gets a separate color/legend line:

```bash
uv run python app/metrics/metrics_by_template_and_patterns/run.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --series-key workflow
```

Available `--series-key` values:

- `llm`: compare LLMs with different colors
- `workflow`: compare workflow/configuration names with different colors
- `workflow_llm`: compare workflow and LLM pairs
- `experiment`: compare individual experiment runs

The output folder also contains editable label maps:

```text
axis_label_map.json
method_label_map.json
```

Edit `axis_label_map.json` to rename radar axes in all plots. Edit
`method_label_map.json` to rename legend lines. Existing edits are preserved
when plots are regenerated; missing keys are added automatically.

The app-level default axis labels live in:

```text
app/metrics/metrics_by_template_and_patterns/default_axis_label_map.json
```

When a new output folder does not yet have `axis_label_map.json`, the script
initializes it from this default file and then adds any missing axes discovered
from the benchmark data. After that, the output-folder `axis_label_map.json` is
the local override used for plotting and replotting.

Edit and replot from JSON:

```bash
uv run python app/metrics/metrics_by_template_and_patterns/run.py \
  --from-json experimental_results/CypherBench_parallel/metric_plots/metrics_by_template_and_patterns
```

For example, change `"metric_title": "EX"` or values in a chart JSON, change an
axis label in `axis_label_map.json`, then rerun `--from-json` to regenerate the
corresponding SVGs.
