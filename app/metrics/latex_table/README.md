# LaTeX Metric Table

Generate a renderable LaTeX/PDF metric comparison table from saved metric result
JSON files.

The generator reads experiment-level metric summaries such as:

- `*_executable.json`
- `*_execution_accuracy.json`
- `*_provenance_subgraph_jaccard_similarity.json`
- `*_answer_denotation.json`
- `*_answer_set_f1.json`

It aggregates repeated runs by `(dataset, LLM, workflow)` using `num_examples`
as the weight, then writes only:

```text
<results-root>/metric_tables/latex_table/metrics_table.tex
<results-root>/metric_tables/latex_table/metrics_table.pdf
```

The `.tex` file is a complete renderable LaTeX document. The table layout is:

- datasets down the first column
- metric names down the second column
- LLMs grouped across the top
- workflows as subcolumns under each LLM
- a weighted Average block at the bottom

## Run

From the repository root:

```bash
uv run python app/metrics/latex_table/run.py \
  --results-root experimental_results/CypherBench_parallel
```

PDF compilation is enabled by default when `latexmk` or `pdflatex` is available.
To write only the LaTeX file:

```bash
uv run python app/metrics/latex_table/run.py \
  --results-root experimental_results/CypherBench_parallel \
  --no-compile-pdf
```

Useful options:

```bash
--metric execution_accuracy
--metric answer_cell_f1_norm
--score-scale fraction
--caption "CypherBench metric summary."
--label table:workflow_metric_comparison
--output-stem metrics_table
```

The output directory is cleaned after generation so it contains only the current
`.tex` file and its compiled `.pdf`.
