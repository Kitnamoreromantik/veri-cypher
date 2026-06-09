# Answer denotation metrics

This metrics package compares final query answers directly, without executing Cypher. It is intended to complement `execution_accuracy`, which compares the results of generated and gold Cypher queries.

The runner computes three normalized denotation scores for every example:

1. **Normalized Answer Exact Match (NA-EM)**, stored as `answer_exact_match_norm`: a strict binary score. It is `1.0` only when the normalized predicted answer table exactly matches the normalized gold answer table. Row order is ignored unless the gold query contains `ORDER BY`. Column order may be permuted when both tables have the same width.

2. **Normalized Answer Cell F1 (NAC-F1)**, stored as `answer_cell_f1_norm`: partial-credit precision/recall/F1 over the multiset of normalized answer cells.

3. **Normalized Answer Row F1 (NAR-F1)**, stored as `answer_row_f1_norm`: partial-credit precision/recall/F1 over complete normalized answer rows. This preserves row/tuple associations that cell F1 intentionally ignores.

These are standard-style evaluation ideas in question answering and semantic parsing: exact match and F1 are common metric families, and denotation-based evaluation compares returned answers rather than query text. The exact field names and normalization rules in this package are project-specific.

## 1. What it measures

- NA-EM asks: **did the model return exactly the right answer table?**
- NAC-F1 asks: **how many answer cells did the model get right?**
- NAR-F1 asks: **how many complete answer rows did the model get right?**

For example:

```json
{
  "expected_answer": "[[\"Boeing 737-500\", 28.88]]",
  "predicted_answer": "[[\"Boeing 737-500\"]]"
}
```

The prediction contains one of the two expected cells. It receives:

```json
{
  "answer_exact_match_norm": 0.0,
  "answer_cell_f1_norm": 0.6666666666666666,
  "answer_row_f1_norm": 0.0
}
```

Extra predicted cells are penalized through cell-F1 precision. For example, `expected = [["A"]]` and `predicted = [["A", "garbage"]]` has NA-EM `0.0` and NAC-F1 `0.6667`, not `1.0`.

Cell F1 ignores row associations. For example:

```json
{
  "expected_answer": [["Alice", 10], ["Bob", 20]],
  "predicted_answer": [["Alice", 20], ["Bob", 10]]
}
```

NAC-F1 is `1.0` because all four cells are present, but NAR-F1 and NA-EM are `0.0` because the row associations are wrong.

## 2. Normalization rules

- JSON strings are parsed.
- Markdown fenced JSON is accepted.
- Top-level dicts with `answer`, `answers`, `result`, `results`, `data`, or `rows` are unwrapped.
- `list[dict]` answers are converted to table rows using a stable sorted-key column order. Missing keys in a row become `null`.
- Strings are stripped at the beginning and end. Case, punctuation, and internal whitespace are intentionally preserved.
- Integers and floats are compared numerically with tolerance.
- Numeric strings are not converted to numbers: `"37.0"` and `37.0` are different cells.
- Booleans remain booleans, so `true` is not normalized to `1`.
- `null` is preserved.
- Nested lists, tuples, and sets inside a cell are compared order-insensitively.
- Row order is ignored unless the gold query contains `ORDER BY`.
- Column order may be permuted to find complete-row matches when expected and predicted tables have the same width.
- Duplicate rows and duplicate cells are handled as multisets.

Flat JSON lists are interpreted conservatively:

- A flat expected answer such as `["A", "B", "C"]` is a single-column table with three rows.
- A multi-column single-row answer must be encoded as a nested list, e.g. `[["A", 1]]`.
- Predicted flat lists may be interpreted as one row when the gold answer width is known and the flat list length matches that width.

Free-form natural-language answers are not interpreted semantically. If a prediction is not valid JSON or does not contain an extractable JSON payload, it receives `0.0` with a `predicted_error`.

Saved executor error payloads such as `[{"error": "Memgraph returned the exception: ..."}]` also receive `0.0` with `predicted_error` populated.

## 3. Run

From the repository root:

```bash
uv run python app/metrics/answer_denotation/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

Useful options:

```bash
--dataset company
--llm openrouter:qwen/qwen3-coder-next
--workflow single_llm
--dry-run
--force
```

Unlike execution-based metrics, this runner does not start Memgraph or load
graph data.

## 4. Input format

The runner reads saved experiment result JSON files under the config
`output_root`.

Each input file must be a JSON list. Each item should contain:

```json
{
  "question": "Natural language question",
  "expected_answer": "[[\"Antonov An-12\", 37.0]]",
  "predicted_answer": [
    {
      "aircraft_model_name": "Antonov An-12",
      "length_metre": 37.0
    }
  ],
  "expected_code": "MATCH ... RETURN ..."
}
```

For ground-truth-style records, `answer` and `code` are accepted as fallbacks for
`expected_answer` and `expected_code`.

## 5. Output format

Metric output is written next to the experiment result file and uses the
experiment result identifier in the filename:

```text
experimental_results/CypherBench_parallel/company/
  company_limit10_answers_single_llm_qwen-qwen3-coder-next_20260603_010252_answer_denotation.json
```

The output is a JSON object:

```json
{
  "metric": "answer_denotation",
  "metric_version": 3,
  "num_examples": 10,
  "mean_answer_exact_match_norm": 0.4,
  "answer_exact_match_norm_percent": 40.0,
  "mean_answer_cell_f1_norm": 0.55,
  "answer_cell_f1_norm_percent": 55.0,
  "mean_answer_row_f1_norm": 0.45,
  "answer_row_f1_norm_percent": 45.0,
  "results": [
    {
      "example_index": 1,
      "question": "Natural language question",
      "expected_answer": "[[\"Antonov An-12\", 37.0]]",
      "predicted_answer": "[[\"Antonov An-12\", 37.0]]",
      "answer_exact_match_norm": 1.0,
      "answer_cell_f1_norm": 1.0,
      "answer_row_f1_norm": 1.0,
      "expected_error": null,
      "predicted_error": null,
      "expected_row_count": 1,
      "predicted_row_count": 1,
      "expected_column_count": 2,
      "predicted_column_count": 2,
      "matched_row_count": 1,
      "matched_cell_count": 2,
      "order_matters": false
    }
  ]
}
```
