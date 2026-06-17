# Answer Set F1

This metrics package computes a SQuAD-style answer F1 for structured query
denotations. It complements strict denotation exact match by giving partial
credit when predicted and gold answers contain overlapping canonical answer
values.

The output metric is:

1. **Normalized Answer Set F1**, stored as `answer_set_f1_norm`: precision,
   recall, and F1 over canonicalized answer-value sets.

Canonicalization parses the same saved answer shapes as `answer_denotation`,
ignores column names, normalizes scalar values, deduplicates values, and expands
list-valued answer cells into atomic answer values. This catches cases where a
query returns an array property directly instead of using `UNWIND`, for example:

```json
{
  "expected_answer": [["Iran"], ["United States of America"]],
  "predicted_answer": [
    {"country_of_citizenship": ["Iran", "United States of America"]}
  ]
}
```

Both answers canonicalize to the same answer set:

```text
{Iran, United States of America}
```

So `answer_set_f1_norm` is `1.0`, while strict answer exact match remains `0.0`.

This is a value-set metric, not a replacement for exact denotation matching. It
can over-credit multi-column answers when the right values appear in the wrong
row associations. Use it as a relaxed diagnostic score alongside
`answer_exact_match_norm`, `answer_row_f1_norm`, and `execution_accuracy`.

Run:

```bash
uv run python app/metrics/answer_set_f1/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml
```

Dry run:

```bash
uv run python app/metrics/answer_set_f1/run_metric.py \
  --config configs/experiments/cypherbench_sweep.yaml \
  --dry-run
```

Output files are written next to each raw experiment result:

```text
*_answer_set_f1.json
```

The experiment-level output includes:

```json
{
  "metric": "answer_set_f1",
  "mean_answer_set_precision_norm": 0.8,
  "mean_answer_set_recall_norm": 0.7,
  "mean_answer_set_f1_norm": 0.7466666666666667,
  "answer_set_f1_norm_percent": 74.66666666666667,
  "results": [
    {
      "answer_set_precision_norm": 1.0,
      "answer_set_recall_norm": 1.0,
      "answer_set_f1_norm": 1.0
    }
  ]
}
```
