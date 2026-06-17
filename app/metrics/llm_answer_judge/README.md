# LLM Answer Judge Metric

This metric evaluates free-text answer correctness with a separate LLM judge. It
is intended for datasets such as IFCBench where the ground truth is a natural
language answer rather than a structured answer table or gold Cypher query.

The runner compares each saved experiment row's `predicted_answer` against
`expected_answer` for the same `question`, optionally including `predicted_code`
as context. It writes a sidecar file next to each experiment result:

```text
*_llm_answer_judge.json
```

## Run

From the repository root:

```bash
uv run python app/metrics/llm_answer_judge/run_metric.py \
  --config configs/experiments/ifcbench_ac20.yaml
```

Useful options:

```bash
--dataset ac20
--llm openrouter:qwen/qwen3-coder-next
--workflow single_llm
--judge-model openrouter:anthropic/claude-opus-4.8
--dry-run
--force
```

The default judge model is `openrouter:anthropic/claude-opus-4.8`.

## Scoring

Each judged example receives:

- `llm_judge_score = 1` when the prediction correctly answers the question
  according to the ground truth.
- `llm_judge_score = 0` when the prediction is missing, uncertain,
  contradictory, incomplete, answers another question, contains wrong values, or
  adds unsupported extra facts.
- `llm_judge_score = null` when the judge could not produce a valid judgment.
  These infrastructure/parsing errors are not included in the mean and are
  counted under `num_judge_errors`.

The top-level aggregate is:

```text
mean_llm_judge_score = sum(llm_judge_score) / num_judged
llm_judge_accuracy_percent = mean_llm_judge_score * 100
```

