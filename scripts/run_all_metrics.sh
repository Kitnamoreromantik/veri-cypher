#!/usr/bin/env bash
set -euo pipefail

default_config="configs/experiments/cypherbench_sweep.yaml"
config="$default_config"
config_set=false
metric_args=()

usage() {
  cat <<EOF
Usage: $0 [CONFIG] [METRIC_FLAGS...]
       $0 --config CONFIG [METRIC_FLAGS...]

Runs each metric with a dry-run confirmation gate first.

METRIC_FLAGS are passed through to each metric runner. Supported metric flags
include --dataset, --graph, --llm, --workflow, --limit, and --force.

Do not pass --dry-run to this script; it adds the dry-run gate automatically.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      echo "Do not pass --dry-run to this script; it adds the dry-run gate automatically." >&2
      exit 2
      ;;
    --config)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --config." >&2
        exit 2
      fi
      config="$2"
      config_set=true
      shift 2
      ;;
    --config=*)
      config="${1#--config=}"
      config_set=true
      shift
      ;;
    --*)
      metric_args+=("$1")
      shift
      ;;
    *)
      if [[ "$config_set" == true ]]; then
        echo "Unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      config="$1"
      config_set=true
      shift
      ;;
  esac
done

metrics=(
  app/metrics/answer_denotation/run_metric.py
  app/metrics/executable/run_metric.py
  app/metrics/execution_accuracy/run_metric.py
  app/metrics/provenance_subgraph_jaccard_similarity/run_metric.py
)

echo "Dry-running metrics for config: $config"
for metric in "${metrics[@]}"; do
  echo
  echo "Dry-running $metric"
  uv run python "$metric" --config "$config" "${metric_args[@]}" --dry-run
done

echo
read -r -p "Run these metrics now? [y/N] " answer
case "$answer" in
  y|Y|yes|YES) ;;
  *)
    echo "Stopped before running metrics."
    exit 0
    ;;
esac

echo "Running metrics for config: $config"
for metric in "${metrics[@]}"; do
  echo
  echo "Running $metric"
  uv run python "$metric" --config "$config" "${metric_args[@]}"
done
