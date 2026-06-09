#!/usr/bin/env bash
set -euo pipefail

config="${1:-configs/experiments/cypherbench_sweep.yaml}"
if [[ $# -gt 0 ]]; then
  shift
fi

for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    echo "Do not pass --dry-run to this script; it adds the dry-run gate automatically." >&2
    exit 2
  fi
done

experiment_cmd=(
  uv run python app/run_experiments.py
  --config "$config"
  "$@"
)

echo "Dry-running experiment plan..."
"${experiment_cmd[@]}" --dry-run

echo
read -r -p "Run these experiments now? [y/N] " answer
case "$answer" in
  y|Y|yes|YES) ;;
  *)
    echo "Stopped before running experiments."
    exit 0
    ;;
esac

echo "Running experiments..."
"${experiment_cmd[@]}"
