#!/usr/bin/env bash
#
# Error-analysis runner.
#
# Examples:
#   # Deterministic analysis only; asks for confirmation after dry-run.
#   scripts/run_errors_analysis.sh
#
#   # Run for a specific config.
#   scripts/run_errors_analysis.sh --config configs/experiments/cypherbench_sweep.yaml
#
#   # Run the LLM inspector layer with Opus 4.6; overwrite existing reports.
#   scripts/run_errors_analysis.sh --inspect-with-llm --force
#
#   # Cheap LLM-inspector smoke test: inspect at most 3 erroneous samples.
#   scripts/run_errors_analysis.sh --inspect-with-llm --max-inspections 3 --force
#
#   # Filter to one model or graph.
#   scripts/run_errors_analysis.sh --llm openrouter:anthropic/claude-opus-4.6
#   scripts/run_errors_analysis.sh --graph flight_accident
#
# Output:
#   <experiment.output_root>/error_analysis/error_analysis_<workflow>_<model>_<timestamp>.json
#
set -euo pipefail

default_config="configs/experiments/cypherbench_sweep.yaml"
config="$default_config"
config_set=false
analysis_args=()

usage() {
  cat <<EOF
Usage: $0 [CONFIG] [ANALYSIS_FLAGS...]
       $0 --config CONFIG [ANALYSIS_FLAGS...]

Runs error-distribution analysis with a dry-run confirmation gate first.

By default this writes one report per workflow/model/run, aggregated across
graphs, under <experiment.output_root>/error_analysis.

Examples:
  $0
  $0 --config configs/experiments/cypherbench_sweep.yaml
  $0 --inspect-with-llm --force
  $0 --inspect-with-llm --max-inspections 3 --force
  $0 --llm openrouter:anthropic/claude-opus-4.6
  $0 --graph flight_accident

ANALYSIS_FLAGS are passed through to app/error_analysis/run_analysis.py.
Useful flags include --dataset, --graph, --llm, --workflow, --force,
--inspect-with-llm, --max-inspections, and --write-annotation-template.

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
      analysis_args+=("$1")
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

analysis_cmd=(
  uv run python app/error_analysis/run_analysis.py
  --config "$config"
  --per-experiment
)
if (( ${#analysis_args[@]} > 0 )); then
  analysis_cmd+=("${analysis_args[@]}")
fi

echo "Dry-running error analysis for config: $config"
"${analysis_cmd[@]}" --dry-run

echo
read -r -p "Run this error analysis now? [y/N] " answer
case "$answer" in
  y|Y|yes|YES) ;;
  *)
    echo "Stopped before running error analysis."
    exit 0
    ;;
esac

echo "Running error analysis..."
"${analysis_cmd[@]}"
