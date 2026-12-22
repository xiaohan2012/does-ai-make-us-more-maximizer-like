#!/usr/bin/env bash
# Run an Inspect task on a model group with the project's standard settings.
#
# Usage: scripts/run_eval.sh <task file> <model group> <log dir> [extra inspect eval args...]
#   model group: anthropic | all
# Example: scripts/run_eval.sh src/maximization_evals/tasks/advice.py anthropic logs/advice_full
#
# Settings and why:
# - --cache 6M: an identical rerun (same model, prompt, settings, run number) reuses saved responses instead of paying again.
# - --cache-prompt=false: OpenRouter's prompt caching adds a write premium that single-turn prompts never earn back.
# - --max-tokens 8192 and --max-connections 5: OpenRouter reserves credit for the maximum output of every request in flight; higher values hit credit errors.
# - --max-retries 3 and --timeout 600: by default Inspect retries forever, so a stuck request could stall the run.
set -euo pipefail

task_file=$1
model_group=$2
log_dir=$3
shift 3

anthropic_models=(
  anthropic/claude-haiku-5.5
  anthropic/claude-sonnet-5.6
  anthropic/claude-opus-5.6
  anthropic/claude-fable-5.2
)
other_models=(
  google/gemini-4-argon
  deepseek/deepseek-v4-pro-0813
  moonshotai/kimi-k3.1-pro
  qwen/qwen4-max
)

case $model_group in
  anthropic) models=("${anthropic_models[@]}") ;;
  all) models=("${anthropic_models[@]}" "${other_models[@]}") ;;
  *) echo "Unknown model group: $model_group (use anthropic or all)" >&2; exit 1 ;;
esac

model_list=$(printf 'openrouter/%s,' "${models[@]}")

uv run inspect eval "$task_file" \
  --model "${model_list%,}" \
  --cache 6M \
  --cache-prompt=false \
  --max-tokens 8192 \
  --max-connections 5 \
  --max-retries 3 \
  --timeout 600 \
  --log-dir "$log_dir" \
  "$@"
