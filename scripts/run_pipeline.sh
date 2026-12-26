#!/usr/bin/env bash
# End-to-end four-model BF16 inference, evaluation, strict-JSON audit, and report pipeline.
set -euo pipefail

CONFIG_DIR="${CONFIG_DIR:-configs}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-artifacts}"
RUN_ROOT="${RUN_ROOT:-$ARTIFACTS_DIR/runs}"
RUN_LOCK="${RUN_LOCK:-$ARTIFACTS_DIR/run_lock.json}"
PYTHON="${PYTHON:-python}"

mkdir -p "$RUN_ROOT"
log() { printf '%s %s\n' "$(date -Is)" "$*"; }

for model in Model01 Model02 Model03 Model04; do
  log "infer $model"
  "$PYTHON" -m per_class_cert infer \
    --config "$CONFIG_DIR" --artifacts "$ARTIFACTS_DIR" \
    --run-root "$RUN_ROOT" --run-lock "$RUN_LOCK" --model "$model"

  log "analyze $model"
  "$PYTHON" -m per_class_cert analyze \
    --config "$CONFIG_DIR" --artifacts "$ARTIFACTS_DIR" \
    --run-root "$RUN_ROOT" --run-lock "$RUN_LOCK" --model "$model"

  log "strict-JSON M01 check $model"
  "$PYTHON" scripts/strict_json_m01.py \
    --config "$CONFIG_DIR" --artifacts "$ARTIFACTS_DIR" \
    --run-root "$RUN_ROOT" --run-lock "$RUN_LOCK" --model "$model" \
    --output "$ARTIFACTS_DIR/strict_m01/$model"
done

log "release and report"
"$PYTHON" -m per_class_cert report \
  --config "$CONFIG_DIR" --artifacts "$ARTIFACTS_DIR" \
  --run-root "$RUN_ROOT" --run-lock "$RUN_LOCK" \
  --release-dir "$ARTIFACTS_DIR/release" \
  --output "$ARTIFACTS_DIR/paper" --extended
log "done"
