#!/usr/bin/env bash
# Phase 1: letter model v2 (no Kaggle data, NOTHING class, wider augmentation, calibrated).
# Run from anywhere:  bash ml_backend/eval/run_phase1.sh
# Safe to re-run: a step with logs/<name>.done is skipped. Shows a macOS notification when finished.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="ml_backend/.venv/bin/python"
export PYTHONPATH=.
LOG=ml_backend/logs; CK=ml_backend/checkpoints; mkdir -p "$LOG" "$CK/folds/v1"
FAILED=()
run() {
  local name=$1; shift
  if [[ -f "$LOG/$name.done" ]]; then echo "$(date +%H:%M) skip  $name (already done)"; return; fi
  echo "$(date +%H:%M) start $name"
  "$PY" -m "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$(date +%H:%M) done  $name (exit $rc)"
  if [[ $rc -eq 0 ]]; then touch "$LOG/$name.done"; else FAILED+=("$name"); fi
}

# Keep v1 (Phase 0) letter results and checkpoint for the comparison.
if [[ ! -f "$CK/letter_net_best.v1.pt" ]]; then
  cp "$CK/letter_net_best.pt" "$CK/letter_net_best.v1.pt"
  cp "$CK/letter_net_metrics.json" "$CK/folds/v1/letter_net_metrics.json"
  for f in "$CK"/folds/letters_*.json; do [[ -f "$f" ]] && mv "$f" "$CK/folds/v1/"; done
fi
run letters2_eval_v1 ml_backend.eval.eval_letters --ckpt "$CK/letter_net_best.v1.pt" --tag v1

for pair in P1,P2 P3,P4 P5,P6 P7,P8; do run "letters2_${pair/,/_}" ml_backend.training.train_phase1_letters --test-participants "$pair" --tag "${pair/,/_}"; done
run letters2_P9_P10_live ml_backend.training.train_phase1_letters --test-participants P9,P10
run letters2_eval_v2 ml_backend.eval.eval_letters

"$PY" -m ml_backend.eval.summarize > "$LOG/summarize.log" 2>&1
curl -s -X POST http://127.0.0.1:8910/reload > /dev/null 2>&1 || true  # hot-reload a running server
if [[ ${#FAILED[@]} -eq 0 ]]; then MSG="Phase 1 letter training finished. See ml_backend/RESULTS.md"; else MSG="Phase 1 finished with failures: ${FAILED[*]}"; fi
echo "$(date +%H:%M) $MSG"
osascript -e "display notification \"$MSG\" with title \"SignASL training\" sound name \"Glass\"" || true
