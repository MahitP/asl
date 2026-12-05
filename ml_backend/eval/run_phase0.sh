#!/usr/bin/env bash
# Phase 0: retrain everything and measure accuracy on signers the models never saw.
# Run from anywhere:  bash ml_backend/eval/run_phase0.sh
# Safe to re-run: a step with logs/<name>.done is skipped. Shows a macOS notification when finished.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="ml_backend/.venv/bin/python"
export PYTHONPATH=.
LOG=ml_backend/logs; mkdir -p "$LOG"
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

# Letters: 5 folds of 2 held-out ASL-HG participants. The P9,P10 run is also the live checkpoint.
for pair in P1,P2 P3,P4 P5,P6 P7,P8; do run "letters_${pair/,/_}" ml_backend.training.train_phase1_letters --test-participants "$pair" --tag "${pair/,/_}"; done
run letters_P9_P10_live ml_backend.training.train_phase1_letters --test-participants P9,P10

# Words: live model first (the old checkpoint can't load in the rewritten model), then signer folds.
run wlasl300_official ml_backend.training.train_phase2_wlasl --classes 300 --install
run wlasl100_official ml_backend.training.train_phase2_wlasl --classes 100
for f in 0 1 2 3 4; do run "wlasl100_fold$f" ml_backend.training.train_phase2_wlasl --classes 100 --fold $f; done
for f in 0 1 2 3 4; do run "wlasl300_fold$f" ml_backend.training.train_phase2_wlasl --classes 300 --fold $f; done

"$PY" -m ml_backend.eval.summarize > "$LOG/summarize.log" 2>&1
if [[ ${#FAILED[@]} -eq 0 ]]; then
  MSG="Phase 0 training finished. Results are in ml_backend/RESULTS.md"
else
  MSG="Phase 0 finished with failures: ${FAILED[*]}. See ml_backend/logs/"
fi
echo "$(date +%H:%M) $MSG"
osascript -e "display notification \"$MSG\" with title \"SignASL training\" sound name \"Glass\"" || true
