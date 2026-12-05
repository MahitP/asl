#!/usr/bin/env bash
# Letter model v3: the Phase 1 recipe plus whatever won in run_letter_experiments.sh.
# Usage: bash ml_backend/eval/run_letters_v3.sh [extra trainer args, e.g. --data ml_backend/data/phase1_letters_saa_all.npz --features 2]
# Keeps v2's fold results in checkpoints/folds/v2 and its live model as letter_net_best.v2.pt. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="ml_backend/.venv/bin/python"
export PYTHONPATH=.
LOG=ml_backend/logs; CK=ml_backend/checkpoints; mkdir -p "$LOG" "$CK/folds/v2"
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

if [[ ! -f "$CK/letter_net_best.v2.pt" ]]; then
  cp "$CK/letter_net_best.pt" "$CK/letter_net_best.v2.pt"
  cp "$CK/letter_net_metrics.json" "$CK/folds/v2/letter_net_metrics.json"
  cp ml_backend/eval/letters_eval.json ml_backend/eval/letters_eval_v2.json
  cp ml_backend/eval/letters_confusion.png ml_backend/eval/letters_confusion_v2.png
  for f in "$CK"/folds/letters_P*.json; do [[ -f "$f" ]] && mv "$f" "$CK/folds/v2/"; done
fi

for pair in P1,P2 P3,P4 P5,P6 P7,P8; do
  run "letters3_${pair/,/_}" ml_backend.training.train_phase1_letters --test-participants "$pair" --tag "${pair/,/_}" "$@"
done
run letters3_P9_P10_live ml_backend.training.train_phase1_letters --test-participants P9,P10 "$@"
run letters3_eval ml_backend.eval.eval_letters

"$PY" -m ml_backend.eval.summarize > "$LOG/summarize.log" 2>&1
curl -s -X POST http://127.0.0.1:8910/reload > /dev/null 2>&1 || true
if [[ ${#FAILED[@]} -eq 0 ]]; then echo "$(date +%H:%M) letters v3 finished"; else echo "failures: ${FAILED[*]}"; exit 1; fi
