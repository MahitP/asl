#!/usr/bin/env bash
# Letter experiments after Phase 1, on the same two participant folds as the augmentation
# ablation (test P3,P4 and P7,P8; calibration P10), so results compare with abl_full_P10_*:
#   f2      palm-frame features (PR #2), 200 SignAlphaSet images per letter
#   saa     original features, all 1,000 SignAlphaSet images per letter
#   saa_f2  both
# Run from anywhere: bash ml_backend/eval/run_letter_experiments.sh  (safe to re-run)
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="ml_backend/.venv/bin/python"
export PYTHONPATH=.
LOG=ml_backend/logs; CK=ml_backend/checkpoints/folds; mkdir -p "$LOG" "$CK"
ALL=ml_backend/data/phase1_letters_saa_all.npz

run() {  # name, then module args
  local name=$1; shift
  [[ -f "$LOG/$name.done" ]] && { echo "skip $name"; return; }
  echo "$(date +%H:%M) start $name"
  "$PY" -m "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  [[ $rc -eq 0 ]] && touch "$LOG/$name.done"
  echo "$(date +%H:%M) done  $name (exit $rc)"
  return $rc
}

experiment() {  # tag, then extra trainer args
  local tag=$1; shift
  for pair in P3,P4 P7,P8; do
    local t="${tag}_${pair/,/_}"
    run "$t" ml_backend.training.train_phase1_letters --test-participants "$pair" --tag "$t" "$@" || return 1
    run "eval_$t" ml_backend.eval.eval_letters --ckpt "$CK/letters_$t.pt" --test-participants "$pair" --tag "$t"
  done
}

experiment f2 --features 2 || exit 1
[[ -f "$ALL" ]] || { echo "missing $ALL (build it first)"; exit 1; }
experiment saa --data "$ALL"
experiment saa_f2 --data "$ALL" --features 2
