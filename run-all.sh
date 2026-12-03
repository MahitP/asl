#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ML_PORT="${ASL_ML_PORT:-8910}"
WEB_PORT="${PORT:-4200}"
VENV_PY="$SCRIPT_DIR/ml_backend/.venv/bin/python"
VENV_UVICORN="$SCRIPT_DIR/ml_backend/.venv/bin/uvicorn"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Error: Python ML venv not found at $VENV_PY"
  exit 1
fi

BACKEND_PID=""
cleanup() {
  echo ""
  echo "Stopping Sign Translate + ASL ML Engine..."
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "============================================================"
echo " Starting ASL ML Backend (MPS GPU) on http://127.0.0.1:${ML_PORT}"
echo "============================================================"
PYTHONPATH="$SCRIPT_DIR" "$VENV_UVICORN" ml_backend.server:app \
  --host 127.0.0.1 \
  --port "$ML_PORT" &
BACKEND_PID=$!

# Wait briefly for ML backend health check
for _ in {1..30}; do
  if curl -fsS "http://127.0.0.1:${ML_PORT}/health" >/dev/null 2>&1; then
    echo "✓ ASL ML Engine ready on http://127.0.0.1:${ML_PORT}"
    break
  fi
  sleep 0.5
done

echo "============================================================"
echo " Starting Sign Translate UI on http://localhost:${WEB_PORT}"
echo " (Press Ctrl+C to stop both servers)"
echo "============================================================"
NG_CLI_ANALYTICS=false npx ng serve --host 0.0.0.0 --port "$WEB_PORT"
