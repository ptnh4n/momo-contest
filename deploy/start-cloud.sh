#!/usr/bin/env bash
set -euo pipefail

python -m uvicorn app.wallet.api:app --host 127.0.0.1 --port 8000 &
backend_pid=$!
(
  cd frontend
  exec node node_modules/next/dist/bin/next start --hostname 0.0.0.0 --port "${PORT:-10000}"
) &
frontend_pid=$!

cleanup() {
  kill "$backend_pid" "$frontend_pid" 2>/dev/null || true
  wait "$backend_pid" "$frontend_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
wait -n "$backend_pid" "$frontend_pid"
