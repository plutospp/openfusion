#!/usr/bin/env bash
# Start the openfusion fusion server with provider keys + thinking-disable loaded
# from the gitignored .env. openfusion itself does not read .env, so this sources it.
#
#   bash scripts/serve.sh                          # 127.0.0.1:8000
#   bash scripts/serve.sh --host 0.0.0.0 --port 8000
#
# Then point any OpenAI-compatible client at http://localhost:8000/v1 with
# model="openfusion" (and no client-side tools, so fusion engages).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# --- Live credential overrides ---
# omp owns the refresh cycle for short-lived tokens; ask it fresh each boot
# so openfusion doesn't hold a stale access token from a prior session.
# Falls back to whatever .env provided if omp is unavailable.
if command -v omp >/dev/null 2>&1; then
  _fresh_claude="$(omp token anthropic --raw 2>/dev/null)" && {
    export CLAUDE_ACCESS_TOKEN="$_fresh_claude"
  } || echo "warning: omp token anthropic failed, using .env CLAUDE_ACCESS_TOKEN" >&2
  _fresh_sakana="$(omp token sakana --raw 2>/dev/null)" && {
    export SAKANA_API_KEY="$_fresh_sakana"
  } || echo "warning: omp token sakana failed, using .env SAKANA_API_KEY" >&2
fi

exec openfusion web "$@"
