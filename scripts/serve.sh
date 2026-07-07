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
exec openfusion web "$@"
